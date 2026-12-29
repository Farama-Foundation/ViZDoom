"""ViZDoom chat actions and bounded local notification history for communication scenarios."""

from __future__ import annotations

import re

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.wrappers import BaseParallelWrapper


MOTOR_BUTTONS = (
    None,
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "USE",
)
TEXT_LENGTH = 256
DEFAULT_ALPHABET_SIZE = 8
FEATURE_NAMES = (
    "role_informer",
    "role_operator",
    "send_available",
    "send_cooldown",
)
FEATURE_LENGTH = len(FEATURE_NAMES)
FEATURE_ROLE_INFORMER = FEATURE_NAMES.index("role_informer")
FEATURE_ROLE_OPERATOR = FEATURE_NAMES.index("role_operator")
FEATURE_SEND_AVAILABLE = FEATURE_NAMES.index("send_available")

_HIDDEN_INFO_KEYS = ("USER43", "USER48")


def make_chat_tokens(alphabet_size: int = DEFAULT_ALPHABET_SIZE) -> tuple[str, ...]:
    """Construct a bounded anonymous alphabet with silence at index 0."""
    if (
        isinstance(alphabet_size, bool)
        or not isinstance(alphabet_size, int)
        or not 1 <= alphabet_size <= 64
    ):
        raise ValueError("alphabet_size must be an integer between 1 and 64")
    return ("", *(f"S{i:02d}" for i in range(alphabet_size)))


def validate_chat_tokens(tokens) -> tuple[str, ...]:
    if isinstance(tokens, str):
        raise ValueError("chat_tokens must be a sequence, not a string")
    tokens = tuple(tokens)
    if (
        not 2 <= len(tokens) <= 65
        or tokens[0] != ""
        or any(
            not isinstance(token, str)
            or re.fullmatch(r"[A-Z0-9_]{1,16}", token) is None
            for token in tokens[1:]
        )
        or len(set(tokens)) != len(tokens)
    ):
        raise ValueError("chat_tokens require silence then 1-64 unique safe tokens")
    return tokens


def clean_notifications(text: str) -> list[str]:
    text = re.sub(r"\x1c(\[[^\]]*\]|.)", "", text)
    lines = []
    for line in text.split("\n"):
        line = line.strip("\x1d\x1e\x1f \r")
        line = "".join(char for char in line if 32 <= ord(char) < 127)
        if line and not set(line) <= set("<->"):
            lines.append(line)
    return lines


class NotificationHistory:
    """Merge overlapping engine console snapshots, retaining only local text."""

    def __init__(self, length: int = TEXT_LENGTH) -> None:
        self.length = length
        self.previous: list[str] = []
        self.text = ""

    def update(self, snapshot: str) -> list[str]:
        lines = clean_notifications(snapshot)
        overlap = min(len(self.previous), len(lines))
        while overlap and self.previous[-overlap:] != lines[:overlap]:
            overlap -= 1
        new = lines[overlap:]
        if new:
            self.text = "\n".join(filter(None, (self.text, "\n".join(new))))[
                -self.length :
            ]
        self.previous = lines
        return new

    def encode(self) -> np.ndarray:
        result = np.zeros(self.length, dtype=np.uint8)
        encoded = self.text.encode("ascii")
        result[: len(encoded)] = np.frombuffer(encoded, dtype=np.uint8)
        return result


class CommunicationWrapper(BaseParallelWrapper):
    """Factorized ``[motor, message]`` actions over ViZDoom's ``say`` console channel.

    Zero/zero is idle silence. Messages obey a per-agent ``chat_cooldown_tics``
    cooldown (35 tics = 1 second at default ticrate). Hidden scenario variables
    (``USER43``, ``USER48``) are stripped from both top-level ``infos`` and nested
    ``reset_info`` before downstream wrappers see them.

    Subclasses may override ``_reset_episode_state``, ``_deliver_message``, and
    ``_observe_extra`` to implement custom channel interventions or diagnostics.
    """

    def __init__(
        self,
        env,
        *,
        communication: bool = True,
        chat_cooldown_tics: int = 35,
        chat_tokens=None,
    ) -> None:
        super().__init__(env)
        if env.possible_agents != ["agent_0", "agent_1"]:
            raise ValueError("Communication requires exactly two agents")
        if chat_cooldown_tics < 0:
            raise ValueError("chat_cooldown_tics must be nonnegative")
        if not isinstance(env.action_space("agent_0"), spaces.Discrete):
            raise ValueError(
                "CommunicationWrapper requires a Discrete motor action space "
                "(continuous_actions=True is not supported)"
            )
        base_obs_space = env.observation_space("agent_0")
        if isinstance(base_obs_space, spaces.Dict):
            raise ValueError(
                "CommunicationWrapper requires a plain image observation space "
                "(nested Dict/audio observations are not supported)"
            )

        self.communication = bool(communication)
        self.chat_cooldown_tics = int(chat_cooldown_tics)
        self.chat_tokens = validate_chat_tokens(
            make_chat_tokens() if chat_tokens is None else chat_tokens
        )
        names = [button.name for button in env.available_buttons]
        if set(names) != set(MOTOR_BUTTONS[1:]):
            raise ValueError("Communication requires the seven movement/USE buttons")
        self.motor_actions = [0] + [
            1 << names.index(name) for name in MOTOR_BUTTONS[1:]
        ]
        self._action_space = spaces.MultiDiscrete(
            [len(MOTOR_BUTTONS), len(self.chat_tokens)]
        )
        self._observation_space = spaces.Dict(
            observation=base_obs_space,
            notifications=spaces.Box(0, 127, (TEXT_LENGTH,), dtype=np.uint8),
            features=spaces.Box(0.0, 1.0, (FEATURE_LENGTH,), dtype=np.float32),
        )
        self._observations: dict[str, dict[str, np.ndarray]] = {}
        self._reset_episode_state(self.possible_agents)

    def _reset_episode_state(self, agents) -> None:
        self._histories = {a: NotificationHistory() for a in agents}
        self._attempted = dict.fromkeys(agents, 0)
        self._sent = dict.fromkeys(agents, 0)
        self._received = dict.fromkeys(agents, 0)
        self._clue_first_seen = dict.fromkeys(agents, -1.0)
        self._symbol_sent = {a: [0] * (len(self.chat_tokens) - 1) for a in agents}
        self._tics = dict.fromkeys(agents, 0)
        self._start_tics = dict.fromkeys(agents, 0)
        self._next_send = dict.fromkeys(agents, 0)

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_space

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_space

    @property
    def state_space(self) -> spaces.Space:
        fields = {}
        for key, space in self._observation_space.spaces.items():
            assert space.shape is not None
            fields[key] = spaces.Box(
                0, space.high.max(), (2, *space.shape), dtype=space.dtype
            )
        return spaces.Dict(fields)

    def state_observation(self, agent: str):
        return self._observations[agent]

    def state(self):
        return {
            key: np.stack([self._observations[a][key] for a in self.possible_agents])
            for key in self._observation_space.spaces
        }

    def _send_available(self, agent: str) -> bool:
        return self.communication and self._tics[agent] >= self._next_send[agent]

    def _deliver_message(self, agent: str, message: int) -> int:
        """Hook returning the token index to transmit for an accepted send."""
        return message

    def _observe_extra(
        self,
        agent: str,
        info: dict,
        secret: float | None,
        slot0_color: float | None,
    ) -> None:
        """Hook for subclasses to attach extra non-policy diagnostics to ``info``."""

    def _features(self, agent: str, informer_player: int) -> np.ndarray:
        features = np.zeros(FEATURE_LENGTH, dtype=np.float32)
        agent_player = self.possible_agents.index(agent)
        features[FEATURE_ROLE_INFORMER] = float(agent_player == informer_player)
        features[FEATURE_ROLE_OPERATOR] = float(agent_player != informer_player)
        features[FEATURE_SEND_AVAILABLE] = float(self._send_available(agent))
        if self.chat_cooldown_tics:
            remaining = self._next_send[agent] - self._tics[agent]
            features[FEATURE_SEND_AVAILABLE + 1] = min(
                1.0, max(0.0, remaining / self.chat_cooldown_tics)
            )
        return features

    def _observe(self, observations: dict, infos: dict) -> dict:
        result = {}
        for agent, image in observations.items():
            info = infos[agent]
            reset_info = info.get("reset_info")
            if info.get("recovery") or isinstance(reset_info, dict):
                self._start_tics[agent] = int(info["step"])
                self._next_send[agent] = self._start_tics[agent]
                self._histories[agent] = NotificationHistory()
                self._clue_first_seen[agent] = -1.0
            for snapshot in info.pop("notifications", []):
                new_lines = self._histories[agent].update(snapshot)
                if self._clue_first_seen[agent] < 0 and any(
                    re.fullmatch(r"(RED|GREEN|BLUE)", line) for line in new_lines
                ):
                    self._clue_first_seen[agent] = (
                        max(0, int(info["step"]) - self._start_tics[agent]) / 35.0
                    )
                self._received[agent] += sum(
                    re.fullmatch(r"Player[01]: .+", line) is not None
                    for line in new_lines
                )
            # Strip hidden secret/layout variables from both top-level info and nested reset_info.
            secret = info.pop("USER43", None)
            slot0_color = info.pop("USER48", None)
            if isinstance(reset_info, dict):
                for hidden_key in _HIDDEN_INFO_KEYS:
                    reset_info.pop(hidden_key, None)

            self._observe_extra(agent, info, secret, slot0_color)

            info["communication_clue_seen"] = float(self._clue_first_seen[agent] >= 0)
            info["communication_clue_first_seen_seconds"] = self._clue_first_seen[agent]
            info["communication_messages_attempted"] = float(self._attempted[agent])
            info["communication_messages_sent"] = float(self._sent[agent])
            info["communication_chat_lines_received"] = float(self._received[agent])
            for symbol, count in enumerate(self._symbol_sent[agent], start=1):
                info[f"communication_symbol_{symbol}_sent"] = float(count)
            self._tics[agent] = int(info["step"])
            info["communication_round_seconds"] = (
                max(0, self._tics[agent] - self._start_tics[agent]) / 35.0
            )
            info["communication_send_available"] = float(self._send_available(agent))
            result[agent] = {
                "observation": image,
                "notifications": self._histories[agent].encode(),
                "features": self._features(agent, int(info.get("USER44", 0))),
            }
        self._observations = result
        return result

    def reset(self, seed=None, options=None):
        observations, infos = self.env.reset(seed=seed, options=options)
        self._reset_episode_state(self.env.agents)
        self._start_tics = {a: int(infos[a]["step"]) for a in self.env.agents}
        return self._observe(observations, infos), infos

    def _decode_action(self, agent: str, action) -> tuple[int, int]:
        raw = np.asarray(action).reshape(-1)
        if raw.size != 2:
            raise ValueError(f"Invalid communication action for {agent}: {action}")
        if raw.dtype.kind == "b":
            raise ValueError(f"Invalid communication action for {agent}: {action}")
        if raw.dtype.kind == "f":
            if not np.all(np.isfinite(raw)) or not np.all(np.floor(raw) == raw):
                raise ValueError(f"Invalid communication action for {agent}: {action}")
        elif raw.dtype.kind not in ("i", "u"):
            raise ValueError(f"Invalid communication action for {agent}: {action}")
        ints = raw.astype(np.int64, copy=False)
        if not self._action_space.contains(ints):
            raise ValueError(f"Invalid communication action for {agent}: {action}")
        return int(ints[0]), int(ints[1])

    def step(self, actions):
        active_agents = list(self.agents)
        if not active_agents:
            return {}, {}, {}, {}, {}
        if set(actions) != set(active_agents):
            raise ValueError("Actions must contain exactly the active agents")
        decoded = {
            agent: self._decode_action(agent, action)
            for agent, action in actions.items()
        }
        motor = {}
        for agent, (movement, message) in decoded.items():
            motor[agent] = self.motor_actions[movement]
            self._attempted[agent] += int(message != 0)
            if message and self._send_available(agent):
                delivered = self._deliver_message(agent, message)
                if delivered:
                    self.env.send_game_command(
                        f"say {self.chat_tokens[delivered]}",
                        self.possible_agents.index(agent),
                    )
                self._sent[agent] += 1
                self._symbol_sent[agent][message - 1] += 1
                self._next_send[agent] = self._tics[agent] + self.chat_cooldown_tics
        obs, rewards, terminated, truncated, infos = self.env.step(motor)
        obs = self._observe(obs, infos)
        return obs, rewards, terminated, truncated, infos
