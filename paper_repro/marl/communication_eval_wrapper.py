"""Paper evaluation subclass of CommunicationWrapper with causal message interventions."""

from __future__ import annotations

import numpy as np

from vizdoom.pettingzoo_wrapper.modalities.communication import CommunicationWrapper


DELIVERY_MODES = ("natural", "silence", "swap", "random")


class CommunicationEvalWrapper(CommunicationWrapper):
    """Adds causal channel delivery interventions and observer-only diagnostic infos.

    ``delivery`` transforms an accepted send before the engine executes ``say``:
      - ``"natural"``: deliver the chosen token unchanged
      - ``"silence"``: suppress transmission (still consumes cooldown and records intended token)
      - ``"swap"``: reverse non-silent symbol order (``S00 <-> S01`` for two symbols)
      - ``"random"``: deliver a uniform non-silent token drawn from ``delivery_seed``

    ``observer_info`` attaches observer-only ground-truth fields (``communication_secret``,
    ``communication_slot0_color``, first intended/delivered message, and delivery counts)
    to ``infos`` without exposing them in policy observations.
    """

    def __init__(
        self,
        env,
        *,
        communication: bool = True,
        chat_cooldown_tics: int = 35,
        chat_tokens=None,
        delivery: str = "natural",
        delivery_seed: int | None = None,
        observer_info: bool = False,
    ) -> None:
        if delivery not in DELIVERY_MODES:
            raise ValueError(f"delivery must be one of {DELIVERY_MODES}")
        self.delivery = delivery
        self.observer_info = bool(observer_info)
        self._delivery_rng = np.random.default_rng(delivery_seed)
        self._delivered: dict[str, int] = {}
        self._first_message: dict[str, tuple[int, int, float]] = {}
        super().__init__(
            env,
            communication=communication,
            chat_cooldown_tics=chat_cooldown_tics,
            chat_tokens=chat_tokens,
        )

    def _reset_episode_state(self, agents) -> None:
        super()._reset_episode_state(agents)
        self._delivered = dict.fromkeys(agents, 0)
        self._first_message = {a: (0, 0, -1.0) for a in agents}

    def delivered_message(self, message: int) -> int:
        """Map an accepted token index to the index the engine will say."""
        if self.delivery == "natural":
            return message
        if self.delivery == "silence":
            return 0
        symbols = len(self.chat_tokens) - 1
        if self.delivery == "swap":
            return symbols + 1 - message
        return int(self._delivery_rng.integers(1, symbols + 1))

    def _deliver_message(self, agent: str, message: int) -> int:
        delivered = self.delivered_message(message)
        if delivered:
            self._delivered[agent] += 1
        if self._first_message[agent][0] == 0:
            seconds = max(0, self._tics[agent] - self._start_tics[agent]) / 35.0
            self._first_message[agent] = (message, delivered, seconds)
        return delivered

    def _observe_extra(
        self,
        agent: str,
        info: dict,
        secret: float | None,
        slot0_color: float | None,
    ) -> None:
        if not self.observer_info:
            return
        info["communication_secret"] = float(-1 if secret is None else secret)
        info["communication_slot0_color"] = float(
            -1 if slot0_color is None else slot0_color
        )
        first = self._first_message[agent]
        info["communication_first_intended_message"] = float(first[0])
        info["communication_first_delivered_message"] = float(first[1])
        info["communication_first_message_seconds"] = float(first[2])
        info["communication_messages_delivered"] = float(self._delivered[agent])
