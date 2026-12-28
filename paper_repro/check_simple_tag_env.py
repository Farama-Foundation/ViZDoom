"""Fail fast on broken four-player assets or a silent audio renderer."""

import argparse
import sys
from pathlib import Path

import numpy as np


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_repro.marl.envs import make  # noqa: E402


def require_sustained_audio(peaks):
    """Ignore spawn sounds; require recurring signal in each later 16-step block."""
    for agent, values in peaks.items():
        if len(values) != 64 or any(
            np.count_nonzero(np.asarray(values[start : start + 16]) > 0) < 8
            for start in (16, 32, 48)
        ):
            raise RuntimeError(
                f"No sustained prey audio for {agent}: {values}. "
                "Check OpenAL runtime discovery AND compiled-in libsndfile WAV "
                "support; spawn sounds alone do not validate the prey chirp."
            )


def check(scenario, port=47300):
    env = make(
        scenario=scenario,
        num_agents=4,
        resolution="160X120",
        frame_stack=4,
        skip_frames=4,
        seed=42,
        port=port,
    )
    audio = scenario == "simple_tag_audio"
    try:
        for episode in range(3):
            observations, infos = env.reset(seed=42 + episode)
            assert len(observations) == 4
            peaks = {agent: [] for agent in env.possible_agents[:3]}
            for _ in range(64):
                for agent, observation in observations.items():
                    assert env.observation_space(agent).contains(observation)
                    if audio:
                        assert set(observation) == {"observation", "audio"}
                        assert observation["observation"].shape == (120, 160, 12)
                        assert observation["audio"].shape == (120, 160, 8)
                    else:
                        assert observation.shape == (120, 160, 12)
                    assert infos[agent]["USER50"] == 0, "Unexpected capture at rest"
                    assert not infos[agent]["player_dead"], "Dead player after reset"
                    if audio and agent in peaks:
                        peaks[agent].append(int(observation["audio"][..., -2:].max()))
                observations, _, term, trunc, infos = env.step(
                    dict.fromkeys(env.agents, 0)
                )
                assert not any(term.values()) and not any(trunc.values())
            if audio:
                require_sustained_audio(peaks)
                print(f"Reset {episode}: sustained hunter audio passed", flush=True)
        print(
            f"{scenario}: four live players, valid observations, stereo audio checked={audio}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("simple_tag", "simple_tag_audio"))
    parser.add_argument("--base-port", type=int, default=47300)
    args = parser.parse_args()
    check(args.scenario, args.base_port)
