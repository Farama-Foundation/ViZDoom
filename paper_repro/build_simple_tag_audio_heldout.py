"""Bake held-out SimpleTag audio starts without editing training assets.

Each arena's manifest uses paths relative to that manifest, integer map units,
and degrees in [0, 360). Roles are Player0..Player3 / agent_0..agent_3, with
agent_3 the prey. Yaws are independent uniform integer degrees (Hexen THINGS
stores integer angles), not directions toward the center or another player.
Each start keeps the simple_tag_audio config basename for audio/role detection.
Only geometry/spawn placement changes; audio, speeds, rocks and capture rules
come from DoomGen's original SimpleTagAudioScenario.
"""

import argparse
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSET_ROOT = ROOT / "paper_repro/assets/tag_audio_heldout_assets"
DEFAULT_DOOMGEN = Path(os.environ.get("DOOMGEN_DIR", str(ROOT / "DoomGen")))


ARENA_SIZES = (690, 1380)
AGENTS = tuple(f"agent_{index}" for index in range(4))
ROCKS = ((-140, 0), (140, 0))
TRAINING_STARTS = ((-169, -169), (-169, 169), (169, 169), (169, -169))
WALL_MARGIN = 64
ROCK_CLEARANCE = 96  # Distance from rock centers (the rocks have radius 56).
PAIR_CLEARANCE = 128
PREY_CLEARANCE = 160
TRAINING_CLEARANCE = 64
THING = struct.Struct("<HhhhHHH6B")  # Hexen: tid, x, y, z, yaw, type, flags, args.


def replace_checked(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Upstream spawn/config contract changed: {old}")
    return source.replace(old, new)


class _AssetACS:
    """Keep compiler inputs, output and diagnostics inside the asset directory."""

    def __init__(self, source, directory):
        self.source = source
        self.directory = Path(directory).resolve()

    def to_code(self):
        return self.source

    def compile(self, acc_path):
        source = self.directory / "base.acs"
        obj = self.directory / "base.o"
        source.write_text(self.source)
        subprocess.run(
            [str(Path(acc_path).resolve()), str(source), str(obj)],
            cwd=self.directory,
            check=True,
            capture_output=True,
            text=True,
        )
        return obj.read_bytes()


def _make_heldout_scenario(doomgen_dir, config):
    doomgen_dir = Path(doomgen_dir).resolve()
    for directory in (doomgen_dir / "src", doomgen_dir / "examples/benchmark"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    try:
        from simple_tag_audio import SimpleTagAudioScenario
    except ImportError as exc:
        raise ImportError(
            f"Could not import SimpleTagAudioScenario from {doomgen_dir}; "
            "pass --doomgen /path/to/DoomGen or set DOOMGEN_DIR."
        ) from exc

    class HeldoutSimpleTagAudioScenario(SimpleTagAudioScenario):
        def validate_config(self):
            if self.config["arena_size"] not in ARENA_SIZES:
                raise ValueError(f"arena_size must be one of {ARENA_SIZES}")
            config_copy = self.config
            self.config = dict(config_copy, arena_size=690)
            try:
                super().validate_config()
            finally:
                self.config = config_copy

        def build_acs(self):
            source = super().build_acs().to_code()
            source = replace_checked(
                source, "tag_rotation = Random(0, 3);", "tag_rotation = 0;"
            )
            source = replace_checked(
                source,
                "int dest = 2000 + ((pn + tag_rotation) % 4);",
                "int dest = 2000 + pn;",
                count=2,
            )
            source = replace_checked(
                source,
                "SetActorAngle(0, VectorAngle(-GetActorX(0), -GetActorY(0)));",
                "SetActorAngle(0, GetActorAngle(dest));",
                count=2,
            )
            return _AssetACS(source, self.config["build_dir"])

    return HeldoutSimpleTagAudioScenario(config)


def sample_poses(arena_size, seed):
    """Rejection-sample safe, unfamiliar XY, then independently draw four yaws."""
    if arena_size not in ARENA_SIZES:
        raise ValueError(f"arena_size must be one of {ARENA_SIZES}")
    rng = random.Random(seed)
    limit = arena_size // 2 - WALL_MARGIN
    positions = []
    for role in range(4):
        for _ in range(100000):
            xy = (rng.randint(-limit, limit), rng.randint(-limit, limit))
            if any(math.dist(xy, rock) < ROCK_CLEARANCE for rock in ROCKS):
                continue
            if any(
                math.dist(xy, start) < TRAINING_CLEARANCE for start in TRAINING_STARTS
            ):
                continue
            clearance = PREY_CLEARANCE if role == 3 else PAIR_CLEARANCE
            if any(math.dist(xy, other) < clearance for other in positions):
                continue
            positions.append(xy)
            break
        else:
            raise RuntimeError(f"Cannot sample arena {arena_size}, seed {seed}")
    return {agent: [*xy, rng.randrange(360)] for agent, xy in zip(AGENTS, positions)}


def wad_lumps(data):
    """Return validated directory entries without rewriting/reordering the WAD."""
    if len(data) < 12:
        raise ValueError("Truncated WAD header")
    magic, count, directory = struct.unpack_from("<4sii", data)
    if magic not in (b"PWAD", b"IWAD") or count < 0 or directory < 12:
        raise ValueError("Invalid WAD header")
    if directory + 16 * count > len(data):
        raise ValueError("Truncated WAD directory")
    lumps = []
    for index in range(count):
        offset, size, name = struct.unpack_from("<ii8s", data, directory + 16 * index)
        if offset < 0 or size < 0 or offset + size > len(data):
            raise ValueError("Invalid WAD lump bounds")
        lumps.append((name.rstrip(b"\0").decode("ascii"), offset, size))
    return lumps


def bake_poses(base, poses):
    """Change only four MAP_SPOT X/Y/yaw fields; preserve every other byte."""
    if set(poses) != set(AGENTS):
        raise ValueError("Expected exactly agent_0 through agent_3")
    lumps = wad_lumps(base)
    things = [(offset, size) for name, offset, size in lumps if name == "THINGS"]
    if len(things) != 1 or not any(name == "BEHAVIOR" for name, _, _ in lumps):
        raise ValueError("Expected one Hexen-format map")
    offset, size = things[0]
    if size % THING.size:
        raise ValueError("Invalid Hexen THINGS length")
    result = bytearray(base)
    seen = set()
    for start in range(offset, offset + size, THING.size):
        tid, _, _, _, _, kind, *_ = THING.unpack_from(base, start)
        if not 2000 <= tid <= 2003:
            continue
        if kind != 9001 or tid in seen:
            raise ValueError("Expected one MAP_SPOT per role")
        seen.add(tid)
        x, y, yaw = poses[AGENTS[tid - 2000]]
        if any(int(value) != value for value in (x, y, yaw)) or not 0 <= yaw < 360:
            raise ValueError("Poses must use integer coordinates and yaw in [0, 360)")
        struct.pack_into("<hh", result, start + 2, x, y)
        struct.pack_into("<H", result, start + 8, yaw)
    if seen != {2000, 2001, 2002, 2003}:
        raise ValueError("Missing role MAP_SPOT")
    return bytes(result)


def build_assets(
    output=ASSET_ROOT,
    episodes=50,
    seed=20000,
    acc=None,
    doomgen=DEFAULT_DOOMGEN,
):
    """Build geometry and compile once per arena, then clone for every seed."""
    output = Path(output).resolve()
    scenarios_root = (ROOT / "scenarios").resolve()
    if output == scenarios_root or scenarios_root in output.parents:
        raise ValueError(
            f"Output must not overwrite training scenarios in {scenarios_root}"
        )
    if episodes < 1:
        raise ValueError("episodes must be positive")
    doomgen = Path(doomgen).resolve()
    acc = Path(acc if acc is not None else doomgen / "acc/acc").resolve()
    if not acc.is_file():
        raise FileNotFoundError(f"ACC executable not found: {acc}")
    template = (ROOT / "scenarios/simple_tag_audio.cfg").read_text()
    manifests = []
    for size in ARENA_SIZES:
        directory = output / f"arena_{size}"
        directory.mkdir(parents=True, exist_ok=True)
        scenario = _make_heldout_scenario(
            doomgen,
            {"arena_size": size, "acc_path": str(acc), "build_dir": str(directory)},
        )
        base_path = directory / "base.wad"
        scenario.generate(base_path)
        base = base_path.read_bytes()
        starts = {}
        for start_seed in range(seed, seed + episodes):
            poses = sample_poses(size, start_seed)
            wad = bake_poses(base, poses)
            stem = f"start_{start_seed}"
            start_directory = directory / stem
            start_directory.mkdir(exist_ok=True)
            wad_name = "simple_tag_audio.wad"
            cfg_name = "simple_tag_audio.cfg"
            (start_directory / wad_name).write_bytes(wad)
            config = replace_checked(
                template,
                "doom_scenario_path = simple_tag_audio.wad",
                f"doom_scenario_path = {wad_name}",
            )
            (start_directory / cfg_name).write_text(config)
            starts[str(start_seed)] = {
                "config_file": f"{stem}/{cfg_name}",
                "wad_file": f"{stem}/{wad_name}",
                "wad_sha256": hashlib.sha256(wad).hexdigest(),
                "expected_poses": poses,
            }
        manifest = directory / "manifest.json"
        manifest.write_text(
            json.dumps({"arena_size": size, "starts": starts}, indent=2) + "\n"
        )
        manifests.append(manifest)
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ASSET_ROOT)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--doomgen", type=Path, default=DEFAULT_DOOMGEN)
    parser.add_argument("--acc", type=Path, default=None)
    args = parser.parse_args()
    for manifest in build_assets(
        args.output, args.episodes, args.seed, args.acc, args.doomgen
    ):
        print(f"Generated {manifest}", flush=True)


if __name__ == "__main__":
    main()
