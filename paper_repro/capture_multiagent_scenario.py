"""Capture one synchronised multi-agent snapshot of a ViZDoom scenario.

Usage: python paper_repro/capture_multiagent_scenario.py SCENARIO --agents N
       --tics T --out snapshot.pkl [--say S01] [--seed 7]

Every player runs in its own process with the training game setup
(``configure_doom_game``), plays a fixed scripted policy for T steps and then
saves its egocentric screen, pose, notifications and audio buffer. The host
also saves the object list, and the map lines (plus pits and gates for UDMF
maps) are read from the WAD, for a top-down view.
"""

import argparse
import multiprocessing as mp
import pickle
import queue as queue_module
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

import vizdoom as vzd
from vizdoom.pettingzoo_wrapper.core.base_env import configure_doom_game


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_repro.marl.envs.modalities.audio import AUDIO_BUFFER_TICS  # noqa: E402
from paper_repro.marl.envs.scenarios import SCENARIOS  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def scripted_action(n_buttons, rng):
    # Independent 30% button press probability per step; seeded so snapshots reproduce.
    return (rng.random(n_buttons) < 0.3).astype(float).tolist()


def player(idx, args, queue):
    spec = SCENARIOS.get(args.scenario.lower())
    game = configure_doom_game(
        config_path=str(ROOT / "scenarios" / f"{args.scenario}.cfg"),
        resolution=args.resolution,
        audio_sampling_rate=vzd.SamplingRate.SR_22050,
        audio_buffer_size=AUDIO_BUFFER_TICS,
        ticrate=vzd.DEFAULT_TICRATE,
        async_mode=False,
        timeout=None,
        seed=args.seed,
        is_host=idx == 0,
        num_agents=args.agents,
        host_address="127.0.0.1",
        port=args.port,
        netmode=0,
        agent_idx=idx,
        player_colorsets=None if spec is None else spec.player_colorsets,
    )
    for var in (
        vzd.GameVariable.POSITION_X,
        vzd.GameVariable.POSITION_Y,
        vzd.GameVariable.ANGLE,
    ):
        game.add_available_game_variable(var)
    game.set_objects_info_enabled(True)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.init()
    rng = np.random.default_rng(args.seed * 100 + idx)
    n = game.get_available_buttons_size()
    frames = []  # per step, so audio plots can pick a step where the prey is audible
    for t in range(args.tics):
        if args.say and idx == 0 and t == args.tics - 6:
            game.send_game_command(f"say {args.say}")
        frozen = args.still is not None and idx in args.still
        game.make_action([0.0] * n if frozen else scripted_action(n, rng), args.skip)
        if game.is_episode_finished():  # a random USE can end it: keep the last frame
            break
        state = game.get_state()
        frames.append(
            {
                "screen": state.screen_buffer.copy(),
                "pos": (
                    game.get_game_variable(vzd.GameVariable.POSITION_X),
                    game.get_game_variable(vzd.GameVariable.POSITION_Y),
                ),
                "angle": game.get_game_variable(vzd.GameVariable.ANGLE),
                "notifications": state.notifications_buffer,
                "audio": (
                    None if state.audio_buffer is None else state.audio_buffer.copy()
                ),
                "objects": [
                    (o.name, o.position_x, o.position_y) for o in state.objects
                ],
            }
        )
    out = dict(frames[-1], idx=idx, frames=frames)
    queue.put(out)
    # no game.close(): in a netgame it can block holding the GIL before the
    # queue feeder has sent the snapshot; the parent terminates this process
    time.sleep(3600)


def udmf_map(text):
    """Lines, pits (death-sector outlines) and gates (player-blocking lines) of a UDMF map.

    Read from the file rather than the engine: scripts may toggle line flags at
    runtime (e.g. the hide-and-seek gate), so a separate engine instance would
    not match the netgame.
    """
    text = re.sub(r"//[^\n]*", "", text)
    blocks = {}
    for kind, body in re.findall(r"(\w+)\s*\{([^}]*)\}", text):
        fields = [f.split("=", 1) for f in body.split(";") if "=" in f]
        blocks.setdefault(kind, []).append(
            {k.strip(): v.strip().strip('"') for k, v in fields}
        )
    verts = [(float(v["x"]), float(v["y"])) for v in blocks["vertex"]]
    side_sector = [int(s["sector"]) for s in blocks["sidedef"]]
    pit_sectors = {
        i for i, s in enumerate(blocks["sector"]) if s.get("special") == "115"
    }  # instant death
    lines, gates, pit_edges = [], [], {}
    for l in blocks["linedef"]:
        v1, v2 = int(l["v1"]), int(l["v2"])
        front = side_sector[int(l["sidefront"])]
        back = side_sector[int(l["sideback"])] if "sideback" in l else None
        seg = (*verts[v1], *verts[v2])
        if l.get("blockplayers") == "true" and front == back:
            gates.append(seg)
            continue
        lines.append((*seg, l.get("blocking") == "true" or back is None))
        for sector in {front, back} & pit_sectors:
            pit_edges.setdefault(sector, []).append((v1, v2))
    pits = []
    for edges in pit_edges.values():  # chain the outline into one closed ring
        nbrs = {}
        for a, b in edges:
            nbrs.setdefault(a, []).append(b)
            nbrs.setdefault(b, []).append(a)
        ring, prev = [edges[0][0]], None
        while True:
            nxt = next(v for v in nbrs[ring[-1]] if v != prev)
            if nxt == ring[0]:
                break
            prev = ring[-1]
            ring.append(nxt)
        pits.append([verts[v] for v in ring])
    return lines, pits, gates


def read_lumps(wad_path):
    data = Path(wad_path).read_bytes()
    count, offset = struct.unpack("<4xii", data[:12])
    lumps = {}
    for i in range(count):
        pos, size, name = struct.unpack(
            "<ii8s", data[offset + 16 * i : offset + 16 * i + 16]
        )
        lumps.setdefault(name.rstrip(b"\0").decode(), (pos, size))
    return data, lumps


def wad_lines(wad_path):
    """(x1, y1, x2, y2, blocking) from a binary-format map, or None for UDMF."""
    data, lumps = read_lumps(wad_path)
    if "LINEDEFS" not in lumps or "VERTEXES" not in lumps:
        return None
    pos, size = lumps["VERTEXES"]
    verts = [
        struct.unpack("<hh", data[pos + 4 * i : pos + 4 * i + 4])
        for i in range(size // 4)
    ]
    pos, size = lumps["LINEDEFS"]
    hexen = (
        "BEHAVIOR" in lumps
    )  # Hexen linedefs: v1 v2 flags special args[5] front back
    fmt, step = ("<HHHB5BHH", 16) if hexen else ("<HHHHHHH", 14)
    lines = []
    for i in range(size // step):
        fields = struct.unpack(fmt, data[pos + step * i : pos + step * (i + 1)])
        v1, v2, flags, back = fields[0], fields[1], fields[2], fields[-1]
        lines.append((*verts[v1], *verts[v2], bool(flags & 1) or back == 0xFFFF))
    return lines


def map_geometry(scenario):
    """Snapshot fields for the top-down view: lines, plus pits and gates for UDMF maps."""
    wad = ROOT / "scenarios" / f"{scenario}.wad"
    lines = wad_lines(wad)
    if lines is not None:
        return {"lines": lines}
    data, lumps = read_lumps(wad)
    if "TEXTMAP" in lumps:
        pos, size = lumps["TEXTMAP"]
        lines, pits, gates = udmf_map(data[pos : pos + size].decode())
        return {"lines": lines, "pits": pits, "gates": gates}
    return {"lines": map_lines(scenario)}


def map_lines(scenario):
    # UDMF maps: sectors info (hangs 4-player netgames, so a separate instance)
    game = vzd.DoomGame()
    game.load_config(str(ROOT / "scenarios" / f"{scenario}.cfg"))
    game.set_window_visible(False)
    game.set_sectors_info_enabled(True)
    game.init()
    lines = [
        (l.x1, l.y1, l.x2, l.y2, l.is_blocking)
        for s in game.get_state().sectors
        for l in s.lines
    ]
    game.close()
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--tics", type=int, default=20)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--port", type=int, default=5130)
    parser.add_argument("--resolution", default="160X120")
    parser.add_argument("--say")
    parser.add_argument("--still", type=int, nargs="*", help="players that stay idle")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snaps = None
    for attempt in range(
        6
    ):  # netgame handshakes occasionally stall: retry on a new port
        queue = mp.Queue()
        procs = [
            mp.Process(target=player, args=(i, args, queue), daemon=True)
            for i in range(args.agents)
        ]
        for p in procs:  # host first, then the joiners
            p.start()
            time.sleep(1.0)
        try:
            snaps = sorted(
                (queue.get(timeout=60) for _ in procs), key=lambda s: s["idx"]
            )
        except queue_module.Empty:
            print(f"attempt {attempt} stalled, retrying", flush=True)
            args.port += 7
        for p in procs:  # netgame close() can block once peers left: just stop them
            p.terminate()
        if snaps is not None:
            break
    if snaps is None:
        raise RuntimeError("could not start the netgame")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        pickle.dumps(
            {"scenario": args.scenario, "players": snaps, **map_geometry(args.scenario)}
        )
    )
    print(
        f"saved {args.out}: "
        + ", ".join(f"P{s['idx']}@({s['pos'][0]:.0f},{s['pos'][1]:.0f})" for s in snaps)
    )


if __name__ == "__main__":
    main()
