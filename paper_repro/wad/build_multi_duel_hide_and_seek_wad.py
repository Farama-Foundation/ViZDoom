"""Build scenarios/multi_duel_hide_and_seek.wad from scenarios/multi_duel.wad.

The map is the multi_duel corridor (512 wide, walls at x = -384 / 128, an
instant-death nukage pit in the middle, 56 deathmatch starts on the two end
strips) with the pit shortened by 200 units on each side, so both strips are
296 deep instead of 96:

    north strip  y in [120, 416]   (gate line id 1 at y = 320)
    pit          y in [-248, 120]  (64-unit 45-degree chamfers at the walls,
                                    SFALL1 decorations 64 units from each edge)
    south strip  y in [-544, -248] (gate line id 2 at y = -448)

The two gate lines are invisible two-sided lines inside the strip sectors. They
start as `blockplayers`; the ACS (paper_repro/wad/multi_duel_hide_and_seek.acs)
keeps the one on the shooter's side blocking (shooter confined to the back 96
units, rockets fly over it) and clears the one on the hider's side.

Usage (acc 1.60, https://github.com/rheit/acc, must be on PATH or given):

    python paper_repro/wad/build_multi_duel_hide_and_seek_wad.py [--acc /path/to/acc]

Afterwards run `make -j` so the package copy in bin/pythonX/vizdoom/scenarios/
is refreshed (training/eval load the wad from there).
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_WAD = REPO_ROOT / "scenarios" / "multi_duel.wad"
TARGET_WAD = REPO_ROOT / "scenarios" / "multi_duel_hide_and_seek.wad"
ACS_SOURCE = Path(__file__).with_name("multi_duel_hide_and_seek.acs")

# The vanilla RocketLauncher has +WEAPON.NOAUTOFIRE: once it has clicked empty a
# held attack button never fires again, so a policy holding ATTACK would get one
# rocket per round. Same weapon otherwise; the projectile is the vanilla Rocket.
DECORATE = b"""ACTOR DuelRocketLauncher : RocketLauncher
{
  -WEAPON.NOAUTOFIRE
}
"""

NORTH_SECTOR = 1
SOUTH_SECTOR = 2
GATE_NORTH_ID = 1
GATE_SOUTH_ID = 2
GATE_NORTH_Y = 320.0
GATE_SOUTH_Y = -448.0
WALL_WEST_X = -384.0
WALL_EAST_X = 128.0

# (x, y) -> new y for the vertices that move (identified by coordinates so the
# script does not depend on SLADE's vertex numbering)
VERTEX_MOVES = {
    # south pit edge + chamfer ends
    (-320.0, -448.0): -248.0,
    (64.0, -448.0): -248.0,
    (-384.0, -512.0): -312.0,
    (128.0, -512.0): -312.0,
    # south SFALL1 decorations (64 long, 64 from the pit edge)
    (-384.0, -320.0): -184.0,
    (-384.0, -256.0): -120.0,
    (128.0, -320.0): -184.0,
    (128.0, -256.0): -120.0,
    # north pit edge + chamfer ends
    (-320.0, 320.0): 120.0,
    (64.0, 320.0): 120.0,
    (-384.0, 384.0): 184.0,
    (128.0, 384.0): 184.0,
    # north SFALL1 decorations
    (-384.0, 128.0): -8.0,
    (-384.0, 192.0): 56.0,
    (128.0, 128.0): -8.0,
    (128.0, 192.0): 56.0,
}


# ----------------------------------------------------------------------------
# wad + UDMF helpers
# ----------------------------------------------------------------------------
def read_lumps(path: Path) -> list[tuple[str, bytes]]:
    data = path.read_bytes()
    ident, count, offset = struct.unpack("<4sii", data[:12])
    if ident not in (b"PWAD", b"IWAD"):
        raise ValueError(f"{path} is not a wad")
    lumps = []
    for index in range(count):
        entry = data[offset + 16 * index : offset + 16 * index + 16]
        start, size, name = struct.unpack("<ii8s", entry)
        lumps.append((name.rstrip(b"\0").decode("ascii"), data[start : start + size]))
    return lumps


def write_wad(path: Path, lumps: list[tuple[str, bytes]]) -> None:
    body = bytearray()
    directory = bytearray()
    position = 12
    for name, data in lumps:
        directory += struct.pack(
            "<ii8s", position if data else 0, len(data), name.encode("ascii")
        )
        body += data
        position += len(data)
    header = struct.pack("<4sii", b"PWAD", len(lumps), 12 + len(body))
    path.write_bytes(header + bytes(body) + bytes(directory))


_BLOCK_RE = re.compile(r"(\w+)\s*(//[^\n]*)?\s*\{([^}]*)\}", re.S)
_FIELD_RE = re.compile(r"(\w+)\s*=\s*([^;]+);")


class Block:
    def __init__(self, kind: str, fields: list[tuple[str, str]]):
        self.kind = kind
        self.fields = fields

    def get(self, key: str, default=None):
        for name, value in self.fields:
            if name == key:
                return value
        return default

    def set(self, key: str, value: str) -> None:
        for index, (name, _) in enumerate(self.fields):
            if name == key:
                self.fields[index] = (name, value)
                return
        self.fields.append((key, value))

    def render(self, index: int) -> str:
        lines = [f"{self.kind}//#{index}", "{"]
        terminator = ";"
        lines += [name + "=" + value + terminator for name, value in self.fields]
        lines += ["}", ""]
        return "\n".join(lines)


def parse_textmap(text: str) -> tuple[str, list[Block]]:
    header_end = text.index("namespace")
    header_end = text.index(";", header_end) + 1
    header = text[:header_end]
    blocks = [
        Block(kind, _FIELD_RE.findall(body))
        for kind, _comment, body in _BLOCK_RE.findall(text[header_end:])
    ]
    return header, blocks


def render_textmap(header: str, blocks: list[Block]) -> str:
    counters: dict[str, int] = {}
    parts = [header.strip(), ""]
    for block in blocks:
        index = counters.get(block.kind, 0)
        counters[block.kind] = index + 1
        parts.append(block.render(index))
    return "\n".join(parts) + "\n"


def fnum(value: str) -> float:
    return float(value)


def fmt(value: float) -> str:
    return f"{value:.3f}"


# ----------------------------------------------------------------------------
# map edit
# ----------------------------------------------------------------------------
def edit_geometry(blocks: list[Block]) -> None:
    by_kind: dict[str, list[Block]] = {}
    for block in blocks:
        by_kind.setdefault(block.kind, []).append(block)
    vertices = by_kind["vertex"]
    linedefs = by_kind["linedef"]
    sidedefs = by_kind["sidedef"]

    moved = 0
    for vertex in vertices:
        key = (fnum(vertex.get("x")), fnum(vertex.get("y")))
        if key in VERTEX_MOVES:
            vertex.set("y", fmt(VERTEX_MOVES[key]))
            moved += 1
    if moved != len(VERTEX_MOVES):
        raise RuntimeError(
            f"expected to move {len(VERTEX_MOVES)} vertices, found {moved} - "
            "is scenarios/multi_duel.wad the expected corridor?"
        )

    def add_vertex(x: float, y: float) -> int:
        block = Block("vertex", [("x", fmt(x)), ("y", fmt(y))])
        vertices.append(block)
        blocks.insert(_last_index_of(blocks, "vertex") + 1, block)
        return len(vertices) - 1

    def add_sidedef(sector: int) -> int:
        block = Block("sidedef", [("sector", str(sector))])
        sidedefs.append(block)
        blocks.insert(_last_index_of(blocks, "sidedef") + 1, block)
        return len(sidedefs) - 1

    def split_wall(x: float, y: float) -> int:
        """Split the one-sided wall line at x passing through y; return new vertex."""
        for line in linedefs:
            v1 = vertices[int(line.get("v1"))]
            v2 = vertices[int(line.get("v2"))]
            x1, y1 = fnum(v1.get("x")), fnum(v1.get("y"))
            x2, y2 = fnum(v2.get("x")), fnum(v2.get("y"))
            if x1 != x or x2 != x or line.get("sideback") is not None:
                continue
            if min(y1, y2) < y < max(y1, y2):
                new_vertex = add_vertex(x, y)
                # copy the sidedef so both halves keep texture/offset
                front = sidedefs[int(line.get("sidefront"))]
                copy = Block("sidedef", list(front.fields))
                sidedefs.append(copy)
                blocks.insert(_last_index_of(blocks, "sidedef") + 1, copy)
                second = Block("linedef", list(line.fields))
                second.set("v1", str(new_vertex))
                second.set("sidefront", str(len(sidedefs) - 1))
                line.set("v2", str(new_vertex))
                linedefs.append(second)
                blocks.insert(_last_index_of(blocks, "linedef") + 1, second)
                return new_vertex
        raise RuntimeError(f"no one-sided wall at x={x} spanning y={y}")

    def add_gate(y: float, sector: int, line_id: int) -> None:
        west = split_wall(WALL_WEST_X, y)
        east = split_wall(WALL_EAST_X, y)
        front = add_sidedef(sector)
        back = add_sidedef(sector)
        gate = Block(
            "linedef",
            [
                ("v1", str(west)),
                ("v2", str(east)),
                ("sidefront", str(front)),
                ("sideback", str(back)),
                ("twosided", "true"),
                ("blockplayers", "true"),
                ("id", str(line_id)),
            ],
        )
        linedefs.append(gate)
        blocks.insert(_last_index_of(blocks, "linedef") + 1, gate)

    add_gate(GATE_NORTH_Y, NORTH_SECTOR, GATE_NORTH_ID)
    add_gate(GATE_SOUTH_Y, SOUTH_SECTOR, GATE_SOUTH_ID)

    # sanity: every deathmatch start must still be on a strip (ACS relocates
    # the players anyway, but the engine spawn must not be inside the pit)
    for thing in by_kind["thing"]:
        y = fnum(thing.get("y"))
        if not (120.0 + 16 <= y <= 416.0 - 16 or -544.0 + 16 <= y <= -248.0 - 16):
            raise RuntimeError(f"deathmatch start at y={y} is not on a strip")


def _last_index_of(blocks: list[Block], kind: str) -> int:
    for index in range(len(blocks) - 1, -1, -1):
        if blocks[index].kind == kind:
            return index
    return len(blocks) - 1


def compile_acs(acc: str, source: Path) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "behavior.o"
        acc_path = Path(shutil.which(acc) or acc).resolve()
        # zcommon.acs and friends live next to the compiler binary
        cmd = [str(acc_path), "-i", str(acc_path.parent), str(source), str(out)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not out.exists():
            err_file = source.with_suffix(".err")
            details = err_file.read_text() if err_file.exists() else ""
            raise RuntimeError(
                f"acc failed ({result.returncode}):\n{result.stdout}\n{result.stderr}\n{details}"
            )
        return out.read_bytes()


def build(
    acc: str, source_wad: Path = SOURCE_WAD, target_wad: Path = TARGET_WAD
) -> None:
    lumps = read_lumps(source_wad)
    names = [name for name, _ in lumps]
    if "TEXTMAP" not in names:
        raise RuntimeError(f"{source_wad} has no TEXTMAP (UDMF) lump")

    header, blocks = parse_textmap(dict(lumps)["TEXTMAP"].decode("latin1"))
    edit_geometry(blocks)
    textmap = render_textmap(header, blocks).encode("latin1")
    behavior = compile_acs(acc, ACS_SOURCE)
    scripts = ACS_SOURCE.read_bytes()

    out_lumps: list[tuple[str, bytes]] = []
    for name, data in lumps:
        if name == "TEXTMAP":
            data = textmap
        elif name == "BEHAVIOR":
            data = behavior
        elif name == "SCRIPTS":
            data = scripts
        elif name == "ZNODES":
            continue  # geometry changed, let the engine rebuild the nodes
        elif name == "DECORATE":
            continue  # re-added below
        out_lumps.append((name, data))
    if "BEHAVIOR" not in names or "SCRIPTS" not in names:
        raise RuntimeError("source wad must contain BEHAVIOR and SCRIPTS lumps")
    # global (non-map) lump: must sit outside the MAP01 ... ENDMAP block
    out_lumps.append(("DECORATE", DECORATE))
    write_wad(target_wad, out_lumps)
    print(
        f"wrote {target_wad} ({target_wad.stat().st_size} bytes): "
        f"{len(blocks)} UDMF blocks, BEHAVIOR {len(behavior)} B, SCRIPTS {len(scripts)} B"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--acc", default=shutil.which("acc"), help="path to acc 1.60")
    parser.add_argument("--source", type=Path, default=SOURCE_WAD)
    parser.add_argument("--output", type=Path, default=TARGET_WAD)
    args = parser.parse_args(argv)
    if not args.acc:
        print("acc not found; pass --acc /path/to/acc", file=sys.stderr)
        return 2
    build(args.acc, args.source, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
