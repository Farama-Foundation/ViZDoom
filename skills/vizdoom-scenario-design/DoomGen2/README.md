# DoomGen2

A Python library for procedurally generating Doom WAD files for single- and multi-agent
reinforcement learning.

Walls keep their **real shapes**: rectangles, circles, rings and arbitrary polygons become
straight (or segmented round) linedefs following the exact outline. **Voronoi diagrams are
used for placement** — Lloyd-relaxed spots, clipped Voronoi cells, a Delaunay graph and its
minimum spanning tree decide where spawns, pickups and obstacles go while keeping the map
navigable.

## Installation

Vendored inside the `vizdoom-scenario-design` skill from **COMRAD**
(<https://github.com/TTomilin/COMRAD>, specifically
<https://github.com/TTomilin/COMRAD/tree/main/DoomGen2>; MIT licensed, see `LICENSE`). Use
it in place:

```bash
pip install -e ".[dev]"      # from this folder, or: export PYTHONPATH=<this folder>/src
pytest                       # runs tests/ with src/ and examples/ on the path
```

Example scripts write to `examples/output/` next to themselves (git-ignored) unless
`--output` is passed. `acc` (`acc/`, see `acc/LICENSE`) and `zdbsp` (`zdbsp/`, see
`zdbsp/LICENSE`) ship as macOS and Windows binaries; on Linux DoomGen2 falls back
automatically to `acc`/`zdbsp` on `PATH` (get prebuilt Linux binaries or source for ACC from
<https://github.com/ZDoom/acc/releases>, or pass `--acc`). ZDBSP is optional and skipped
automatically when unavailable — ViZDoom builds nodes at load time.

### Changes from upstream COMRAD DoomGen2

This copy fixes bugs that are not yet upstream; each fix has a regression test in `tests/`.
Carry these changes over (or upstream them) when syncing:

- `ProceduralMapBuilder.build` writes a fresh copy of `map_data` and returns it, so repeated
  builds no longer duplicate geometry; `map_data` itself is never modified. Read generated
  geometry from the return value. `WADWriter.save(path, maps=...)` writes exactly the given maps.
- `nav_graph` / `pick_spawn_pairs` treat every line around or between the selected areas
  that `MapTranslator` writes as impassable (`MapTranslator.blocking_edges`, in the WAD's
  rounded coordinates) as a wall. `NavGraph` keeps these barriers, so `nearest_node` never
  snaps a point across a wall (it returns `None` instead) and `is_navigable` agrees.
- `ACSBuilder.compile` never returns stale bytecode and raises instead of returning `None`:
  `FileNotFoundError` when no ACC is found, `RuntimeError` when ACC fails to run or compile.
- `define_door_logic` honours `close_time`; `define_teleport_logic` turns lines tagged
  `source_tag` into teleporters; `define_spawn_enemies` takes an actor class name such as
  `"DoomImp"` (integers raise `ValueError`).
- `run_zdbsp` returns `False` on any failure, has a timeout and touches no other files. It
  only replaces the WAD if the output still holds every input map with a `NODES` lump.
- Hexen-format (ACS) maps keep linedef tags (`Line_SetIdentification`); a tagged line that
  also has a special, or empty `behavior=b""`, raises `ValueError`. Doom thing flags are
  converted to the Hexen layout. Linedef tags outside 0-65535 raise `ValueError` in both
  formats instead of being truncated.
- The package version in `pyproject.toml` matches `doomgen.__version__` (0.4.0).

## Quick Start

```python
from doomgen.abstraction.layout import ConnectionType
from doomgen.builder import ProceduralMapBuilder
from doomgen.geometry.shapes import circle

builder = ProceduralMapBuilder(seed=42)
builder.add_area("Main Hall", shape=(0, 0, 512, 512), floor_texture="FLOOR4_8")
builder.add_area("Armory", shape=(384, 0, 256, 256), floor_texture="CEIL5_1")
builder.add_area("Cave", shape=circle(-900, 400, 256), floor_texture="NUKAGE1")

builder.add_boundary(
    "Main Hall", "Armory", name="Door1", connection_type=ConnectionType.DOOR,
    ceiling_height=0, door_width=128,
)
corridor = builder.add_corridor("Main Hall", "Cave", width=128)

crates = builder.scatter_obstacles(
    "Main Hall", 4, footprint=(64, 64), spacing=64,
    create_areas=True, floor_height=48, wall_texture="CRATE1",
)
(start, goal, _dist), = builder.pick_spawn_pairs(
    ["Main Hall", corridor, "Cave"], 1, min_path_distance=800, obstacles=crates
)
builder.add_thing("PLAYER1_START", *start, angle=0)
builder.add_thing("SHOTGUN", *builder.get_random_point_in_area("Armory"))
builder.build("examples/output/my_map.wad")
```

## Architecture

- **`ProceduralMapBuilder`** (`doomgen/builder.py`): High-level facade for map generation and placement.
- **`PolygonLayout`** (`doomgen/geometry/arrangement.py`): Resolves layered area polygons into regions and classified wall edges (`void_wall` / `solid` / `portal`).
- **Shapes and routing** (`doomgen/geometry/shapes.py`, `routing.py`): `rect`, `circle`, `ring`, `regular_polygon`; straight / L / grid corridor routes and stairs.
- **`doomgen.placement`**: Lloyd relaxation, clipped Voronoi cells, obstacle scattering, Delaunay + MST navigation graphs, max-clearance spots.
- **`MapTranslator`** (`doomgen/doom/translator.py`): Converts edges and the area graph into Doom sectors, sidedefs and linedefs.
- **`ACSBuilder`** (`doomgen/logic/acs_builder.py`): Generates and compiles ACS bytecode via `acc`.
- **`Scenario` / `BatchGenerator`** (`doomgen/batch/`): Parameterised scenario generation and grid sweeps.

Touching areas are separated by solid walls until connected with `connect_adjacent` (or
`auto_connect_touching`); connected edges become two-sided portals with lower/upper
textures so flush sectors can be raised later by ACS.

## Requirements

- Python 3.10+
- `omgifol`, `shapely`, `numpy`, `scipy`, `networkx`
- Optional: `matplotlib` (for `visualize_layout`)
- `acc` (ACS Compiler) — bundled in `acc/` (`acc/LICENSE`) for macOS/Windows; on Linux put `acc` on `PATH` or pass `--acc`.

## Examples

Five self-contained examples live in `examples/` (full index in `examples/README.md`):

```bash
PYTHONPATH=src python examples/geometry_and_placement.py
PYTHONPATH=src python examples/key_maze.py
PYTHONPATH=src python examples/coop_relay.py
PYTHONPATH=src python examples/simple_tag.py --audio --output /tmp/simple_tag_audio.wad
PYTHONPATH=src python examples/deathmatch_arena.py --batch-dir /tmp/arena_batch
```
