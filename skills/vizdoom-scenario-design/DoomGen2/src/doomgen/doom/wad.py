"""WAD file creation and manipulation via omgifol."""

from __future__ import annotations

import shutil
import struct
import subprocess
import tempfile
import warnings
from typing import Optional, Any
from pathlib import Path

try:
    from omg import WAD, MapEditor as OMGMapEditor
    from omg.mapedit import Vertex, Linedef, Sidedef, Sector, Thing
    from omg.mapedit import ZLinedef, ZThing  # Hexen format for ACS support
    OMGIFOL_AVAILABLE = True
except ImportError:
    OMGIFOL_AVAILABLE = False
    WAD = None


LINE_SET_IDENTIFICATION = 121


class WADWriter:
    """High-level wrapper for WAD file creation."""

    def __init__(self, wad_type: str = "PWAD"):
        """Create a new WAD container."""
        if not OMGIFOL_AVAILABLE:
            raise ImportError(
                "omgifol is required for WAD creation. "
                "Install with: pip install omgifol"
            )

        self.wad = WAD()
        self.wad_type = wad_type
        self.maps: dict[str, Any] = {}

    def create_map(self, name: str = "MAP01") -> 'DoomMapData':
        """Create and register a new map."""
        if name in self.maps:
            raise ValueError(f"Map {name} already exists")

        map_data = DoomMapData(name)
        self.maps[name] = map_data
        return map_data

    def get_map(self, name: str) -> 'DoomMapData':
        """Return a previously created map."""
        if name not in self.maps:
            raise KeyError(f"Map {name} does not exist")
        return self.maps[name]

    def add_lump(self, name: str, data: bytes) -> None:
        """Add a non-map lump to the WAD."""
        from omg.lump import Lump
        self.wad.data[name] = Lump(data)

    def save(self, filepath: str | Path, maps: dict[str, 'DoomMapData'] | None = None) -> None:
        """Write the WAD to disk, with exactly `maps` (default: the registered maps)."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        for name in list(self.wad.maps.keys()):
            del self.wad.maps[name]
        for name, map_data in (self.maps if maps is None else maps).items():
            self._build_map(name, map_data)

        self.wad.to_file(str(filepath))

    def _build_map(self, name: str, map_data: 'DoomMapData') -> None:
        """Convert `DoomMapData` into omgifol structures."""
        if map_data.scripts and not map_data.behavior:
            raise ValueError(
                "map_data.scripts is set without compiled map_data.behavior; call acs.compile() first"
            )
        if map_data.behavior is not None and len(map_data.behavior) == 0:
            raise ValueError("map_data.behavior is empty; pass compiled ACS bytecode or None")
        editor = OMGMapEditor()
        use_hexen_format = map_data.behavior is not None

        if use_hexen_format:
            editor.Linedef = ZLinedef
            editor.Thing = ZThing

        for v in map_data.vertices:
            editor.vertexes.append(Vertex(x=v['x'], y=v['y']))

        for s in map_data.sectors:
            sector_kwargs = {
                'z_floor': s.get('floor_height', 0),
                'z_ceil': s.get('ceiling_height', 128),
                'tx_floor': s.get('floor_texture', 'FLOOR4_8'),
                'tx_ceil': s.get('ceiling_texture', 'CEIL3_5'),
                'light': s.get('light_level', 160),
                'type': s.get('special', 0),
                'tag': s.get('tag', 0)
            }
            standard_keys = {'floor_height', 'ceiling_height', 'floor_texture', 'ceiling_texture', 'light_level', 'special', 'tag'}
            for k, v in s.items():
                if k not in standard_keys:
                    sector_kwargs[k] = v

            editor.sectors.append(Sector(**sector_kwargs))

        for sd in map_data.sidedefs:
            side_kwargs = {
                'off_x': sd.get('x_offset', 0),
                'off_y': sd.get('y_offset', 0),
                'tx_up': sd.get('upper_texture', '-'),
                'tx_low': sd.get('lower_texture', '-'),
                'tx_mid': sd.get('middle_texture', 'STARTAN2'),
                'sector': sd.get('sector', 0)
            }
            standard_keys = {'x_offset', 'y_offset', 'upper_texture', 'lower_texture', 'middle_texture', 'sector'}
            for k, v in sd.items():
                if k not in standard_keys:
                    side_kwargs[k] = v

            editor.sidedefs.append(Sidedef(**side_kwargs))

        for i, ld in enumerate(map_data.linedefs):
            if not 0 <= ld.get('tag', 0) <= 0xFFFF:
                raise ValueError(f"linedef {i}: tag {ld['tag']} is outside the 16-bit range 0-65535")

        if use_hexen_format:
            for i, ld in enumerate(map_data.linedefs):
                action = ld.get('special', 0)
                args = [ld.get(f'arg{k}', 0) for k in range(5)]
                tag = ld.get('tag', 0)
                if tag:
                    if action or any(args):
                        raise ValueError(
                            f"linedef {i}: Hexen-format (ACS) maps have no linedef tag field; "
                            f"pass tag {tag} through the special's args instead"
                        )
                    action = LINE_SET_IDENTIFICATION
                    args = [tag & 0xFF, 0, 0, 0, (tag >> 8) & 0xFF]
                editor.linedefs.append(ZLinedef(
                    vx_a=ld['start_vertex'],
                    vx_b=ld['end_vertex'],
                    flags=ld.get('flags', 1),
                    action=action,
                    arg0=args[0],
                    arg1=args[1],
                    arg2=args[2],
                    arg3=args[3],
                    arg4=args[4],
                    front=ld.get('front_sidedef', -1),
                    back=ld.get('back_sidedef', -1)
                ))
        else:
            for ld in map_data.linedefs:
                editor.linedefs.append(Linedef(
                    vx_a=ld['start_vertex'],
                    vx_b=ld['end_vertex'],
                    flags=ld.get('flags', 1),
                    action=ld.get('special', 0),
                    tag=ld.get('tag', 0),
                    front=ld.get('front_sidedef', -1),
                    back=ld.get('back_sidedef', -1)
                ))

        if use_hexen_format:
            HEXEN_DEFAULT_FLAGS = 7 | 256 | 512 | 1024
            for t in map_data.things:
                thing = ZThing()
                thing.x = t['x']
                thing.y = t['y']
                thing.type = t['type']
                thing.angle = t.get('angle', 0)
                f = t.get('flags', HEXEN_DEFAULT_FLAGS)
                if f < 256:
                    f = _doom_to_hexen_thing_flags(f)
                thing.flags = f

                thing.tid = t.get('tid', 0)
                thing.height = t.get('height', 0)
                thing.action = t.get('action', 0)
                thing.arg0 = t.get('arg0', 0)
                thing.arg1 = t.get('arg1', 0)
                thing.arg2 = t.get('arg2', 0)
                thing.arg3 = t.get('arg3', 0)
                thing.arg4 = t.get('arg4', 0)
                editor.things.append(thing)
        else:
            for t in map_data.things:
                editor.things.append(Thing(
                    x=t['x'],
                    y=t['y'],
                    angle=t.get('angle', 0),
                    type=t['type'],
                    flags=t.get('flags', 7)
                ))

        # omgifol leaves node-related lumps to an external node builder.
        map_lumps = editor.to_lumps()

        if map_data.behavior:
            from omg.lump import Lump
            map_lumps['BEHAVIOR'] = Lump(map_data.behavior)

        if map_data.scripts:
            from omg.lump import Lump
            scripts_data = map_data.scripts.encode('utf-8') + b'\x00'
            map_lumps['SCRIPTS'] = Lump(scripts_data)

        self.wad.maps[name] = map_lumps


def _doom_to_hexen_thing_flags(doom_flags: int) -> int:
    """Translate a Doom-format thing flag mask to the Hexen layout.

    Bits 0-3 (skills, ambush) are shared. Doom 0x10 means multiplayer-only,
    but in Hexen 0x10 means dormant, so it maps to clearing the single-player
    bit instead. Boom's 0x20/0x40 (not in DM / not in coop) clear the
    corresponding Hexen game-mode bits, and MBF's 0x80 (friendly) becomes
    ZDoom's Hexen-format friendly bit 0x2000.
    """
    flags = (doom_flags & 0x0F) | 256 | 512 | 1024
    if doom_flags & 0x80:
        flags |= 0x2000
    if doom_flags & 0x10:
        flags &= ~256
    if doom_flags & 0x20:
        flags &= ~1024
    if doom_flags & 0x40:
        flags &= ~512
    return flags


def run_zdbsp(wad_path: str | Path, zdbsp_path: str = "zdbsp", timeout: float = 120) -> bool:
    """Run ZDBSP in place to build node-related lumps for a WAD.

    Returns True on success and False if ZDBSP is missing, cannot run, fails
    or times out; failures are reported with ``warnings.warn``. The input WAD
    is only replaced by output that still holds every input map with nodes,
    and ZDBSP writes into a private temporary directory, so no other files are
    touched.
    """
    wad_path = Path(wad_path)
    resolved = shutil.which(zdbsp_path)
    if resolved is None:
        return False
    input_maps = _wad_maps(wad_path) or {}

    try:
        staging = tempfile.TemporaryDirectory(dir=wad_path.parent, prefix=".zdbsp-")
    except OSError as exc:
        warnings.warn(f"Cannot create a ZDBSP staging directory next to {wad_path}: {exc}")
        return False
    with staging as tmpdir:
        tmp_path = Path(tmpdir) / wad_path.name
        try:
            subprocess.run(
                [resolved, "-o", str(tmp_path), str(wad_path)],
                capture_output=True,
                text=True,
                errors="replace",
                check=True,
                timeout=timeout,
            )
        except subprocess.CalledProcessError as exc:
            details = (exc.stderr or exc.stdout or "").strip()
            warnings.warn(f"ZDBSP failed with exit code {exc.returncode} for {wad_path}: {details}")
            return False
        except subprocess.TimeoutExpired:
            warnings.warn(f"ZDBSP timed out after {timeout}s for {wad_path}")
            return False
        except OSError as exc:
            warnings.warn(f"ZDBSP at '{resolved}' cannot run on this platform: {exc}")
            return False
        output_maps = _wad_maps(tmp_path)
        if output_maps is None:
            warnings.warn(f"ZDBSP exited successfully but wrote no valid WAD for {wad_path}; keeping the original")
            return False
        missing = sorted(m for m in input_maps if "NODES" not in output_maps.get(m, ()))
        if missing:
            warnings.warn(f"ZDBSP output for {wad_path} lacks maps or nodes for {', '.join(missing)}; "
                          "keeping the original")
            return False
        try:
            tmp_path.replace(wad_path)
        except OSError as exc:
            warnings.warn(f"Could not replace {wad_path} with the ZDBSP output: {exc}")
            return False
        return True


_BINARY_MAP_LUMPS = frozenset({
    "THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SEGS", "SSECTORS",
    "NODES", "SECTORS", "REJECT", "BLOCKMAP", "BEHAVIOR", "SCRIPTS",
})


def _wad_lump_names(path: Path) -> list[str] | None:
    """Lump names of `path`, or None unless its directory and every lump fit inside the file."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 12 or data[:4] not in (b"PWAD", b"IWAD"):
        return None
    num_lumps, dir_offset = struct.unpack_from("<ii", data, 4)
    if num_lumps <= 0 or dir_offset < 12 or dir_offset + 16 * num_lumps > len(data):
        return None
    names = []
    for i in range(num_lumps):
        offset, size, name = struct.unpack_from("<ii8s", data, dir_offset + 16 * i)
        if size < 0 or offset < 0 or (size and offset + size > len(data)):
            return None
        names.append(name.rstrip(b"\0").decode("ascii", "replace").upper())
    return names


def _wad_maps(path: Path) -> dict[str, set[str]] | None:
    """Binary-format maps in `path` as {marker: lump names}, or None if it is not a valid WAD."""
    names = _wad_lump_names(path)
    if names is None:
        return None
    maps = {}
    for i in range(len(names) - 1):
        if names[i + 1] != "THINGS" or names[i] in _BINARY_MAP_LUMPS:
            continue
        end = i + 1
        while end < len(names) and names[end] in _BINARY_MAP_LUMPS:
            end += 1
        maps[names[i]] = set(names[i + 1:end])
    return maps


class DoomMapData:
    """Intermediate geometry and entity data before WAD compilation."""

    def __init__(self, name: str):
        """Create an empty map data container."""
        self.name = name
        self.vertices: list[dict] = []
        self.linedefs: list[dict] = []
        self.sidedefs: list[dict] = []
        self.sectors: list[dict] = []
        self.things: list[dict] = []
        self.behavior: Optional[bytes] = None
        self.scripts: Optional[str] = None

        self._vertex_index: dict[tuple[int, int], int] = {}

    def add_vertex(self, x: int, y: int) -> int:
        """Add a vertex, reusing an existing one if present."""
        x, y = int(round(x)), int(round(y))
        key = (x, y)

        if key in self._vertex_index:
            return self._vertex_index[key]

        index = len(self.vertices)
        self.vertices.append({'x': x, 'y': y})
        self._vertex_index[key] = index
        return index

    def add_sector(
        self,
        floor_height: int = 0,
        ceiling_height: int = 128,
        floor_texture: str = 'FLOOR4_8',
        ceiling_texture: str = 'CEIL3_5',
        light_level: int = 160,
        special: int = 0,
        tag: int = 0,
        **kwargs
    ) -> int:
        """Add a sector and return its index."""
        index = len(self.sectors)
        sector_data = {
            'floor_height': floor_height,
            'ceiling_height': ceiling_height,
            'floor_texture': floor_texture,
            'ceiling_texture': ceiling_texture,
            'light_level': light_level,
            'special': special,
            'tag': tag
        }
        sector_data.update(kwargs)
        self.sectors.append(sector_data)
        return index

    def add_sidedef(
        self,
        sector: int,
        upper_texture: str = '-',
        middle_texture: str = 'STARTAN2',
        lower_texture: str = '-',
        x_offset: int = 0,
        y_offset: int = 0,
        **kwargs
    ) -> int:
        """Add a sidedef and return its index."""
        index = len(self.sidedefs)
        side_data = {
            'sector': sector,
            'upper_texture': upper_texture,
            'middle_texture': middle_texture,
            'lower_texture': lower_texture,
            'x_offset': x_offset,
            'y_offset': y_offset
        }
        side_data.update(kwargs)
        self.sidedefs.append(side_data)
        return index

    def add_linedef(
        self,
        start_vertex: int,
        end_vertex: int,
        front_sidedef: int,
        back_sidedef: int = -1,
        flags: int = 1,
        special: int = 0,
        tag: int = 0,
        args: Optional[list[int]] = None
    ) -> int:
        """Add a linedef and return its index."""
        index = len(self.linedefs)
        ld = {
            'start_vertex': start_vertex,
            'end_vertex': end_vertex,
            'front_sidedef': front_sidedef,
            'back_sidedef': back_sidedef,
            'flags': flags,
            'special': special,
            'tag': tag
        }
        if args:
            for i, arg in enumerate(args):
                if i < 5:
                    ld[f'arg{i}'] = arg

        self.linedefs.append(ld)
        return index

    def add_thing(
        self,
        x: int,
        y: int,
        thing_type: int,
        angle: int = 0,
        flags: int = 7,
        tid: int = 0,
        **kwargs
    ) -> int:
        """Add a thing and return its index."""
        index = len(self.things)
        thing_data = {
            'x': int(round(x)),
            'y': int(round(y)),
            'type': thing_type,
            'angle': angle,
            'flags': flags,
            'tid': tid
        }

        if 'args' in kwargs:
            args_list = kwargs.pop('args')
            for i, arg in enumerate(args_list):
                if i < 5:
                    kwargs[f'arg{i}'] = arg

        thing_data.update(kwargs)
        self.things.append(thing_data)
        return index
