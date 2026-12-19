"""
Tests for the Doom translator module.
"""

import struct
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from doomgen.doom.wad import DoomMapData
from doomgen.doom.things import ThingType, get_thing_radius, EASY_ENEMIES
from doomgen.doom.tags import TagRegistry


def _wad_bytes(lumps) -> bytes:
    """PWAD bytes for ``[(name, data), ...]``."""
    body, directory, offset = b"", b"", 12
    for name, data in lumps:
        directory += struct.pack("<ii8s", offset, len(data), name.encode())
        body += data
        offset += len(data)
    return b"PWAD" + struct.pack("<ii", len(lumps), offset) + body + directory


def _fake_acc(payload: bytes):
    """subprocess.run stand-in that behaves like ACC: writes bytecode to the last argument.

    Like a real child process, a relative output path is resolved against `cwd`.
    """
    def run(cmd, **kwargs):
        Path(kwargs.get("cwd") or ".", cmd[-1]).write_bytes(payload)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def _runnable_acc() -> str:
    """Return a host-runnable ACC or skip the test."""
    from doomgen.utils.paths import resolve_compiler

    acc = resolve_compiler("acc")
    if acc is None:
        pytest.skip("no runnable acc compiler on this platform")
    try:
        subprocess.run([acc], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pytest.skip("acc binary does not run on this platform")
    return acc


class TestDoomMapData:
    """Tests for DoomMapData class."""

    def test_add_vertex(self):
        """Test adding vertices."""
        map_data = DoomMapData("MAP01")

        idx1 = map_data.add_vertex(100, 200)
        idx2 = map_data.add_vertex(300, 400)

        assert idx1 == 0
        assert idx2 == 1
        assert len(map_data.vertices) == 2

    def test_vertex_deduplication(self):
        """Test that duplicate vertices are reused."""
        map_data = DoomMapData("MAP01")

        idx1 = map_data.add_vertex(100, 200)
        idx2 = map_data.add_vertex(100, 200)  # Same coordinates

        assert idx1 == idx2
        assert len(map_data.vertices) == 1

    def test_add_sector(self):
        """Test adding a sector."""
        map_data = DoomMapData("MAP01")

        idx = map_data.add_sector(
            floor_height=0,
            ceiling_height=128,
            floor_texture='FLOOR4_8',
            light_level=160
        )

        assert idx == 0
        assert len(map_data.sectors) == 1
        assert map_data.sectors[0]['floor_height'] == 0

    def test_add_thing(self):
        """Test adding a thing."""
        map_data = DoomMapData("MAP01")

        idx = map_data.add_thing(
            x=256,
            y=512,
            thing_type=ThingType.PLAYER1_START,
            angle=90
        )

        assert idx == 0
        assert len(map_data.things) == 1
        assert map_data.things[0]['type'] == ThingType.PLAYER1_START



class TestThingType:
    """Tests for ThingType enum."""

    def test_player_starts(self):
        """Test player start thing types."""
        assert ThingType.PLAYER1_START.value == 1
        assert ThingType.PLAYER2_START.value == 2
        assert ThingType.PLAYER3_START.value == 3
        assert ThingType.PLAYER4_START.value == 4

    def test_enemies(self):
        """Test enemy thing types."""
        assert ThingType.ZOMBIEMAN.value == 3004
        assert ThingType.IMP.value == 3001
        assert ThingType.CYBERDEMON.value == 16

    def test_get_thing_radius(self):
        """Test thing radius lookup."""
        assert get_thing_radius(ThingType.PLAYER1_START) == 16
        assert get_thing_radius(ThingType.CYBERDEMON) == 48
        assert get_thing_radius(ThingType.CACODEMON) == 31

    def test_enemy_groups(self):
        """Test enemy groupings."""
        assert ThingType.IMP in EASY_ENEMIES
        assert ThingType.ZOMBIEMAN in EASY_ENEMIES


class TestTagRegistry:
    """Tests for TagRegistry class."""

    def test_allocate(self):
        """Test tag allocation."""
        registry = TagRegistry()

        tag1 = registry.allocate()
        tag2 = registry.allocate()

        assert tag1 == 1
        assert tag2 == 2

    def test_allocate_named(self):
        """Test named tag allocation."""
        registry = TagRegistry()

        tag = registry.allocate(name="door1")

        assert tag == 1
        assert registry.get("door1") == 1

    def test_reserve(self):
        """Test tag reservation."""
        registry = TagRegistry()

        registry.reserve(10, name="special")

        assert registry.is_used(10)
        assert registry.get("special") == 10

    def test_reserve_conflict(self):
        """Test that reserving used tag raises error."""
        registry = TagRegistry()

        registry.allocate()  # Uses tag 1

        with pytest.raises(ValueError):
            registry.reserve(1)

    def test_get_or_allocate(self):
        """Test get or allocate."""
        registry = TagRegistry()

        tag1 = registry.get_or_allocate("door")
        tag2 = registry.get_or_allocate("door")  # Same name

        assert tag1 == tag2

    def test_reset(self):
        """Test registry reset."""
        registry = TagRegistry()

        registry.allocate()
        registry.allocate()
        registry.reset()

        tag = registry.allocate()
        assert tag == 1


class TestACSCompilation:
    """Tests for ACS compilation with bundled compiler."""

    def test_acs_compile_with_bundled_compiler(self, tmp_path):
        """Test that ACS compilation uses bundled compiler by default."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType
        from unittest.mock import patch

        builder = ACSBuilder()
        builder.add_script(
            ScriptType.OPEN,
            'Print(s:"Hello World");'
        )

        with patch('doomgen.logic.acs_builder.resolve_compiler', return_value="/bundled/acc"), \
             patch('doomgen.logic.acs_builder.validate_executable', return_value=True), \
             patch('doomgen.logic.acs_builder.subprocess.run', side_effect=_fake_acc(b"fresh")) as mock_run:
            output_file = tmp_path / "script.o"
            result = builder.compile(output_path=str(output_file), acc_path=None)

            call_args = mock_run.call_args[0][0]
            assert call_args[0].endswith("acc")
            assert result == b"fresh"
            assert output_file.read_bytes() == b"fresh"

    def test_acs_compile_missing_executable(self, tmp_path):
        """Test that FileNotFoundError is raised when ACC compiler is missing."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType

        builder = ACSBuilder()
        builder.add_script(
            ScriptType.OPEN,
            'Print(s:"Hello World");'
        )

        # Try to compile with a nonexistent path
        with pytest.raises(FileNotFoundError):
            builder.compile(
                output_path=str(tmp_path / "output.o"),
                acc_path="/nonexistent/path/to/acc"
            )

    def test_acs_compile_respects_explicit_path(self, tmp_path):
        """Test that explicit acc_path parameter is respected."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType
        from unittest.mock import patch

        builder = ACSBuilder()
        builder.add_script(
            ScriptType.OPEN,
            'Print(s:"Hello World");'
        )

        custom_path = "/custom/path/to/acc"

        with patch('doomgen.logic.acs_builder.subprocess.run', side_effect=_fake_acc(b"bytes")) as mock_run, \
             patch('doomgen.logic.acs_builder.validate_executable') as mock_validate:
            mock_validate.return_value = True  # Pretend the custom path exists

            builder.compile(output_path=str(tmp_path / "script.o"), acc_path=custom_path)

            # Verify the custom path was used
            call_args = mock_run.call_args[0][0]
            assert call_args[0] == str(Path(custom_path).resolve())

    def test_acs_compile_never_returns_stale_output(self, tmp_path, monkeypatch):
        """A pre-existing (relative) output file is overwritten with fresh bytecode."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType
        from unittest.mock import patch

        monkeypatch.chdir(tmp_path)
        Path("out.o").write_bytes(b"old")
        builder = ACSBuilder()
        builder.add_script(ScriptType.OPEN, "Delay(1);")
        with patch('doomgen.logic.acs_builder.subprocess.run', side_effect=_fake_acc(b"new")), \
             patch('doomgen.logic.acs_builder.validate_executable', return_value=True):
            assert builder.compile(output_path="out.o", acc_path="/x/acc") == b"new"
        assert Path("out.o").read_bytes() == b"new"

    def test_acs_compile_raises_when_no_output(self, tmp_path):
        """A compiler that exits 0 without writing bytecode is an error, not a silent None."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType
        from unittest.mock import patch, MagicMock

        stale = tmp_path / "out.o"
        stale.write_bytes(b"old")
        builder = ACSBuilder()
        builder.add_script(ScriptType.OPEN, "Delay(1);")
        with patch('doomgen.logic.acs_builder.subprocess.run', return_value=MagicMock(returncode=0)), \
             patch('doomgen.logic.acs_builder.validate_executable', return_value=True):
            with pytest.raises(RuntimeError, match="did not produce bytecode"):
                builder.compile(output_path=stale, acc_path="/x/acc")
        assert stale.read_bytes() == b"old"

    def test_acs_compile_without_runnable_acc_raises(self):
        """No silent fallback to a bundled binary that cannot run on this host."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType
        from unittest.mock import patch

        builder = ACSBuilder()
        builder.add_script(ScriptType.OPEN, "Delay(1);")
        with patch('doomgen.logic.acs_builder.resolve_compiler', return_value=None):
            with pytest.raises(FileNotFoundError, match="No ACC compiler"):
                builder.compile()


class TestACSHelpers:
    """The generated helper scripts use every argument they advertise."""

    def test_door_logic_uses_open_and_close_time(self):
        from doomgen.logic.acs_builder import ACSBuilder

        code = ACSBuilder()
        code.define_door_logic(tag=7, open_time=10, close_time=99, speed=32)
        src = code.to_code()
        assert "Delay(10);\n    Door_Open(7, 32);\n    TagWait(7);\n    Delay(99);\n    Door_Close(7, 32);" in src

    def test_teleport_logic_binds_source_lines(self):
        from doomgen.logic.acs_builder import ACSBuilder

        code = ACSBuilder()
        code.define_teleport_logic(source_tag=5, dest_tag=42)
        src = code.to_code()
        assert "OPEN" in src and "ENTER" not in src
        assert "SetLineSpecial(5, 70, 42, 0, 0);" in src

    def test_spawn_enemies_requires_class_name(self):
        from doomgen.logic.acs_builder import ACSBuilder

        code = ACSBuilder()
        with pytest.raises(ValueError, match="class name"):
            code.define_spawn_enemies(3001, spawn_tag=10)
        code.define_spawn_enemies("DoomImp", spawn_tag=10, count=2)
        assert 'SpawnSpot("DoomImp", 10);' in code.to_code()

    def test_helpers_compile_with_real_acc(self):
        from doomgen.logic.acs_builder import ACSBuilder

        acc = _runnable_acc()
        code = ACSBuilder().add_include("zcommon.acs")
        code.define_door_logic(tag=7)
        code.define_teleport_logic(source_tag=5, dest_tag=42)
        code.define_spawn_enemies("DoomImp", spawn_tag=10)
        assert code.compile(acc_path=acc)[:3] == b"ACS"


class TestProceduralMapBuilderZDBSP:
    """Tests for ZDBSP integration in ProceduralMapBuilder.build()."""

    def test_build_uses_bundled_zdbsp(self, tmp_path):
        """Test that build() uses bundled ZDBSP by default."""
        from doomgen.builder import ProceduralMapBuilder
        from unittest.mock import patch

        # Create a minimal procedural map
        builder = ProceduralMapBuilder(
            bounds=(-512, -512, 512, 512),
            seed=42
        )
        builder.add_area("room1", (-256, -256, 256, 256))

        output_wad = tmp_path / "test.wad"

        with patch('doomgen.builder.run_zdbsp') as mock_zdbsp, \
             patch('doomgen.builder.resolve_compiler', return_value="/bundled/zdbsp"), \
             patch('doomgen.builder.validate_executable', return_value=True):
            mock_zdbsp.return_value = True

            builder.build(str(output_wad))

            # Verify run_zdbsp was called
            assert mock_zdbsp.called
            # The zdbsp_path argument should contain "zdbsp"
            call_kwargs = mock_zdbsp.call_args[1]
            assert "zdbsp" in call_kwargs["zdbsp_path"]

    def test_build_warns_when_zdbsp_missing(self, tmp_path, capsys):
        """Test that build() issues a warning when ZDBSP is not found."""
        from doomgen.builder import ProceduralMapBuilder
        from unittest.mock import patch

        builder = ProceduralMapBuilder(
            bounds=(-512, -512, 512, 512),
            seed=42
        )
        builder.add_area("room1", (-256, -256, 256, 256))

        output_wad = tmp_path / "test.wad"

        # Mock validate_executable to return False (tool not found)
        with patch('doomgen.builder.resolve_compiler', return_value="/missing/zdbsp"), \
             patch('doomgen.builder.validate_executable') as mock_validate:
            mock_validate.return_value = False

            # Build should not raise an error
            builder.build(str(output_wad))

            # Check that a warning was printed
            captured = capsys.readouterr()
            assert "ZDBSP not found" in captured.out

    def test_build_reports_zdbsp_failure_as_failure(self, tmp_path, capsys):
        """A ZDBSP that runs but fails is not reported as 'not found'."""
        from doomgen.builder import ProceduralMapBuilder
        from unittest.mock import patch

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        with patch('doomgen.builder.run_zdbsp', return_value=False), \
             patch('doomgen.builder.validate_executable', return_value=True):
            builder.build(str(tmp_path / "t.wad"), zdbsp_path="/x/zdbsp")
        out = capsys.readouterr().out
        assert "failed" in out and "not found" not in out

    def test_build_respects_explicit_zdbsp_path(self, tmp_path):
        """Test that explicit zdbsp_path parameter is respected."""
        from doomgen.builder import ProceduralMapBuilder
        from unittest.mock import patch

        builder = ProceduralMapBuilder(
            bounds=(-512, -512, 512, 512),
            seed=42
        )
        builder.add_area("room1", (-256, -256, 256, 256))

        output_wad = tmp_path / "test.wad"
        custom_zdbsp_path = "/custom/path/to/zdbsp"

        with patch('doomgen.builder.run_zdbsp') as mock_zdbsp, \
             patch('doomgen.builder.validate_executable') as mock_validate:
            mock_zdbsp.return_value = True
            mock_validate.return_value = True  # Pretend the custom path exists

            builder.build(str(output_wad), zdbsp_path=custom_zdbsp_path)

            # Verify the custom path was used
            call_kwargs = mock_zdbsp.call_args[1]
            assert call_kwargs["zdbsp_path"] == custom_zdbsp_path

    def test_build_rejects_unknown_thing_type(self, tmp_path):
        """Unknown string thing names raise ValueError instead of silently spawning another thing."""
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.add_thing("NOT_A_REAL_THING", 0, 0)

        with pytest.raises(ValueError, match="Unknown thing type"):
            builder.build(str(tmp_path / "bad.wad"), zdbsp_path=None)

    def test_run_zdbsp_returns_false_on_exec_format_error(self, tmp_path):
        """A foreign-platform zdbsp binary degrades cleanly instead of crashing the build."""
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD")
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=OSError(8, "Exec format error")):
            assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is False

    def test_acs_compile_surfaces_compiler_error(self):
        """A syntax error in ACS raises RuntimeError containing ACC's error text."""
        from doomgen.logic.acs_builder import ACSBuilder, ScriptType

        _runnable_acc()
        builder = ACSBuilder()
        builder.add_script(ScriptType.OPEN, "undeclared_ident syntax;")
        with pytest.raises(RuntimeError, match="undeclared_ident"):
            builder.compile()

    def test_run_zdbsp_nonzero_exit_returns_false_and_keeps_files(self, tmp_path):
        """A failing ZDBSP returns False, keeps the input WAD and never deletes unrelated files."""
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD-original")
        sibling = wad.with_suffix(".zdbsp_tmp.wad")  # the old predictable temp name
        sibling.write_bytes(b"user data")
        err = subprocess.CalledProcessError(1, ["zdbsp"], output="", stderr="bad map")
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=err):
            with pytest.warns(UserWarning, match="bad map"):
                assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is False
        assert wad.read_bytes() == b"PWAD-original"
        assert sibling.read_bytes() == b"user data"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["map.wad", "map.zdbsp_tmp.wad"]

    def test_run_zdbsp_timeout_returns_false(self, tmp_path):
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD")
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=subprocess.TimeoutExpired("zdbsp", 1)):
            with pytest.warns(UserWarning, match="timed out"):
                assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp", timeout=1) is False
        assert wad.read_bytes() == b"PWAD"

    @staticmethod
    def _fake_zdbsp(payload: bytes):
        def run(cmd, **kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(payload)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return run

    def test_run_zdbsp_success_replaces_wad(self, tmp_path):
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD-old")
        nodes = _minimal_wad()
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=self._fake_zdbsp(nodes)):
            assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is True
        assert wad.read_bytes() == nodes
        assert [p.name for p in tmp_path.iterdir()] == ["map.wad"]

    @pytest.mark.parametrize("payload", [
        b"",
        b"garbage",
        b"PWAD" + b"\x05\x00\x00\x00\x00\x10\x00\x00",  # directory past EOF
        b"PWAD" + b"\x01\x00\x00\x00\x0c\x00\x00\x00"
        + b"\x0f\x27\x00\x00\x04\x00\x00\x00LUMP\x00\x00\x00\x00",  # lump at offset 9999
    ])
    def test_run_zdbsp_invalid_output_keeps_original(self, tmp_path, payload):
        """Empty, non-WAD or truncated output never replaces a good map."""
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        original = _minimal_wad()
        wad.write_bytes(original)
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=self._fake_zdbsp(payload)):
            with pytest.warns(UserWarning, match="no valid WAD"):
                assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is False
        assert wad.read_bytes() == original

    @pytest.mark.parametrize("payload, accepted", [
        (_wad_bytes([("LUMP", b"x")]), False),
        (_wad_bytes([("MAP01", b""), ("THINGS", b""), ("LINEDEFS", b"")]), False),
        (_wad_bytes([("MAP01", b""), ("THINGS", b""), ("LINEDEFS", b""), ("NODES", b"n")]), True),
    ], ids=["map_dropped", "no_nodes", "map_with_nodes"])
    def test_run_zdbsp_output_must_keep_every_map_with_nodes(self, tmp_path, payload, accepted):
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        original = _wad_bytes([("MAP01", b""), ("THINGS", b""), ("LINEDEFS", b"")])
        wad.write_bytes(original)
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=self._fake_zdbsp(payload)), \
             warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is accepted
        assert wad.read_bytes() == (payload if accepted else original)
        assert accepted or "lacks maps or nodes for MAP01" in str(caught[0].message)

    @pytest.mark.skipif(sys.platform == "win32", reason="needs a shebang executable")
    def test_run_zdbsp_non_utf8_error_output_is_reported(self, tmp_path):
        from doomgen.doom.wad import run_zdbsp

        fake = tmp_path / "zdbsp"
        fake.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.buffer.write(b'bad \\xff map')\nsys.exit(1)\n")
        fake.chmod(0o755)
        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD-old")
        with pytest.warns(UserWarning, match="exit code 1 .*bad \ufffd map"):
            assert run_zdbsp(wad, zdbsp_path=str(fake)) is False
        assert wad.read_bytes() == b"PWAD-old"

    def test_run_zdbsp_staging_error_returns_false(self, tmp_path):
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD-old")
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.tempfile.TemporaryDirectory", side_effect=PermissionError("ro")):
            with pytest.warns(UserWarning, match="staging directory"):
                assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is False
        assert wad.read_bytes() == b"PWAD-old"

    def test_run_zdbsp_replace_error_returns_false(self, tmp_path):
        from unittest.mock import patch
        from doomgen.doom.wad import run_zdbsp

        wad = tmp_path / "map.wad"
        wad.write_bytes(b"PWAD-old")
        with patch("doomgen.doom.wad.shutil.which", return_value="/fake/zdbsp"), \
             patch("doomgen.doom.wad.subprocess.run", side_effect=self._fake_zdbsp(_minimal_wad())), \
             patch.object(Path, "replace", side_effect=PermissionError("denied")):
            with pytest.warns(UserWarning, match="Could not replace"):
                assert run_zdbsp(wad, zdbsp_path="/fake/zdbsp") is False
        assert wad.read_bytes() == b"PWAD-old"

    def test_wad_writer_rejects_scripts_without_behavior(self, tmp_path):
        """Setting map_data.scripts without compiled behavior raises ValueError."""
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.map_data.scripts = 'script 1 OPEN { }'

        with pytest.raises(ValueError, match="map_data.behavior"):
            builder.build(str(tmp_path / "uncompiled.wad"), zdbsp_path="")

    def test_wad_writer_rejects_empty_behavior(self, tmp_path):
        """Empty bytecode would switch to Hexen records without a BEHAVIOR lump."""
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.map_data.behavior = b""
        with pytest.raises(ValueError, match="behavior is empty"):
            builder.build(str(tmp_path / "empty.wad"), zdbsp_path="")


def _minimal_wad() -> bytes:
    """A valid one-lump PWAD."""
    return _wad_bytes([("LUMP", b"x" * 4)])


def _read_map(path):
    from omg import WAD, MapEditor

    return MapEditor(WAD(str(path)).maps["MAP01"])


class TestBuildAndFormat:
    """Rebuilding, Hexen linedef ids and Doom-to-Hexen thing flags."""

    def test_build_twice_does_not_duplicate(self, tmp_path):
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.add_thing("PLAYER1_START", 0, 0)
        first, second = tmp_path / "a.wad", tmp_path / "b.wad"
        built_a = builder.build(str(first), zdbsp_path="")
        built_b = builder.build(str(second), zdbsp_path="")
        assert (len(built_a.sectors), len(built_a.linedefs), len(built_a.things)) == (1, 4, 1)
        assert (len(built_b.sectors), len(built_b.linedefs), len(built_b.things)) == (1, 4, 1)
        assert first.read_bytes() == second.read_bytes()
        assert not builder.map_data.sectors and not builder.map_data.things

    def test_failed_build_can_be_fixed_and_retried(self, tmp_path):
        """A rejected build leaves the caller's map_data untouched, so fixing it and retrying works."""
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.map_data.behavior = b"ACS\x00" + b"\x00" * 12
        a, b = builder.map_data.add_vertex(-400, -400), builder.map_data.add_vertex(-400, -300)
        line = builder.map_data.add_linedef(a, b, -1, special=80, tag=5)
        with pytest.raises(ValueError, match="no linedef tag field"):
            builder.build(str(tmp_path / "bad.wad"), zdbsp_path="")
        builder.map_data.linedefs[line]["tag"] = 0
        builder.build(str(tmp_path / "good.wad"), zdbsp_path="")
        assert (tmp_path / "good.wad").is_file()

    def test_build_twice_keeps_prebuild_map_data(self, tmp_path):
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-512, -512, 512, 512), seed=42)
        builder.add_area("room1", (0, 0, 256, 256))
        builder.map_data.add_thing(x=10, y=10, thing_type=1)
        builder.build(str(tmp_path / "a.wad"), zdbsp_path="")
        builder.build(str(tmp_path / "b.wad"), zdbsp_path="")
        assert len(_read_map(tmp_path / "b.wad").things) == 1

    def test_save_writes_exactly_the_given_maps(self, tmp_path):
        from omg import WAD
        from doomgen.doom.wad import WADWriter

        writer = WADWriter()
        for name in ("MAP01", "MAP02"):
            md = writer.create_map(name)
            md.add_thing(x=0, y=0, thing_type=1)
        writer.add_lump("DECORATE", b"actor Foo {}")
        writer.save(tmp_path / "both.wad")
        writer.save(tmp_path / "one.wad", maps={"MAP02": writer.get_map("MAP02")})
        assert sorted(WAD(str(tmp_path / "both.wad")).maps.keys()) == ["MAP01", "MAP02"]
        one = WAD(str(tmp_path / "one.wad"))
        assert list(one.maps.keys()) == ["MAP02"]
        assert "DECORATE" in one.data

    def test_hexen_linedef_tag_becomes_line_id(self, tmp_path):
        from doomgen.doom.wad import WADWriter

        writer = WADWriter()
        md = writer.create_map("MAP01")
        s = md.add_sector()
        verts = [md.add_vertex(x, y) for x, y in [(0, 0), (0, 64), (64, 64), (64, 0)]]
        for i in range(4):
            side = md.add_sidedef(sector=s)
            md.add_linedef(verts[i], verts[(i + 1) % 4], side, tag=300 if i == 0 else 0)
        md.behavior = b"ACS\x00" + b"\x00" * 12
        writer.save(tmp_path / "t.wad")
        line = _read_map(tmp_path / "t.wad").linedefs[0]
        assert (line.action, line.arg0, line.arg4) == (121, 300 & 0xFF, 300 >> 8)

    def test_hexen_linedef_tag_with_special_is_rejected(self, tmp_path):
        from doomgen.doom.wad import WADWriter

        writer = WADWriter()
        md = writer.create_map("MAP01")
        s = md.add_sector()
        a, b = md.add_vertex(0, 0), md.add_vertex(0, 64)
        md.add_linedef(a, b, md.add_sidedef(sector=s), special=80, tag=5)
        md.behavior = b"ACS\x00" + b"\x00" * 12
        with pytest.raises(ValueError, match="no linedef tag field"):
            writer.save(tmp_path / "t.wad")

    @pytest.mark.parametrize("hexen", [False, True])
    def test_linedef_tags_must_fit_16_bits(self, tmp_path, hexen):
        from doomgen.doom.wad import WADWriter

        for tag in (0xFFFF, 0x10000, -1):
            writer = WADWriter()
            md = writer.create_map("MAP01")
            a, b = md.add_vertex(0, 0), md.add_vertex(0, 64)
            md.add_linedef(a, b, md.add_sidedef(sector=md.add_sector()), tag=tag)
            md.behavior = b"ACS\x00" + b"\x00" * 12 if hexen else None
            if tag != 0xFFFF:
                with pytest.raises(ValueError, match="16-bit range"):
                    writer.save(tmp_path / "t.wad")
                continue
            writer.save(tmp_path / "t.wad")
            line = _read_map(tmp_path / "t.wad").linedefs[0]
            assert (line.arg0 | line.arg4 << 8 if hexen else line.tag) == 0xFFFF

    @pytest.mark.parametrize("doom, hexen", [
        (7, 7 | 256 | 512 | 1024),            # all skills, every mode
        (7 | 8, 7 | 8 | 256 | 512 | 1024),    # ambush is shared
        (7 | 16, 7 | 512 | 1024),             # multiplayer-only -> not single player, NOT dormant
        (7 | 32, 7 | 256 | 512),              # Boom: not in deathmatch
        (7 | 64, 7 | 256 | 1024),             # Boom: not in coop
        (7 | 128, 7 | 256 | 512 | 1024 | 0x2000),  # MBF friendly
    ])
    def test_doom_thing_flags_translate_to_hexen(self, doom, hexen):
        from doomgen.doom.wad import _doom_to_hexen_thing_flags

        assert _doom_to_hexen_thing_flags(doom) == hexen


class TestNavigationWalls:
    """Navigation over several areas respects the walls the WAD will contain."""

    def _two_rooms(self, connect):
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-1024, -1024, 1024, 1024), seed=42)
        a = builder.add_area("A", (0, 0, 256, 256))
        b = builder.add_area("B", (256, 0, 256, 256))
        if connect is not None:
            builder.graph.connect(a, b, connect)
        return builder

    def test_unconnected_rooms_are_not_navigable_across_the_wall(self):
        from doomgen.placement.nav_graph import is_navigable

        builder = self._two_rooms(None)
        assert not is_navigable(builder.nav_graph(["A", "B"]))
        for start, goal, _ in builder.pick_spawn_pairs(["A", "B"], 4, min_path_distance=1):
            assert (start[0] < 128) == (goal[0] < 128), (start, goal)

    def test_required_points_do_not_snap_across_a_wall(self):
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.placement.nav_graph import is_navigable

        required = [(127, 0), (129, 0)]
        nav = self._two_rooms(None).nav_graph(["A", "B"], clearance=0)
        assert nav.nearest_node(*required[0]) != nav.nearest_node(*required[1])
        assert not is_navigable(nav, required=required)
        connected = self._two_rooms(ConnectionType.OPEN).nav_graph(["A", "B"], clearance=0)
        assert is_navigable(connected, required=required)

    @pytest.mark.parametrize("clearance", [0, 16])
    def test_walls_block_for_iterables_and_any_clearance(self, clearance):
        builder = self._two_rooms(None)
        pairs = builder.pick_spawn_pairs(iter(["A", "B"]), 30, min_path_distance=1, clearance=clearance)
        assert pairs
        for start, goal, _ in pairs:
            assert (start[0] < 128) == (goal[0] < 128), (start, goal)

    def test_open_connection_with_blocking_flag_is_not_navigable(self):
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.placement.nav_graph import is_navigable

        builder = self._two_rooms(None)
        builder.graph.connect(builder.name_to_id["A"], builder.name_to_id["B"], ConnectionType.OPEN, flags=1)
        assert not is_navigable(builder.nav_graph(["A", "B"]))

    @staticmethod
    def _door_crossings(**door_kwargs) -> int:
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-1024, -1024, 1024, 1024), seed=42)
        builder.add_area("A", (-256, 0, 512, 512))
        builder.add_area("B", (256, 0, 512, 512))
        door = builder.add_boundary("A", "B", connection_type=ConnectionType.DOOR,
                                    door_width=128, door_depth=16, **door_kwargs)
        pairs = builder.pick_spawn_pairs(["A", "B", door], 30, min_path_distance=1, clearance=0)
        return sum((s[0] < 0) != (g[0] < 0) for s, g, _ in pairs)

    def test_door_with_blocking_linedef_flags_blocks_routing(self):
        assert self._door_crossings() > 0  # control: a plain door is passable
        assert self._door_crossings(floor_height=0, ceiling_height=0,
                                    linedef_special=1, linedef_flags=1) == 0

    def test_open_door_sector_flags_are_not_emitted_so_routing_passes(self):
        """The translator only applies a *closed* door sector's flags; routing must agree."""
        assert self._door_crossings(floor_height=0, ceiling_height=128,
                                    linedef_special=1, linedef_flags=1) > 0

    def test_door_between_two_closed_sectors_blocks_when_flagged(self):
        """The translator emits the BLOCKING flag here, so the boundary is a wall for routing."""
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.builder import ProceduralMapBuilder

        def inner_walls(**flags):
            builder = ProceduralMapBuilder(bounds=(-1024, -1024, 1024, 1024), seed=42)
            closed = dict(floor_height=0, ceiling_height=0, **flags)
            a = builder.add_area("D1", (0, 0, 64, 128), **closed)
            b = builder.add_area("D2", (64, 0, 64, 128), **closed)
            builder.graph.connect(a, b, ConnectionType.DOOR)
            return builder._blocking_walls(["D1", "D2"])[0]

        assert inner_walls(linedef_special=1, linedef_flags=1) is not None
        assert inner_walls(linedef_special=1) is None  # control: no BLOCKING flag

    def test_graph_edges_never_cross_walls_written_to_the_wad(self, tmp_path):
        """Routing walls use the WAD's rounded vertices, not the unrounded layout geometry."""
        from shapely.geometry import LineString, Polygon
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.builder import ProceduralMapBuilder

        builder = ProceduralMapBuilder(bounds=(-1024, -1024, 1024, 1024), seed=25)
        a = builder.add_area("A", (-64, 0, 128, 256))
        b = builder.add_area("B", (64, 0, 128, 256))
        c = builder.add_area("C", Polygon([(-80, 0), (50, 1), (50, 120), (-80, 120)]), mode="overwrite")
        builder.graph.connect(c, a, ConnectionType.OPEN)
        builder.graph.connect(c, b, ConnectionType.OPEN)
        nav = builder.nav_graph(["A", "B", "C"], clearance=0, spacing=40)
        builder.build(str(tmp_path / "t.wad"), zdbsp_path="")

        m = _read_map(tmp_path / "t.wad")
        walls = []
        for line in m.linedefs:
            va, vb = m.vertexes[line.vx_a], m.vertexes[line.vx_b]
            impassable = line.back in (-1, 0xFFFF) or line.flags & 1
            if impassable and va.x == vb.x == 0:
                walls.append(LineString([(va.x, va.y), (vb.x, vb.y)]))
        assert walls
        for u, v in nav.graph.edges:
            edge = LineString([nav.points[u], nav.points[v]])
            assert not any(edge.intersects(w) for w in walls), (nav.points[u], nav.points[v])

    @pytest.mark.parametrize("seed", range(4))
    def test_graph_edges_never_cross_outer_walls_of_a_concave_room(self, tmp_path, seed):
        from shapely.geometry import LineString, Polygon
        from doomgen.builder import ProceduralMapBuilder

        corner = [(-128, -128), (128, -128), (128, 0.49), (0.49, 0.49), (0.49, 128), (-128, 128)]
        builder = ProceduralMapBuilder(bounds=(-1024, -1024, 1024, 1024), seed=seed)
        builder.add_area("L", Polygon(corner))
        nav = builder.nav_graph(["L"], clearance=0, spacing=40)
        builder.build(str(tmp_path / "t.wad"), zdbsp_path="")

        m = _read_map(tmp_path / "t.wad")
        walls = [LineString([(m.vertexes[ln.vx_a].x, m.vertexes[ln.vx_a].y),
                             (m.vertexes[ln.vx_b].x, m.vertexes[ln.vx_b].y)]) for ln in m.linedefs]
        assert nav.graph.number_of_edges() > 0
        for u, v in nav.graph.edges:
            edge = LineString([nav.points[u], nav.points[v]])
            assert not any(edge.crosses(w) for w in walls), (nav.points[u], nav.points[v])

    def test_open_connection_is_navigable(self):
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.placement.nav_graph import is_navigable

        builder = self._two_rooms(ConnectionType.OPEN)
        assert is_navigable(builder.nav_graph(["A", "B"]))

    def test_blocking_window_is_not_navigable(self):
        from doomgen.abstraction.layout import ConnectionType
        from doomgen.placement.nav_graph import is_navigable

        builder = self._two_rooms(ConnectionType.WINDOW)
        assert not is_navigable(builder.nav_graph(["A", "B"]))
