# Tests for the vizdoom-scenario-design skill: vendored DoomGen2, condensed
# examples, deterministic static checks, native netgame validation, snapshot
# capture, playtest launcher, reference-pack freshness and doc path integrity.

import functools
import hashlib
import importlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL = REPO_ROOT / "skills" / "vizdoom-scenario-design"
DOOMGEN = SKILL / "DoomGen2"


def _resolve_acc() -> str | None:
    if str(DOOMGEN / "src") not in sys.path:
        sys.path.insert(0, str(DOOMGEN / "src"))
    from doomgen.utils.paths import resolve_compiler

    return resolve_compiler("acc")


def _has_doomgen_deps() -> bool:
    for mod in ("omg", "shapely", "scipy", "networkx"):
        if importlib.util.find_spec(mod) is None:
            return False
    return True


@functools.cache
def _acc_runs() -> bool:
    if not _has_doomgen_deps():
        return False
    try:
        acc = _resolve_acc()
    except ImportError:
        return False
    if acc is None:
        return False
    try:
        subprocess.run([acc], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return True


requires_doomgen = pytest.mark.skipif(
    not _has_doomgen_deps(),
    reason="DoomGen2 dependencies (omgifol, shapely, scipy, networkx) not installed",
)
requires_acc = pytest.mark.skipif(
    not _acc_runs(), reason="no runnable acc compiler found on this platform"
)


def _worker_port(offset: int) -> int:
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    worker_id = (
        int(worker[2:]) if worker.startswith("gw") and worker[2:].isdigit() else 0
    )
    return 47800 + 40 * worker_id + offset


@pytest.fixture(scope="module")
def skill_modules():
    paths = [str(SKILL / "scripts"), str(DOOMGEN / "src")]
    for path in paths:
        sys.path.insert(0, path)
    try:
        yield (
            importlib.import_module("validate_scenario"),
            importlib.import_module("build_probe_wads"),
        )
    finally:
        for path in paths:
            if path in sys.path:
                sys.path.remove(path)


@pytest.fixture(scope="module")
def probes(skill_modules, tmp_path_factory):
    if not _has_doomgen_deps() or not _acc_runs():
        pytest.skip("DoomGen2 deps and runnable acc are required for probe WADs")
    _, probe = skill_modules
    out = tmp_path_factory.mktemp("probes")
    probe.build_all(out, _resolve_acc())
    return out


@requires_doomgen
def test_doomgen2_suite():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
            "tests",
        ],
        cwd=DOOMGEN,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@requires_doomgen
@requires_acc
@pytest.mark.parametrize(
    "probe, needle",
    [
        ("bad_parent", "PowerupNone"),
        ("unsupported", "IsNetworkGame"),
        ("nodm", "deathmatch starts"),
        ("int_reward", "integer literals"),
        ("zscript", "ZSCRIPT"),
        ("bad_playsound", "PlaySound"),
        ("dynamic_spawn", "non-literal class name"),
        ("uncompiled_scripts", "BEHAVIOR"),
        ("missing_wad", "WAD not found"),
    ],
)
def test_static_checks_name_the_cause(skill_modules, probes, probe, needle):
    vs, _ = skill_modules
    report = vs.Report(probe)
    vs.static_checks(probes / f"{probe}.cfg", report, None, 2)
    assert needle in " ".join(report.failures), report.render()


@requires_doomgen
@requires_acc
def test_ok_probe_passes_static_and_engine_load(skill_modules, probes):
    vs, _ = skill_modules
    report = vs.Report("ok")
    assert vs.static_checks(probes / "ok.cfg", report, None, 2) is not None
    vs.engine_load(probes / "ok.cfg", report, tics=35)
    assert report.ok, report.render()


@requires_doomgen
@requires_acc
def test_validate_scenario_netgame_native(skill_modules, probes):
    """Native netgame probe passes on ok.cfg and catches global persistence on noreset.cfg."""
    vs, _ = skill_modules
    ok_report = vs.validate(
        probes / "ok.cfg",
        players=2,
        episodes=2,
        expect=["USER10=0"],
        idle_steps=8,
        port=_worker_port(0),
    )
    assert ok_report.ok, ok_report.render()

    leak_report = vs.validate(
        probes / "noreset.cfg",
        players=2,
        episodes=2,
        expect=["USER10=0"],
        idle_steps=40,
        port=_worker_port(4),
    )
    assert not leak_report.ok, leak_report.render()
    assert "USER10=1, expected 0" in " ".join(
        leak_report.failures
    ), leak_report.render()


@requires_doomgen
@requires_acc
def test_netgame_env_forwards_each_players_actions(skill_modules, probes):
    """Each peer runs its own button vector, and close() ends the worker process."""
    vs, _ = skill_modules
    tracked = ["POSITION_X", "POSITION_Y", "ANGLE"]
    env = vs.NetgameEnv(probes / "ok.cfg", 2, 1, _worker_port(8), 0, tracked)
    proc = env.proc
    try:
        _, start = env.reset()
        end = start
        for _ in range(10):
            _, _, _, _, end = env.step({"agent_0": [1, 0], "agent_1": [0, 1]})
    finally:
        env.close()

    def moved(agent):
        dx = end[agent]["POSITION_X"] - start[agent]["POSITION_X"]
        dy = end[agent]["POSITION_Y"] - start[agent]["POSITION_Y"]
        return (dx * dx + dy * dy) ** 0.5

    def turned(agent):
        return (end[agent]["ANGLE"] - start[agent]["ANGLE"]) % 360

    assert moved("agent_0") > 1 and turned("agent_0") == 0, (start, end)
    assert moved("agent_1") < 1 and turned("agent_1") > 1, (start, end)
    assert env.proc is None and proc.poll() is not None


@requires_doomgen
@requires_acc
@pytest.mark.parametrize(
    "script, extra_args, game_args, players",
    [
        ("geometry_and_placement.py", [], "", 1),
        ("key_maze.py", [], "", 1),
        ("coop_relay.py", [], "", 2),
        ("simple_tag.py", [], "-deathmatch +sv_norespawn 1", 4),
        ("simple_tag.py", ["--audio"], "-deathmatch +sv_norespawn 1", 4),
        ("deathmatch_arena.py", [], "-deathmatch +sv_norespawn 1", 2),
    ],
    ids=[
        "geometry_and_placement",
        "key_maze",
        "coop_relay",
        "simple_tag",
        "simple_tag_audio",
        "deathmatch_arena",
    ],
)
def test_all_examples_pass_validator(
    skill_modules, tmp_path, script, extra_args, game_args, players
):
    vs, _ = skill_modules
    wad = tmp_path / "example.wad"
    env = dict(os.environ, PYTHONPATH=str(DOOMGEN / "src"))
    subprocess.run(
        [
            sys.executable,
            str(DOOMGEN / "examples" / script),
            *extra_args,
            "--output",
            str(wad),
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    cfg = tmp_path / "example.cfg"
    cfg.write_text(
        "doom_scenario_path = example.wad\n"
        "screen_resolution = RES_160X120\n"
        "episode_timeout = 350\n"
        "available_buttons = { MOVE_FORWARD TURN_LEFT }\n"
        "mode = PLAYER\n" + (f"game_args = {game_args}\n" if game_args else "")
    )
    report = vs.Report(script)
    assert vs.static_checks(cfg, report, None, players) is not None, report.render()
    assert report.ok, report.render()
    vs.engine_load(cfg, report, tics=35)
    assert report.ok, report.render()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["example.cfg", "example.wad"]


@requires_doomgen
@requires_acc
def test_capture_multiagent_scenario_runs(probes, tmp_path):
    snap_dir = tmp_path / "snap"
    result = subprocess.run(
        [
            sys.executable,
            str(SKILL / "scripts" / "capture_multiagent_scenario.py"),
            str(probes / "ok.cfg"),
            "--agents",
            "2",
            "--tics",
            "8",
            "--port",
            str(_worker_port(12)),
            "--out",
            str(snap_dir),
        ],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    summary = json.loads((snap_dir / "summary.json").read_text())
    assert len(summary["players"]) == 2
    for player in summary["players"]:
        assert "health" in player and player["health"] > 0
        assert player["dead"] is False
        assert player["dead_steps"] == 0
    assert (snap_dir / "snapshot.pkl").is_file()
    if importlib.util.find_spec("matplotlib") is not None:
        assert (snap_dir / "topdown.png").is_file()
        assert (snap_dir / "overview.png").is_file()


@requires_doomgen
@requires_acc
@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_play_netgame_dry_run(probes):
    result = subprocess.run(
        [
            "bash",
            str(SKILL / "scripts" / "play_netgame.sh"),
            "--dry-run",
            "--players",
            "4",
            "--mode",
            "deathmatch",
            "--colors",
            "ff 00 00,ff 00 00,ff 00 00,00 ff 00",
            str(probes / "ok.wad"),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "-host 4" in result.stdout
    assert "-join 127.0.0.1:" in result.stdout
    assert "Player3" in result.stdout


@requires_doomgen
@requires_acc
def test_cfg_warning_caught_by_engine_load(skill_modules, probes, tmp_path):
    vs, _ = skill_modules
    cfg = tmp_path / "bad_cfg.cfg"
    cfg.write_text(
        f"doom_scenario_path = {probes / 'ok.wad'}\n"
        "screen_resolution = RES_160X120\n"
        "audio_sampling_rate = 22050\n"
        "available_buttons = { MOVE_FORWARD }\n"
        "mode = PLAYER\n"
    )
    report = vs.Report("bad_cfg")
    vs.engine_load(cfg, report, tics=10)
    assert not report.ok
    assert "WARNING! Loading config from:" in " ".join(report.failures)


def test_integer_reward_lint(skill_modules):
    vs, _ = skill_modules
    source = "global int 0:reward;\nscript 1 OPEN { reward = 0; reward += 1.0; }"
    report = vs.Report("fixed")
    vs.check_integer_reward("src", source, report)
    assert report.ok
    for bad_stmt in ("reward -= 2;", "reward++;", "++reward;"):
        report = vs.Report("integer")
        vs.check_integer_reward(
            "src", f"{source}\nscript 2 OPEN {{ {bad_stmt} }}", report
        )
        assert not report.ok, bad_stmt


def test_deathmatch_spawn_telefrag_note(skill_modules):
    vs, _ = skill_modules
    spawns = [11, 11, 11, 11]
    report = vs.Report("dm_raw")
    vs.check_spawns({"gameargs": "-deathmatch +sv_norespawn 1"}, spawns, 4, report)
    assert report.ok
    assert any("NODAMAGE" in note for note in report.notes), report.render()

    report_protected = vs.Report("dm_nodamage")
    vs.check_spawns(
        {"gameargs": "-deathmatch +sv_norespawn 1"},
        spawns,
        4,
        report_protected,
        lumps=[("DECORATE", b"actor DMPlayer : DoomPlayer { +NODAMAGE }\n")],
    )
    assert report_protected.ok
    assert not any(
        "NODAMAGE" in note for note in report_protected.notes
    ), report_protected.render()


def test_parse_cfg_append(skill_modules, tmp_path):
    vs, _ = skill_modules
    cfg = tmp_path / "a.cfg"
    cfg.write_text(
        "game_args = -deathmatch\n"
        "game_args += +sv_norespawn 1\n"
        "doom_scenario_path = foo.wad # inline comment\n"
    )
    parsed = vs.parse_cfg(cfg)
    assert parsed["gameargs"] == "-deathmatch +sv_norespawn 1"
    assert parsed["doomscenariopath"] == "foo.wad"


def test_udmf_high_special_and_decorate_replaces(skill_modules):
    vs, _ = skill_modules
    report = vs.Report("udmf")
    vs.check_map_specials(
        {"TEXTMAP": b"linedef { v1 = 0; v2 = 1; special = 277; }"}, report
    )
    assert not report.ok and "277" in " ".join(report.failures)

    report = vs.Report("replaces")
    vs.check_decorate(
        [("DECORATE", b"ACTOR CustomImp : DoomImp replaces MissingMonster {}")],
        {"doomimp"},
        report,
    )
    assert not report.ok and "MissingMonster" in " ".join(report.failures)


def test_package_copy_check_missing_and_stale(skill_modules, tmp_path):
    vs, _ = skill_modules
    (tmp_path / "CMakeLists.txt").write_text("")
    src_scenarios = tmp_path / "scenarios"
    pkg_scenarios = tmp_path / "pkg_scenarios"
    src_scenarios.mkdir()
    pkg_scenarios.mkdir()
    cfg = src_scenarios / "demo.cfg"
    wad = src_scenarios / "demo.wad"
    cfg.write_text("doom_scenario_path = demo.wad\n")
    wad.write_bytes(b"PWAD_NEW")

    with patch.dict(
        sys.modules,
        {"vizdoom": type("M", (), {"scenarios_path": str(pkg_scenarios)})()},
    ):
        missing_report = vs.Report("missing")
        vs.check_package_copy(cfg, wad, missing_report)
        assert not missing_report.ok
        assert "missing in" in " ".join(missing_report.failures)

        (pkg_scenarios / "demo.cfg").write_text("doom_scenario_path = demo.wad\n")
        (pkg_scenarios / "demo.wad").write_bytes(b"PWAD_OLD")
        stale_report = vs.Report("stale")
        vs.check_package_copy(cfg, wad, stale_report)
        assert not stale_report.ok
        assert "differs from" in " ".join(stale_report.failures)

        (pkg_scenarios / "demo.wad").write_bytes(b"PWAD_NEW")
        ok_report = vs.Report("ok")
        vs.check_package_copy(cfg, wad, ok_report)
        assert ok_report.ok


def test_reference_pack_up_to_date(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(SKILL / "scripts" / "build_reference_pack.py"),
            "--vizdoom-root",
            str(REPO_ROOT),
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.returncode == 0
    for name in (
        "acs_functions.md",
        "acs_unsupported.md",
        "line_specials.md",
        "actor_classes.md",
    ):
        assert (tmp_path / name).read_text() == (
            SKILL / "references" / name
        ).read_text(), f"{name} drifted from engine sources; regenerate with build_reference_pack.py"


def test_skill_markdown_paths_exist():
    """Every relative file path referenced in the skill's hand-written docs must exist."""
    docs = [
        SKILL / "SKILL.md",
        SKILL / "pitfalls.md",
        SKILL / "references" / "README.md",
        SKILL / "references" / "tooling.md",
        SKILL / "references" / "vizdoom_scenario_api.md",
        SKILL / "references" / "zdoom_wiki_index.md",
        DOOMGEN / "README.md",
        DOOMGEN / "examples" / "README.md",
    ]
    prefixes = (
        "DoomGen2/",
        "references/",
        "scripts/",
        "templates/",
        "examples/",
        "docs/",
        "src/",
        "scenarios/",
        "tests/",
    )
    placeholders = ("my_scenario", "my_map", "x.wad", "output/", "player<i>", "<", "*")
    missing = []
    for doc in docs:
        base_dirs = [doc.parent, SKILL, DOOMGEN, REPO_ROOT]
        for token in re.findall(r"`([^`\n]+)`", doc.read_text()):
            candidate = token.split()[0].rstrip(".,:;)")
            if not candidate.startswith(prefixes):
                continue
            if any(p in candidate for p in placeholders):
                continue
            if not any((base / candidate).exists() for base in base_dirs):
                missing.append(f"{doc.relative_to(REPO_ROOT)}: {candidate}")
    assert not missing, "Broken relative paths in skill docs:\n" + "\n".join(missing)


def test_vendored_licenses_and_attribution():
    for rel in ("LICENSE", "acc/LICENSE", "zdbsp/LICENSE"):
        path = DOOMGEN / rel
        assert path.is_file() and path.stat().st_size > 100, f"missing {path}"
    for doc in (
        SKILL / "SKILL.md",
        DOOMGEN / "README.md",
        SKILL / "references" / "tooling.md",
    ):
        assert "https://github.com/TTomilin/COMRAD" in doc.read_text(), doc


def test_vendored_binaries_match_provenance():
    """Every bundled executable is listed in PROVENANCE.md with its current SHA-256 and a pinned commit."""
    text = (DOOMGEN / "PROVENANCE.md").read_text()
    rows = re.findall(r"^\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|$", text, re.MULTILINE)
    listed = dict(rows)
    bundled = {
        p.relative_to(DOOMGEN).as_posix()
        for tool in ("acc", "zdbsp")
        for p in (DOOMGEN / tool).iterdir()
        if p.suffix in ("", ".exe") and p.name.startswith(tool)
    }
    assert bundled and set(listed) == bundled, (sorted(listed), sorted(bundled))
    for rel, digest in listed.items():
        actual = hashlib.sha256((DOOMGEN / rel).read_bytes()).hexdigest()
        assert actual == digest, f"{rel} changed; update PROVENANCE.md"
    workflow = (
        REPO_ROOT / ".github" / "workflows" / "test-scenario-skill.yml"
    ).read_text()
    for tool in ("ACC", "ZDBSP"):
        pin = re.search(
            rf"^\s*{tool}_COMMIT: ([0-9a-f]{{40}})$", workflow, re.MULTILINE
        )
        row = re.search(
            rf"^\| `{tool.lower()}/{tool.lower()}` \|.*$", text, re.MULTILINE
        )
        assert pin and row, f"missing {tool} pin or provenance row"
        assert pin.group(1) in row.group(0), f"{tool} pin differs: CI vs PROVENANCE.md"


def test_jsonable_action_accepts_vectors_and_scalars(skill_modules):
    vs, _ = skill_modules
    np = pytest.importorskip("numpy")
    assert vs._jsonable_action(np.array([1, 0, 1])) == [1.0, 0.0, 1.0]
    assert vs._jsonable_action((0, 1)) == [0.0, 1.0]
    assert vs._jsonable_action(np.float32(0)) == 0.0
    json.dumps(vs._jsonable_action(np.zeros(3, dtype=np.int64)))


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_netgame_close_never_raises(skill_modules, platform):
    """Shutdown must not mask the caller's error, even if the worker cannot be reaped."""
    vs, _ = skill_modules
    env = vs.NetgameEnv.__new__(vs.NetgameEnv)
    proc = MagicMock()
    proc.pid = 999999
    proc.wait.side_effect = subprocess.TimeoutExpired("worker", 5)
    env.proc = proc
    timeout = subprocess.TimeoutExpired("taskkill", 5)
    with patch.object(vs.sys, "platform", platform), patch.object(
        vs.signal, "SIGKILL", 9, create=True
    ), patch.object(
        vs.os, "killpg", side_effect=OSError("gone"), create=True
    ) as killpg, patch.object(
        vs.subprocess, "run", side_effect=timeout
    ) as run:
        env.close()
    assert proc.kill.called and env.proc is None
    if platform == "win32":
        assert run.call_args[0][0] == ["taskkill", "/F", "/T", "/PID", "999999"]
        assert not killpg.called
    else:
        killpg.assert_called_once()
        assert not run.called


def test_netgame_close_reaps_session_after_clean_exit(skill_modules):
    """On POSIX, engine processes left in the worker's session are killed too."""
    vs, _ = skill_modules
    env = vs.NetgameEnv.__new__(vs.NetgameEnv)
    proc = MagicMock()
    proc.pid = 999999
    env.proc = proc
    with patch.object(vs.sys, "platform", "linux"), patch.object(
        vs.signal, "SIGKILL", 9, create=True
    ), patch.object(
        vs.os, "killpg", side_effect=ProcessLookupError(), create=True
    ) as killpg:
        env.close()
    killpg.assert_called_once()
    assert not proc.kill.called


def test_count_maps_ignores_namespaced_lumps(skill_modules):
    vs, _ = skill_modules
    binary = [(n, b"") for n in ("THINGS", "LINEDEFS", "SIDEDEFS")]
    lumps = [
        ("MAP01", b""),
        *binary,
        ("P_START", b""),
        ("THINGS", b"patch"),
        ("LINEDEFS", b"patch"),
        ("P_END", b""),
        ("MAP02", b""),
        ("TEXTMAP", b""),
        ("ENDMAP", b""),
        ("MY_START", b""),  # a map name, not a namespace marker
        ("TEXTMAP", b""),
        ("ENDMAP", b""),
    ]
    assert vs.count_maps(lumps) == 3
    assert vs.count_maps(lumps[:8]) == 1


def _wad_bytes(lumps):
    """Minimal PWAD bytes for ``[(name, data), ...]``."""
    body, directory, offset = b"", b"", 12
    for name, data in lumps:
        directory += struct.pack("<ii8s", offset, len(data), name.encode())
        body += data
        offset += len(data)
    return b"PWAD" + struct.pack("<ii", len(lumps), offset) + body + directory


def test_unscoped_scripts_ignored_in_multi_map_wad(skill_modules, tmp_path):
    """SCRIPTS after MAP02's GL nodes must not be blamed on scriptless MAP01."""
    vs, _ = skill_modules
    binary = [
        (n, b"") for n in ("THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SECTORS")
    ]
    lumps = [
        ("MAP01", b""),
        *binary,
        ("MAP02", b""),
        *binary,
        ("BEHAVIOR", b"ACS\0" + b"\0" * 12),
        ("GL_MAP02", b""),
        ("GL_VERT", b""),
        ("SCRIPTS", b"script 1 OPEN { Delay(1); }"),
    ]
    report = _static_report(vs, tmp_path, lumps)
    assert vs.count_maps(vs.read_lumps(tmp_path / "test.wad")) == 2
    assert not any("without a compiled BEHAVIOR" in f for f in report.failures)
    assert any("multi-map WAD" in n for n in report.notes)


def _static_report(vs, tmp_path, lumps):
    (tmp_path / "test.wad").write_bytes(_wad_bytes(lumps))
    cfg = tmp_path / "test.cfg"
    cfg.write_text("doom_scenario_path = test.wad\ndoom_map = map01\n")
    fake_vizdoom = type("M", (), {"scenarios_path": str(tmp_path / "pkg")})()
    with patch.dict(sys.modules, {"vizdoom": fake_vizdoom}):
        report = vs.Report("test")
        vs.static_checks(cfg, report, None)
    return report


@pytest.mark.parametrize(
    "resources, uncompiled",
    [
        ([("P_START", b""), ("SCRIPTS", b"patch"), ("P_END", b"")], False),
        (
            [
                ("P_START", b""),
                ("TEXTMAP", b"patch"),
                ("P_END", b""),
                ("SCRIPTS", b"script 1 OPEN { Delay(1); }"),
            ],
            True,
        ),
    ],
    ids=["patch_named_scripts", "patch_named_textmap"],
)
def test_acs_scan_ignores_namespaced_lumps(
    skill_modules, tmp_path, resources, uncompiled
):
    """Patches named SCRIPTS or TEXTMAP neither invent nor hide standalone ACS source."""
    vs, _ = skill_modules
    binary = [
        (n, b"") for n in ("THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SECTORS")
    ]
    report = _static_report(vs, tmp_path, [("MAP01", b""), *binary, *resources])
    failed = any("without a compiled BEHAVIOR" in f for f in report.failures)
    assert failed == uncompiled, report.render()
