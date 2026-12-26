"""Check ViZDoom's hand-written C++ files from the repository root."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


# Match direct children only. The library and bindings also contain vendored code.
PATHS = [
    ":(glob)include/*",
    ":(glob)src/lib/*",
    ":(glob)src/lib_python/*",
    ":(glob)src/vizdoom/src/viz_*",
    ":(glob)examples/cpp/*",
    ":(exclude)src/lib_python/ViZDoomMethodsDocstrings.h",
    ":(exclude)src/vizdoom/src/viz_doom_classes.h",
]
SOURCES = {".cpp", ".cc", ".cxx"}
HEADERS = {".h", ".hpp", ".hh", ".hxx"}


def check_tidy(files):
    subprocess.run(["clang-tidy", "--verify-config"], check=True)
    # The examples are a separate CMake project with their own compiler flags.
    commands = {}
    for source, build in [(".", "build/lint"), ("examples/cpp", "build/lint-examples")]:
        subprocess.run(
            [
                "cmake",
                "-S",
                source,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            ],
            check=True,
        )
        database = Path(build, "compile_commands.json")
        for entry in json.loads(database.read_text()):
            path = Path(entry["directory"], entry["file"]).resolve()
            commands[path] = build

    # Fail if a new source has no build target. clang-tidy can otherwise silently
    # borrow the command line of an unrelated file.
    sources = [path for path in files if path.suffix in SOURCES]
    missing = [str(path) for path in sources if path.resolve() not in commands]
    if missing:
        raise SystemExit("Missing CMake compile commands for " + ", ".join(missing))

    def analyze(path):
        build = commands[path.resolve()]
        return subprocess.call(["clang-tidy", "--quiet", "-p", build, path])

    print(f"Checking {len(sources)} translation units", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(analyze, sources))
    if any(results):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["format", "tidy"])
    args = parser.parse_args()
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *PATHS])
    files = [Path(os.fsdecode(name)) for name in tracked.split(b"\0") if name]
    files = [path for path in files if path.suffix in SOURCES | HEADERS]

    if args.check == "format":
        print(f"Checking {len(files)} sources and headers", flush=True)
        subprocess.run(["clang-format", "--dry-run", "--Werror", *files], check=True)
    else:
        check_tidy(files)


if __name__ == "__main__":
    main()
