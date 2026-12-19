# Bundled binaries: provenance

DoomGen2 ships prebuilt `acc` (ACS compiler) and `zdbsp` (node builder)
executables so the scenario skill works out of the box on macOS and Windows.
They are third-party programs, are **not** covered by the DoomGen2 MIT license,
and keep their own licenses (`acc/LICENSE`, `zdbsp/LICENSE`).

| File | Version (reported by the binary) | Platform (`file`) | Upstream source | SHA-256 |
|---|---|---|---|---|
| `acc/acc` | ACC 1.60 (Oct 18 2023) | macOS universal (x86_64, arm64) | [ZDoom/acc @ `1.60`](https://github.com/ZDoom/acc/tree/e37b18ed84b7aa165b558c8af270fd7d50fc4beb) (`e37b18ed84b7aa165b558c8af270fd7d50fc4beb`) | `f60845122b735ef1468c8115120970a4e1b783e4f17bf3464786c3c97afa3612` |
| `acc/acc.exe` | ACC 1.60 | Windows PE32 (x86) | same as above | `a318f4b45818222dc273a68fab37e393d6881e603816c7317da40d2819fa3ce5` |
| `zdbsp/zdbsp` | ZDBSP 1.19 | macOS arm64 | [ZDoom/zdbsp @ `v1.19`](https://github.com/ZDoom/zdbsp/tree/9ca9db2893b33d70ca951806487fb95a5934d593) (`9ca9db2893b33d70ca951806487fb95a5934d593`) | `1411d4abff83c9f8e52c77f63c43f72ad7f98b0e6bfb558d6867d265f388e646` |
| `zdbsp/zdbsp.exe` | ZDBSP 1.19 | Windows PE32 (x86) | same as above | `9add287c7727cec88523977734861830f0d1a33960519788014a9bf7be286a4c` |

`acc/*.acs` are the standard include files from the same ACC tag.

`tests/test_scenario_skill.py::test_vendored_binaries_match_provenance` checks
these hashes, so replacing a binary without updating this file fails the tests.

## Building from source

No Linux binaries are bundled. On Linux (or to rebuild any binary yourself),
build from the pinned tags and put the results on `PATH`. `resolve_compiler`
falls back to `PATH` when no bundled binary matches the host, and callers can
also pass an explicit path, for example `ACSBuilder.compile(acc_path=...)`:

```sh
git clone https://github.com/ZDoom/acc && cd acc && git checkout 1.60
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
# -> build/acc (the .acs include files sit next to it in the source root)

git clone https://github.com/ZDoom/zdbsp && cd zdbsp && git checkout v1.19
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
# -> build/zdbsp (zlib is vendored in the source tree)
```

`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` is required with CMake 4, because both
projects declare an older minimum version. The `test-scenario-skill` CI
workflow builds both tools this way on Linux.

The bundled files were built from these tags by the PR author. Bit-for-bit
reproducibility has not been verified.

## Open licensing question

- `zdbsp` is GPL-2.0-or-later.
- `acc` falls under the Raven/Activision ACC license, which restricts copying
  and use (see `acc/LICENSE`).
