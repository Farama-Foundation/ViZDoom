# Release Notes

## ViZDoom 1.3.4: Bug fixes and dependencies versions bump

*Released on 2026-12-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.4) - [PyPI](https://pypi.org/project/vizdoom/1.3.4/)*

### ViZDoom 1.3.4 Release Notes

This is mostly a maintenance release that fixes an off-by-one error when clipping delta button actions, bumps minimal dependency versions to NumPy 2.0+ and Gymnasium 1.1.0+, and drops Python 3.10 support.

#### What’s Changed

##### Misc

* Add a scenario design skill by @lmBored in [#766](https://github.com/Farama-Foundation/ViZDoom/pull/766)

##### Bug Fixes

* Clip delta button actions to their exact limits in both directions and register `VizdoomDeathmatch-v2` and `VizdoomDeathmatch-MultiBinary-v2` by @mottopanikeiku in [#754](https://github.com/Farama-Foundation/ViZDoom/pull/754)
* Fix pointer arithmetic when resetting a memory arena block in the Doom engine by @jkterry1 in [#723](https://github.com/Farama-Foundation/ViZDoom/pull/723)

##### Build and Dependencies

* Drop Python 3.10 support by @DungNguyen2203 in [#797](https://github.com/Farama-Foundation/ViZDoom/pull/797)
* Require Gymnasium 1.1.0+ and NumPy 2.0+ by @jkterry1 in [#818](https://github.com/Farama-Foundation/ViZDoom/pull/818) and [#819](https://github.com/Farama-Foundation/ViZDoom/pull/819)
* Declare Farama Notifications as a direct runtime dependency by @jkterry1 in [#791](https://github.com/Farama-Foundation/ViZDoom/pull/791)

##### Documentation

* Improve logo visibility in light and dark modes on the homepage and in the README by @jyotirmaypaliwal in [#782](https://github.com/Farama-Foundation/ViZDoom/pull/782), [#783](https://github.com/Farama-Foundation/ViZDoom/pull/783), [#784](https://github.com/Farama-Foundation/ViZDoom/pull/784), and [#789](https://github.com/Farama-Foundation/ViZDoom/pull/789) and @jkterry1 in [#812](https://github.com/Farama-Foundation/ViZDoom/pull/812)
* Fix Gymnasium examples and document the correct `doom_skill` and `doom_map` settings by @hassaanch23 in [#808](https://github.com/Farama-Foundation/ViZDoom/pull/808) and [#815](https://github.com/Farama-Foundation/ViZDoom/pull/815)
* Publish `llms.txt` for coding agents by @BolunDai0216 in [#786](https://github.com/Farama-Foundation/ViZDoom/pull/786)
* Improve documentation navigation, fix example imports, update Python requirements, and remove unused screenshots by @jkterry1 in [#807](https://github.com/Farama-Foundation/ViZDoom/pull/807), [#809](https://github.com/Farama-Foundation/ViZDoom/pull/809), [#810](https://github.com/Farama-Foundation/ViZDoom/pull/810), and [#811](https://github.com/Farama-Foundation/ViZDoom/pull/811)
* Fix broken links, schedule regular link checks, and update documentation build requirements by @BolunDai0216 in [#787](https://github.com/Farama-Foundation/ViZDoom/pull/787) and [#798](https://github.com/Farama-Foundation/ViZDoom/pull/798)
* README updates by @jkterry1 in [#814](https://github.com/Farama-Foundation/ViZDoom/pull/814), [#792](https://github.com/Farama-Foundation/ViZDoom/pull/792), and by @mwydmuch in [#824](https://github.com/Farama-Foundation/ViZDoom/pull/824)
* Use a dedicated Google Analytics property for the ViZDoom documentation by @jyotirmaypaliwal in [#788](https://github.com/Farama-Foundation/ViZDoom/pull/788)

##### CI/CD

* Select the CMake generator that matches the installed Visual Studio version on Windows by @jkterry1 in [#794](https://github.com/Farama-Foundation/ViZDoom/pull/794)
* Run tests on every pull request to `main`, reduce duplicate test jobs, and cancel outdated CI runs by @jkterry1 in [#820](https://github.com/Farama-Foundation/ViZDoom/pull/820), [#793](https://github.com/Farama-Foundation/ViZDoom/pull/793), and [#796](https://github.com/Farama-Foundation/ViZDoom/pull/796)
* Retry temporary API failures in scheduled workflows and CI reports by @Trenza1ore in [#803](https://github.com/Farama-Foundation/ViZDoom/pull/803) and [#817](https://github.com/Farama-Foundation/ViZDoom/pull/817) and @jkterry1 in [#806](https://github.com/Farama-Foundation/ViZDoom/pull/806)
* Filter Dependabot alerts for `uv.lock` and wait for PyPI publishing to finish before reporting missing releases by @Trenza1ore in [#800](https://github.com/Farama-Foundation/ViZDoom/pull/800) and [#801](https://github.com/Farama-Foundation/ViZDoom/pull/801)
* Allow GitHub’s `pullRequest` field in Codespell by @jkterry1 in [#802](https://github.com/Farama-Foundation/ViZDoom/pull/802)
* Upgrade actions versions by @dependabot[bot] in [#804](https://github.com/Farama-Foundation/ViZDoom/pull/804) and @mwydmuch in [#821](https://github.com/Farama-Foundation/ViZDoom/pull/821)
* Publish all Python distributions in one workflow by @mwydmuch in [#821](https://github.com/Farama-Foundation/ViZDoom/pull/821) and [#822](https://github.com/Farama-Foundation/ViZDoom/pull/822)

#### New Contributors

* @DungNguyen2203 made their first contribution in [#797](https://github.com/Farama-Foundation/ViZDoom/pull/797)
* @hassaanch23 made their first contribution in [#808](https://github.com/Farama-Foundation/ViZDoom/pull/808)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.3…1.3.4](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.3...1.3.4)

## ViZDoom 1.3.3: Add Python 3.15 and drop 3.10 support, bundled OpenAL on macOS

*Released on 2026-11-22 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.3) - [PyPI](https://pypi.org/project/vizdoom/1.3.3/)*

### ViZDoom 1.3.3 Release Notes

This patch release adds Python 3.15 and drops Python 3.10 support. It also bundles OpenAL with macOS wheels and delivers multiple bug fixes.

#### What’s Changed

* Size the Gymnasium audio observation by the audio buffer size by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/751](https://github.com/Farama-Foundation/ViZDoom/pull/751)
* Fix OpenAL audio initialization failure handling by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/758](https://github.com/Farama-Foundation/ViZDoom/pull/758)
* Windows: Accept seeds above 2\*\*31 - 1 in dictionary configs and preserve unsigned RNG seeds by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/755](https://github.com/Farama-Foundation/ViZDoom/pull/755) and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/773](https://github.com/Farama-Foundation/ViZDoom/pull/773)
* Preserve integer subclass values in dictionary configs by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/760](https://github.com/Farama-Foundation/ViZDoom/pull/760)
* Honor episode_start_time in is_new_episode() by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/749](https://github.com/Farama-Foundation/ViZDoom/pull/749)
* Reset death and combat counters when starting a new episode by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/748](https://github.com/Farama-Foundation/ViZDoom/pull/748)
* Update CI runners and development version by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/740](https://github.com/Farama-Foundation/ViZDoom/pull/740)
* Windows: Preserve backslashes in quoted demo paths by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/771](https://github.com/Farama-Foundation/ViZDoom/pull/771)
* Bundle Homebrew OpenAL Soft in macOS wheels by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/759](https://github.com/Farama-Foundation/ViZDoom/pull/759)
* Reject oversized commands and support longer recording paths by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/772](https://github.com/Farama-Foundation/ViZDoom/pull/772)
* Apply the death penalty once per death by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/750](https://github.com/Farama-Foundation/ViZDoom/pull/750)
* Map NumPy array Discrete actions through the button map by @mottopanikeiku in [https://github.com/Farama-Foundation/ViZDoom/pull/752](https://github.com/Farama-Foundation/ViZDoom/pull/752)
* Fix crash when Doom engine fails during startup by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/775](https://github.com/Farama-Foundation/ViZDoom/pull/775)
* Add Python 3.15 to build and test workflows by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/776](https://github.com/Farama-Foundation/ViZDoom/pull/776)
* Expand reward coverage and standardize pytest test files by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/777](https://github.com/Farama-Foundation/ViZDoom/pull/777)
* Use SVG favicon so it stays sharp on high-DPI screens by @BolunDai0216 in [https://github.com/Farama-Foundation/ViZDoom/pull/780](https://github.com/Farama-Foundation/ViZDoom/pull/780)
* Reset the sound buffer and renderer when loading a level by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/778](https://github.com/Farama-Foundation/ViZDoom/pull/778)
* Update GitHub issue, pull request templates, README and docs by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/779](https://github.com/Farama-Foundation/ViZDoom/pull/779) and  [https://github.com/Farama-Foundation/ViZDoom/pull/781](https://github.com/Farama-Foundation/ViZDoom/pull/781)

#### New Contributors

* @mottopanikeiku made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/751](https://github.com/Farama-Foundation/ViZDoom/pull/751)
* @BolunDai0216 made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/780](https://github.com/Farama-Foundation/ViZDoom/pull/780)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.2…1.3.3](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.2...1.3.3)

## ViZDoom 1.3.2: Bug fixes

*Released on 2026-10-13 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.2) - [PyPI](https://pypi.org/project/vizdoom/1.3.2/)*

### ViZDoom 1.3.2 Release Notes

This is a patch release that includes two bug fixes.

#### What’s Changed

* Fix labels buffer bounding box dimensions by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/ViZDoom/pull/744](https://github.com/Farama-Foundation/ViZDoom/pull/744)
* Fix pyright check by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/745](https://github.com/Farama-Foundation/ViZDoom/pull/745)
* Fix SIGBUS with sectors info on maps that have a sector with more than 128 lines by @nate27g in [https://github.com/Farama-Foundation/ViZDoom/pull/746](https://github.com/Farama-Foundation/ViZDoom/pull/746)
* Update global limit for number of sector lines by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/747](https://github.com/Farama-Foundation/ViZDoom/pull/747)

#### New Contributors

* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/744](https://github.com/Farama-Foundation/ViZDoom/pull/744)
* @nate27g made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/746](https://github.com/Farama-Foundation/ViZDoom/pull/746)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.1…1.3.2](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.1...1.3.2)

## ViZDoom 1.3.1: state.objects improvements, bug fixes, s390x (IBM Z) support

*Released on 2026-09-20 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.1) - [PyPI](https://pypi.org/project/vizdoom/1.3.1/)*

### ViZDoom 1.3.1 Release Notes

This release focuses on maintenance, providing bug fixes and documentation improvements, it drops Python 3.9 support, and adds support for s390x (IBM Z) architecture.
It also introduces the `category` attribute for `state.objects`, which was previously introduced for `state.labels` in version 1.3.0.

#### What’s Changed

* Added `get_instace_id` method and improved ViZDoom instance id generation to reduce the probability of collisions by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/687](https://github.com/Farama-Foundation/ViZDoom/pull/687)
* Added `sector_id` and `category` attributes to objects, and made other objects and sectors improvements by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/691](https://github.com/Farama-Foundation/ViZDoom/pull/691)
* Added support GCC **BYTE_ORDER** big-endian detection on s390x (IBM Z) by @NinoZdc in [https://github.com/Farama-Foundation/ViZDoom/pull/725](https://github.com/Farama-Foundation/ViZDoom/pull/725) and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/730](https://github.com/Farama-Foundation/ViZDoom/pull/730)
* Dropped Python 3.9 support by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/728](https://github.com/Farama-Foundation/ViZDoom/pull/728)
* Updated lemon.c to compile on newer GCC versions by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/689](https://github.com/Farama-Foundation/ViZDoom/pull/689)
* Fixed Sector.floor_height returning the negative of the actual Z-coordinate by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/690](https://github.com/Farama-Foundation/ViZDoom/pull/690)
* Fixed flashes rendering by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/737](https://github.com/Farama-Foundation/ViZDoom/pull/737)
* Updated type stub generation pipeline by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/697](https://github.com/Farama-Foundation/ViZDoom/pull/697)
* Fixed a potentially vulnerable cloned function by @npt-1707 in [https://github.com/Farama-Foundation/ViZDoom/pull/607](https://github.com/Farama-Foundation/ViZDoom/pull/607)
* Updated black, pyupgrade, and flake8 versions by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/704](https://github.com/Farama-Foundation/ViZDoom/pull/704)
* Made misc docs, tests, and examples updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/700](https://github.com/Farama-Foundation/ViZDoom/pull/700), [https://github.com/Farama-Foundation/ViZDoom/pull/701](https://github.com/Farama-Foundation/ViZDoom/pull/701), [https://github.com/Farama-Foundation/ViZDoom/pull/705](https://github.com/Farama-Foundation/ViZDoom/pull/705), and [https://github.com/Farama-Foundation/ViZDoom/pull/738](https://github.com/Farama-Foundation/ViZDoom/pull/738)
* Updated docs theme by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/711](https://github.com/Farama-Foundation/ViZDoom/pull/711)
* Made misc workflow improvements and fixes by @jkterry1 in [https://github.com/Farama-Foundation/ViZDoom/pull/712](https://github.com/Farama-Foundation/ViZDoom/pull/712), [https://github.com/Farama-Foundation/ViZDoom/pull/713](https://github.com/Farama-Foundation/ViZDoom/pull/713), [https://github.com/Farama-Foundation/ViZDoom/pull/714](https://github.com/Farama-Foundation/ViZDoom/pull/714), [https://github.com/Farama-Foundation/ViZDoom/pull/715](https://github.com/Farama-Foundation/ViZDoom/pull/715) and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/692](https://github.com/Farama-Foundation/ViZDoom/pull/692), [https://github.com/Farama-Foundation/ViZDoom/pull/731](https://github.com/Farama-Foundation/ViZDoom/pull/731), [https://github.com/Farama-Foundation/ViZDoom/pull/736](https://github.com/Farama-Foundation/ViZDoom/pull/736)

#### New Contributors

* @npt-1707 made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/607](https://github.com/Farama-Foundation/ViZDoom/pull/607)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/714](https://github.com/Farama-Foundation/ViZDoom/pull/714)
* @NinoZdc made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/725](https://github.com/Farama-Foundation/ViZDoom/pull/725)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0…1.3.1](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0...1.3.1)

## ViZDoom 1.3.0: Mature Farama Release

*Released on 2026-02-11 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.0) - [PyPI](https://pypi.org/project/vizdoom/1.3.0/)*

### ViZDoom 1.3.0 Release Notes

#### Highlights of this release

* Farama General Standards compliance - ViZDoom now meets [Farama General Standards for projects](https://farama.org/project_standards)
* Original Doom levels - added as Gymnasium environments
* New methods for setting rewards for common actions like kill/item pickup/secret discovery/frag/death/level etc.
* Audio buffer and notification buffer - access in-game audio and messages and notifications in both original and Gymnasium APIs
* Python 3.13 & 3.14 support
* Better docstrings and type hints via .pyi file
* Semantic segmentation - category labels now available for objects in labels buffer

#### What’s Changed (since 1.2.4)

##### Core

* Remove signal trapping by ViZDoom thread by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/599](https://github.com/Farama-Foundation/ViZDoom/pull/599)
* Add kill/item/secret/frag etc. reward methods by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/611](https://github.com/Farama-Foundation/ViZDoom/pull/611)
* Add notification buffer to a state (text that contains in-game messages and notifications, available both in original and Gymnasium API) by @mwydmuch and @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/636](https://github.com/Farama-Foundation/ViZDoom/pull/636), [https://github.com/Farama-Foundation/ViZDoom/pull/654](https://github.com/Farama-Foundation/ViZDoom/pull/654), [https://github.com/Farama-Foundation/ViZDoom/pull/655](https://github.com/Farama-Foundation/ViZDoom/pull/655), [https://github.com/Farama-Foundation/ViZDoom/pull/657](https://github.com/Farama-Foundation/ViZDoom/pull/657), [https://github.com/Farama-Foundation/ViZDoom/pull/674](https://github.com/Farama-Foundation/ViZDoom/pull/674), [https://github.com/Farama-Foundation/ViZDoom/pull/675](https://github.com/Farama-Foundation/ViZDoom/pull/675), and [https://github.com/Farama-Foundation/ViZDoom/pull/658](https://github.com/Farama-Foundation/ViZDoom/pull/658)
* Add ViZDoom Python interface file to aid an IDE for hinting by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/620](https://github.com/Farama-Foundation/ViZDoom/pull/620), [https://github.com/Farama-Foundation/ViZDoom/pull/625](https://github.com/Farama-Foundation/ViZDoom/pull/625), and [https://github.com/Farama-Foundation/ViZDoom/pull/667](https://github.com/Farama-Foundation/ViZDoom/pull/667)
* Add category as label attribute that can be used for semantic segmentation by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/626](https://github.com/Farama-Foundation/ViZDoom/pull/626)
* Add option to set configuration using config string or dict (`DoomGame.set_config`) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/664](https://github.com/Farama-Foundation/ViZDoom/pull/664)
* Add getters for some `DoomGame` attributes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/665](https://github.com/Farama-Foundation/ViZDoom/pull/665)
* Rename `ViZDoomOpenALSoundException` to `ViZDoomNoOpenALSoundException` by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/646](https://github.com/Farama-Foundation/ViZDoom/pull/646)
* Refactor and make `ServerState` more efficient by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/646](https://github.com/Farama-Foundation/ViZDoom/pull/646)

##### Gymnasium

* Add support for truncation in Gymnasium wrapper based on episode timeout by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/587](https://github.com/Farama-Foundation/ViZDoom/pull/587), and [https://github.com/Farama-Foundation/ViZDoom/pull/614](https://github.com/Farama-Foundation/ViZDoom/pull/614)
* Binary buttons now use `MultiBinary` action space by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/615](https://github.com/Farama-Foundation/ViZDoom/pull/615)
* Add the audio buffer to the observation state in Gymnasium wrapper by @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/623](https://github.com/Farama-Foundation/ViZDoom/pull/623)

##### OpenAI Gym

* Remove the original OpenAI Gym wrapper by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/594](https://github.com/Farama-Foundation/ViZDoom/pull/594)

##### Scenarios and environments

* Add original Doom levels as Gymnasium environments by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/662](https://github.com/Farama-Foundation/ViZDoom/pull/662) and [https://github.com/Farama-Foundation/ViZDoom/pull/676](https://github.com/Farama-Foundation/ViZDoom/pull/676)
* Unified configurations (resolution, rendering, etc) for all default environments and bump their version from `v0` to `v1` by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/662](https://github.com/Farama-Foundation/ViZDoom/pull/662)
* Update freedoom to version 0.13 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/613](https://github.com/Farama-Foundation/ViZDoom/pull/613)

##### Determinism improvements

* Make animated textures to reset at the beginning of each episode to ensure screen buffer determinism (make envs with animated textures deterministic) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/672](https://github.com/Farama-Foundation/ViZDoom/pull/672)
* Make audio backend to restart at the beginning of each episode to ensure audio buffer determinism by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/673](https://github.com/Farama-Foundation/ViZDoom/pull/673)

##### Audio buffer

* Add OpenAL init check when using AudioBuffer and other improvments by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/645](https://github.com/Farama-Foundation/ViZDoom/pull/645) and [https://github.com/Farama-Foundation/ViZDoom/pull/651](https://github.com/Farama-Foundation/ViZDoom/pull/651)
* Add `basic_audio.wad` by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/648](https://github.com/Farama-Foundation/ViZDoom/pull/648)

##### Automap buffer

* Add an option to use sprites with automap (`DoomGame.set_automap_render_objects_as_sprites`) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/671](https://github.com/Farama-Foundation/ViZDoom/pull/671)
* Fix automap rendering issues by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/672](https://github.com/Farama-Foundation/ViZDoom/pull/672)

##### Documentation

* Add the HASARD benchmark to the third-party projects list by @TTomilin in [https://github.com/Farama-Foundation/ViZDoom/pull/639](https://github.com/Farama-Foundation/ViZDoom/pull/639)
* Add gifs presenting each default environment by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/677](https://github.com/Farama-Foundation/ViZDoom/pull/677), and [https://github.com/Farama-Foundation/ViZDoom/pull/679](https://github.com/Farama-Foundation/ViZDoom/pull/679)
* Add docs page about SLADE - Doom map editor - configuration with ViZDoom by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/669](https://github.com/Farama-Foundation/ViZDoom/pull/669)
* Fix numerous typos and small issues with documentation by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/612](https://github.com/Farama-Foundation/ViZDoom/pull/612), [https://github.com/Farama-Foundation/ViZDoom/pull/646](https://github.com/Farama-Foundation/ViZDoom/pull/646), [https://github.com/Farama-Foundation/ViZDoom/pull/667](https://github.com/Farama-Foundation/ViZDoom/pull/667), [https://github.com/Farama-Foundation/ViZDoom/pull/679](https://github.com/Farama-Foundation/ViZDoom/pull/679), [https://github.com/Farama-Foundation/ViZDoom/pull/681](https://github.com/Farama-Foundation/ViZDoom/pull/681), [https://github.com/Farama-Foundation/ViZDoom/pull/682](https://github.com/Farama-Foundation/ViZDoom/pull/682)

##### Examples

* Add example benchmarking the VizDoom as Gymnasium vectorized env by @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/616](https://github.com/Farama-Foundation/ViZDoom/pull/616)
* Update learning_stable_baselines3.py to support audio and notifications buffers by @melnimr and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/638](https://github.com/Farama-Foundation/ViZDoom/pull/638), and github.com/Farama-Foundation/ViZDoom/pull/674

##### Building, tests, CI/CD, and dependencies

* Pre-commit fixes and workflow updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/603](https://github.com/Farama-Foundation/ViZDoom/pull/603), [https://github.com/Farama-Foundation/ViZDoom/pull/604](https://github.com/Farama-Foundation/ViZDoom/pull/604), [https://github.com/Farama-Foundation/ViZDoom/pull/605](https://github.com/Farama-Foundation/ViZDoom/pull/605), [https://github.com/Farama-Foundation/ViZDoom/pull/593](https://github.com/Farama-Foundation/ViZDoom/pull/593), [https://github.com/Farama-Foundation/ViZDoom/pull/594](https://github.com/Farama-Foundation/ViZDoom/pull/594), [https://github.com/Farama-Foundation/ViZDoom/pull/596](https://github.com/Farama-Foundation/ViZDoom/pull/596), [https://github.com/Farama-Foundation/ViZDoom/pull/597](https://github.com/Farama-Foundation/ViZDoom/pull/597), [https://github.com/Farama-Foundation/ViZDoom/pull/598](https://github.com/Farama-Foundation/ViZDoom/pull/598)
* Add support for version suffixes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/609](https://github.com/Farama-Foundation/ViZDoom/pull/609), and [https://github.com/Farama-Foundation/ViZDoom/pull/610](https://github.com/Farama-Foundation/ViZDoom/pull/610)
* Misc Boost related fixes by @Trenza1ore and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/631](https://github.com/Farama-Foundation/ViZDoom/pull/631), [https://github.com/Farama-Foundation/ViZDoom/pull/641](https://github.com/Farama-Foundation/ViZDoom/pull/641), [https://github.com/Farama-Foundation/ViZDoom/pull/642](https://github.com/Farama-Foundation/ViZDoom/pull/642), [https://github.com/Farama-Foundation/ViZDoom/pull/643](https://github.com/Farama-Foundation/ViZDoom/pull/643) and [https://github.com/Farama-Foundation/ViZDoom/pull/644](https://github.com/Farama-Foundation/ViZDoom/pull/644)
* Add tests for exceptions by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/646](https://github.com/Farama-Foundation/ViZDoom/pull/646)
* Update workflows to use trusted-publishing by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/650](https://github.com/Farama-Foundation/ViZDoom/pull/650)
* Windows workflow fixes by @mwydmuch and @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/628](https://github.com/Farama-Foundation/ViZDoom/pull/628), [https://github.com/Farama-Foundation/ViZDoom/pull/629](https://github.com/Farama-Foundation/ViZDoom/pull/629) and [https://github.com/Farama-Foundation/ViZDoom/pull/652](https://github.com/Farama-Foundation/ViZDoom/pull/652)
* Run apt-get update before building docs by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/630](https://github.com/Farama-Foundation/ViZDoom/pull/630)
* Drop wheels building for Intel macOS by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/660](https://github.com/Farama-Foundation/ViZDoom/pull/660)
* Switch to pygame-ce by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/653](https://github.com/Farama-Foundation/ViZDoom/pull/653)
* Update pybind11 and workflows to include Python 3.13 and Python 3.14 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/608](https://github.com/Farama-Foundation/ViZDoom/pull/608), and [https://github.com/Farama-Foundation/ViZDoom/pull/666](https://github.com/Farama-Foundation/ViZDoom/pull/666)
* Parallel tests via pytest-xdist by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/668](https://github.com/Farama-Foundation/ViZDoom/pull/668)
* Add support for editable mode (`pip install -e`) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/670](https://github.com/Farama-Foundation/ViZDoom/pull/670)
* Add test for a basic processing loop by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/672](https://github.com/Farama-Foundation/ViZDoom/pull/672)

#### New Contributors

* @melnimr made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/616](https://github.com/Farama-Foundation/ViZDoom/pull/616)
* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/620](https://github.com/Farama-Foundation/ViZDoom/pull/620)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.4…1.3.0](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.4...1.3.0)

## ViZDoom 1.3.0rc1: Original Doom levels, Python 3.14

*Released on 2026-02-08 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.0rc1) - [PyPI](https://pypi.org/project/vizdoom/1.3.0rc1/)*

### ViZDoom 1.3.0rc1 Release Notes

This is the release candidate for ViZDoom 1.3.0 version.

#### What’s Changed

##### New features

* Adding the notifications buffer to ViZDoom Gymnasium wrapper by @melnimr and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/657](https://github.com/Farama-Foundation/ViZDoom/pull/657), [https://github.com/Farama-Foundation/ViZDoom/pull/674](https://github.com/Farama-Foundation/ViZDoom/pull/674), [https://github.com/Farama-Foundation/ViZDoom/pull/675](https://github.com/Farama-Foundation/ViZDoom/pull/675), and [https://github.com/Farama-Foundation/ViZDoom/pull/658](https://github.com/Farama-Foundation/ViZDoom/pull/658)
* Add option to set configuration using config string or dict by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/664](https://github.com/Farama-Foundation/ViZDoom/pull/664)
* Add additional getters for some DoomGame attributes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/665](https://github.com/Farama-Foundation/ViZDoom/pull/665)
* Add original Doom levels as Gymnasium environments by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/662](https://github.com/Farama-Foundation/ViZDoom/pull/662) and [https://github.com/Farama-Foundation/ViZDoom/pull/676](https://github.com/Farama-Foundation/ViZDoom/pull/676)
* Add an option to use sprites with automap by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/671](https://github.com/Farama-Foundation/ViZDoom/pull/671)

##### Determinism improvements

* Make animated textures to reset at the beginning of each episode to ensure screen buffer determinism (make envs with animated textures deterministic) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/672](https://github.com/Farama-Foundation/ViZDoom/pull/672)
* Make audio backend to restart at the beginning of each episode to ensure audio buffer determinism by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/673](https://github.com/Farama-Foundation/ViZDoom/pull/673)

##### Docs

* Notifications buffer examples and fixes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/654](https://github.com/Farama-Foundation/ViZDoom/pull/654), and [https://github.com/Farama-Foundation/ViZDoom/pull/655](https://github.com/Farama-Foundation/ViZDoom/pull/655)
* Update vizdoom.pyi by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/667](https://github.com/Farama-Foundation/ViZDoom/pull/667)

##### Building, tests, CI/CD, and dependencies

* Drop wheels building for Intel macOS by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/660](https://github.com/Farama-Foundation/ViZDoom/pull/660)
* Switch to pygame-ce by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/653](https://github.com/Farama-Foundation/ViZDoom/pull/653)
* Update cibuildwheel action to support Python 3.14 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/666](https://github.com/Farama-Foundation/ViZDoom/pull/666)
* Parallel tests via pytest-xdist by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/668](https://github.com/Farama-Foundation/ViZDoom/pull/668)
* Add support for editable mode (pip install -e) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/670](https://github.com/Farama-Foundation/ViZDoom/pull/670)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev3…1.3.0rc1](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev3...1.3.0rc1)

## ViZDoom 1.3.0.dev3: New notifications buffer, audio buffer improvments, label categories for easy semantic segmentation, maintenance

*Released on 2025-10-22 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.0.dev3) - [PyPI](https://pypi.org/project/vizdoom/1.3.0.dev3/)*

### ViZDoom 1.3.0.dev3 Release Notes

This is the third dev release before the final 1.3.0 release.

#### What’s Changed

##### New features

* Add notifications buffer by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/636](https://github.com/Farama-Foundation/ViZDoom/pull/636)
* Category as label attribute that can be used for semantic segmentation by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/626](https://github.com/Farama-Foundation/ViZDoom/pull/626)
* Benchmarking the VizDoom env in vectorized gymnasium by @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/616](https://github.com/Farama-Foundation/ViZDoom/pull/616)
* Added ViZDoom Python interface file to aid an IDE for hinting by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/620](https://github.com/Farama-Foundation/ViZDoom/pull/620) and [https://github.com/Farama-Foundation/ViZDoom/pull/625](https://github.com/Farama-Foundation/ViZDoom/pull/625)

##### Audio buffer

* Add the audio buffer to the observation state in Gymnasium wrapper by @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/623](https://github.com/Farama-Foundation/ViZDoom/pull/623)
* Add OpenAL init check when using AudioBuffer and other improvments by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/645](https://github.com/Farama-Foundation/ViZDoom/pull/645) and [https://github.com/Farama-Foundation/ViZDoom/pull/651](https://github.com/Farama-Foundation/ViZDoom/pull/651)
* Add basic_audio.wad by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/648](https://github.com/Farama-Foundation/ViZDoom/pull/648)
* Update learning_stable_baselines3.py to support audio buffer by @melnimr in [https://github.com/Farama-Foundation/ViZDoom/pull/638](https://github.com/Farama-Foundation/ViZDoom/pull/638)

##### Docs

* Added the HASARD benchmark to the third-party projects list by @TTomilin in [https://github.com/Farama-Foundation/ViZDoom/pull/639](https://github.com/Farama-Foundation/ViZDoom/pull/639)

##### Tests

* Exception tests, rename ViZDoomOpenALSoundException -> ViZDoomNoOpenALSoundException, refactor ServerState, doc updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/646](https://github.com/Farama-Foundation/ViZDoom/pull/646)

##### Building

* Misc Boost related fixes by @Trenza1ore and @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/631](https://github.com/Farama-Foundation/ViZDoom/pull/631), [https://github.com/Farama-Foundation/ViZDoom/pull/641](https://github.com/Farama-Foundation/ViZDoom/pull/641), [https://github.com/Farama-Foundation/ViZDoom/pull/642](https://github.com/Farama-Foundation/ViZDoom/pull/642), [https://github.com/Farama-Foundation/ViZDoom/pull/643](https://github.com/Farama-Foundation/ViZDoom/pull/643) and [https://github.com/Farama-Foundation/ViZDoom/pull/644](https://github.com/Farama-Foundation/ViZDoom/pull/644)

##### Workflows

* Update workflows to use trusted-publishing by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/650](https://github.com/Farama-Foundation/ViZDoom/pull/650)
* Windows workflow fixes by @mwydmuch and @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/628](https://github.com/Farama-Foundation/ViZDoom/pull/628), [https://github.com/Farama-Foundation/ViZDoom/pull/629](https://github.com/Farama-Foundation/ViZDoom/pull/629) and [https://github.com/Farama-Foundation/ViZDoom/pull/652](https://github.com/Farama-Foundation/ViZDoom/pull/652)
* Run apt-get update before building docs by @Trenza1ore in [https://github.com/Farama-Foundation/ViZDoom/pull/630](https://github.com/Farama-Foundation/ViZDoom/pull/630)

#### New Contributors

* @melnimr made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/616](https://github.com/Farama-Foundation/ViZDoom/pull/616)
* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/620](https://github.com/Farama-Foundation/ViZDoom/pull/620)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev2…1.3.0.dev3](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev2...1.3.0.dev3)

## ViZDoom 1.3.0.dev2: Freedoom 0.13, truncation support, MultiBinary buttons

*Released on 2025-06-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.0.dev2) - [PyPI](https://pypi.org/project/vizdoom/1.3.0.dev2/)*

### ViZDoom 1.3.0.dev2 Release Notes

This is the second dev release before the final 1.3.0 release.

#### What’s Changed

* DoomGame and GameState documentation pages fixes and improvements by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/612](https://github.com/Farama-Foundation/ViZDoom/pull/612)
* Update freedoom to version 0.13 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/613](https://github.com/Farama-Foundation/ViZDoom/pull/613)
* Add support for truncation in Gymnasium wrapper based on episode timeout by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/614](https://github.com/Farama-Foundation/ViZDoom/pull/614)
* Binary buttons now use MultiBinary action space by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/615](https://github.com/Farama-Foundation/ViZDoom/pull/615)
* Update publish actions by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/617](https://github.com/Farama-Foundation/ViZDoom/pull/617) and [https://github.com/Farama-Foundation/ViZDoom/pull/618](https://github.com/Farama-Foundation/ViZDoom/pull/618)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev1…1.3.0.dev2](https://github.com/Farama-Foundation/ViZDoom/compare/1.3.0.dev1...1.3.0.dev2)

## ViZDoom 1.3.0.dev1: Python 3.13 support, remove old signal trapping and OpenAI Gym wrapper

*Released on 2025-05-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.3.0.dev1) - [PyPI](https://pypi.org/project/vizdoom/1.3.0.dev1/)*

### ViZDoom 1.3.0.dev1 Release Notes

This is the first of a few dev releases before the final 1.3.0 release.

#### What’s Changed

* Update actions/download-artifact in /.github/workflows by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/593](https://github.com/Farama-Foundation/ViZDoom/pull/593), [https://github.com/Farama-Foundation/ViZDoom/pull/594](https://github.com/Farama-Foundation/ViZDoom/pull/594), [https://github.com/Farama-Foundation/ViZDoom/pull/596](https://github.com/Farama-Foundation/ViZDoom/pull/596), [https://github.com/Farama-Foundation/ViZDoom/pull/597](https://github.com/Farama-Foundation/ViZDoom/pull/597), [https://github.com/Farama-Foundation/ViZDoom/pull/598](https://github.com/Farama-Foundation/ViZDoom/pull/598)
* Add isEpisodeTimeoutReached/is_episode_timeout_reached method to the core API by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/587](https://github.com/Farama-Foundation/ViZDoom/pull/587)
* Remove the original OpenAI Gym wrapper by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/594](https://github.com/Farama-Foundation/ViZDoom/pull/594)
* Add try/catch block around message queue receive method in the engine by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/600](https://github.com/Farama-Foundation/ViZDoom/pull/600)
* Remove signal trapping by ViZDoom thread by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/599](https://github.com/Farama-Foundation/ViZDoom/pull/599)
* Pre-commit fixes and workflow updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/603](https://github.com/Farama-Foundation/ViZDoom/pull/603), [https://github.com/Farama-Foundation/ViZDoom/pull/604](https://github.com/Farama-Foundation/ViZDoom/pull/604), [https://github.com/Farama-Foundation/ViZDoom/pull/605](https://github.com/Farama-Foundation/ViZDoom/pull/605)
* Add support for version suffixes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/609](https://github.com/Farama-Foundation/ViZDoom/pull/609)
* Fix for a new version suffix by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/610](https://github.com/Farama-Foundation/ViZDoom/pull/610)
* Update workflows to include Python 3.13 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/608](https://github.com/Farama-Foundation/ViZDoom/pull/608)
* Add kill/item/secret/fragReward etc. methods by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/611](https://github.com/Farama-Foundation/ViZDoom/pull/611)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.4…1.3.0.dev1](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.4...1.3.0.dev1)

## ViZDoom 1.2.4: Support for NumPy 2.0+, add building of Windows and Apple Silicon wheels on GH Actions

*Released on 2024-08-20 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.2.4) - [PyPI](https://pypi.org/project/vizdoom/1.2.4/)*

### ViZDoom 1.2.4 Release Notes

This is a maintenance release that fixes some bugs and adds support for NumPy 2.0+.

#### What’s Changed

* Update learning_stable_baselines3.py and other examples by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/581](https://github.com/Farama-Foundation/ViZDoom/pull/581) and [https://github.com/Farama-Foundation/ViZDoom/pull/583](https://github.com/Farama-Foundation/ViZDoom/pull/583)
* Fix the ongoing recording not being saved when close() method was called by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/584](https://github.com/Farama-Foundation/ViZDoom/pull/584)
* Add LevDoom and COOM benchmarks to the tools/projects list by @TTomilin in [https://github.com/Farama-Foundation/ViZDoom/pull/585](https://github.com/Farama-Foundation/ViZDoom/pull/585)
* Building and CI/CD updates/clean up by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/579](https://github.com/Farama-Foundation/ViZDoom/pull/579) and [https://github.com/Farama-Foundation/ViZDoom/pull/586](https://github.com/Farama-Foundation/ViZDoom/pull/586)
* Update pybind11 version to 2.13.4 to support NumPy>=2.0 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/590](https://github.com/Farama-Foundation/ViZDoom/pull/590)
* Add workflows for building Windows wheels by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/591](https://github.com/Farama-Foundation/ViZDoom/pull/591)
* Update workflows to support building macOS Apple Silicon (arm64) wheels by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/592](https://github.com/Farama-Foundation/ViZDoom/pull/592)

#### New Contributors

* @TTomilin made their first contribution in [https://github.com/Farama-Foundation/ViZDoom/pull/585](https://github.com/Farama-Foundation/ViZDoom/pull/585)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.3…1.2.4](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.3...1.2.4)

## ViZDoom 1.2.3: Support for Python 3.12, fix for the Gymnasium wrapper

*Released on 2023-12-16 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.2.3) - [PyPI](https://pypi.org/project/vizdoom/1.2.3/)*

### ViZDoom 1.2.3 Release Notes

The aim of this release is mainly to add support for Python 3.12 and fix a serious bug in the Gymnasium wrapper (thanks @caozhenxiang-kouji for reporting).

#### What’s Changed

* Add support for Python 3.12 by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/570](https://github.com/Farama-Foundation/ViZDoom/pull/570)
* Fix the bug in the Gymnasium wrapper that was constructing correct actions only for `int` type but not for `np.int` types, when `action_space = Discrete` (reported in #574) by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/575](https://github.com/Farama-Foundation/ViZDoom/pull/575)
* Add Farama notifications to the Python package by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/568](https://github.com/Farama-Foundation/ViZDoom/pull/568)
* Add workflows to build docs version by @mgoulao in [https://github.com/Farama-Foundation/ViZDoom/pull/567](https://github.com/Farama-Foundation/ViZDoom/pull/567)
* Add `set/getGameArgs`/`set/get_game_args` methods by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/569](https://github.com/Farama-Foundation/ViZDoom/pull/569)
* Add support for +win_x/y CVARs on Linux and MacOS by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/569](https://github.com/Farama-Foundation/ViZDoom/pull/569)
* Setup.py and tests updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/573](https://github.com/Farama-Foundation/ViZDoom/pull/573)
* Add support for viz_noxserver option on macos by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/577](https://github.com/Farama-Foundation/ViZDoom/pull/577)
* Documentation updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/576](https://github.com/Farama-Foundation/ViZDoom/pull/576) and [https://github.com/Farama-Foundation/ViZDoom/pull/578](https://github.com/Farama-Foundation/ViZDoom/pull/578)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.2…1.2.3](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.2...1.2.3)

## ViZDoom 1.2.2: Fix for Python source distribution missing pybind11, fix manual building

*Released on 2023-09-27 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.2.2) - [PyPI](https://pypi.org/project/vizdoom/1.2.2/)*

### ViZDoom 1.2.2 Release Notes

The aim of this release is mainly to fix some issues with installing ViZDoom on configurations that cannot use binary wheels.

#### What’s Changed

* Create FUNDING.yml by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/557](https://github.com/Farama-Foundation/ViZDoom/pull/557)
* Create CODE_OF_CONDUCT.md by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/559](https://github.com/Farama-Foundation/ViZDoom/pull/559)
* Building and CI/CD fixes by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/558](https://github.com/Farama-Foundation/ViZDoom/pull/558), [https://github.com/Farama-Foundation/ViZDoom/pull/560](https://github.com/Farama-Foundation/ViZDoom/pull/560), [https://github.com/Farama-Foundation/ViZDoom/pull/562](https://github.com/Farama-Foundation/ViZDoom/pull/562)
* Documentation updates by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/561](https://github.com/Farama-Foundation/ViZDoom/pull/561), [https://github.com/Farama-Foundation/ViZDoom/pull/563](https://github.com/Farama-Foundation/ViZDoom/pull/563), and [https://github.com/Farama-Foundation/ViZDoom/pull/564](https://github.com/Farama-Foundation/ViZDoom/pull/564)
* `load_config`/`loadConfig` fix by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/565](https://github.com/Farama-Foundation/ViZDoom/pull/565)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.1…1.2.2](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.1...1.2.2)

## ViZDoom 1.2.1: Manylinux wheels, docstrings and argument names in the Python module, and a new documentation website

*Released on 2023-09-11 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.2.1) - [PyPI](https://pypi.org/project/vizdoom/1.2.1/)*

### ViZDoom 1.2.1 Release Notes

This release focuses on improving the user experience by adding support for docstrings and argument names in the Python module, a new documentation website, and, finally, improvements to the building process that allows for prebuilding manylinux wheels. This release does not introduce any changes to the API and is 100% compatible with the previous version.

#### What’s Changed

* Docstrings were added to the Python module by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/544](https://github.com/Farama-Foundation/ViZDoom/pull/544)
* Argument names were added to the Python module by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/549](https://github.com/Farama-Foundation/ViZDoom/pull/549)
* A new documentation website based on Sphinx was created by @mgoulao, @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/540](https://github.com/Farama-Foundation/ViZDoom/pull/540), [https://github.com/Farama-Foundation/ViZDoom/pull/551](https://github.com/Farama-Foundation/ViZDoom/pull/551), [https://github.com/Farama-Foundation/ViZDoom/pull/554](https://github.com/Farama-Foundation/ViZDoom/pull/554)
* Manylinux wheels workflow using cibuildwheel was added by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/552](https://github.com/Farama-Foundation/ViZDoom/pull/552)
* Python 3.7 support was dropped by @mwydmuch in [https://github.com/Farama-Foundation/ViZDoom/pull/550](https://github.com/Farama-Foundation/ViZDoom/pull/550)

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.2.0…1.2.1](https://github.com/Farama-Foundation/ViZDoom/compare/1.2.0...1.2.1)

## ViZDoom 1.2.0: add Gymnasium wrapper, Pickle support, and ARM compatibility

*Released on 2023-05-12 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.2.0) - [PyPI](https://pypi.org/project/vizdoom/1.2.0/)*

### ViZDoom 1.2.0 Release Notes

This release adds official Gymnasium support, support for serialization using Pickle, and ARM compatibility. Besides that, it improves and modernizes the codebase to simply further maintenance of the library.

**ViZDoom core API and Gym wrapper remain unchanged in this release. The code using the 1.1.X version should be fully compatible with this release.**

#### New Features and Improvements:

- **Added Gymnasium support.** The wrapper for Gymnasium 0.28 was added, and from now on it will be an integral part of the library. The old Gym 0.26 wrapper remains as an optional extra. Because of that, we mark this release as the next minor release for the first time in 4 years.
- **Added  Pickle support.**
  - The Gymnasium/Gym wrappers now support the serialization of environments via pickle. Now both the environments and their states can be serialized.
  - The `GameState` object and its subobjects, which are returned from C++ by `DoomGame.get_state()` method in core Python API, now also support serialization. However, `DoomGame` object that wraps the game engine cannot be serialized.
- **Compatibility with ARM.** The library can now be easily compiled and installed on ARM Linux as well as on Apple Silicon.
- **Python 3.11 support.** The ViZDoom library can now be installed with Python 3.11.

#### Environments:

The default configurations for all build-in scenarios/environments were unified to use 320x240 resolution (original DOS Doom resolution) as default.

#### Bug Fixes and Documentation Updates:

This release introduces numerous improvements to the codebase that will simplify further maintenance:

- Pre-commit-hooks with code formatting and checks were added.
- All assembler code was removed. Instead, the C/C++ code that was present in the engine as a fallback is now used instead. Currently, these assembler parts are not bringing significant performance improvements and thus were not worth keeping in our opinion. Because of that, the assembler compiler was removed from the list of dependencies as it’s no longer needed.
- Lemon and Zipdir libraries were updated to the newer versions to fix issues with a building project on ARM machines and some Windows configurations.
- Fixed some deprecation warnings in the C/C++ codebase.
- Updated and cleaned-up documentation related to the project building.
- Added a long description for the PyPI package page.
- Added many tests for both core API and the Gymnasium wrapper.
- Cleaned up the codebase and removed unused files, scripts, commented code blocks, and Visual Studio project files.

**Full Changelog**: [https://github.com/Farama-Foundation/ViZDoom/compare/1.1.14…1.2.0](https://github.com/Farama-Foundation/ViZDoom/compare/1.1.14...1.2.0)

## ViZDoom 1.1.14

*Released on 2023-01-07 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.14) - [PyPI](https://pypi.org/project/vizdoom/1.1.14/)*

### Changes in ViZDoom 1.1.14

#### Support for Apple Silicon

- Fixed building on Apple Silicon Macbooks.

#### Gym

- OpenAI Gym environment wrappers were updated to the Gym v0.26 API version.

## ViZDoom 1.1.13

*Released on 2022-04-18 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.13) - [PyPI](https://pypi.org/project/vizdoom/1.1.13/)*

### Changes in ViZDoom 1.1.13

#### Releases

- The pybind11 library and freedoom2.wad are now part of the source release instead of being downloaded during building.

#### Consts

- Added new consts: `DEFAULT_FPS` (= `DEFAULT_TICRATE`), `DEFAULT_FRAMETIME_S` (= `1.0 / DEFAULT_TICRATE`), `DEFAULT_FRAMETIME_MS` (= `DEFAULT_FRAMETIME_S * 1000`);

## ViZDoom 1.1.12

*Released on 2022-04-01 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.12) - [PyPI](https://pypi.org/project/vizdoom/1.1.12/)*

### Changes in ViZDoom 1.1.12

#### New OpenAI Gym wrapper

- Added a new wrapper for OpenAI Gym.

## ViZDoom 1.1.11

*Released on 2021-11-22 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.11) - [PyPI](https://pypi.org/project/vizdoom/1.1.11/)*

### Changes in ViZDoom 1.1.11

#### Python

- Fixed issues with installing/building Python package.

## ViZDoom 1.1.10

*Released on 2021-11-10 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.10) - [PyPI](https://pypi.org/project/vizdoom/1.1.10/)*

### Changes in ViZDoom 1.1.10

#### Python Bindings

- Fixed support for Python 3.10
- Removed dependency on Numpy and simplified the process of building Windows wheels.

#### Input/output

- Added support for tuples and ndarrays as arguments in many functions, where previously only lists were accepted.

## ViZDoom 1.1.9

*Released on 2021-09-30 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.9) - [PyPI](https://pypi.org/project/vizdoom/1.1.9/)*

### Changes in ViZDoom 1.1.9

#### Audio buffer

- Added `audio_buffer` to `State` and related methods `is/setAudioBufferEnabled`, `get/setAudioSamplingRate`, `get/setAudioBufferSize`.

#### Save/load methods

- Added `save` and `load` methods that allow saving/loading game to/from a file.

#### Misc

- Added `viz_bots_path` CVAR that allows specifying path to custom bots configuration.

## ViZDoom 1.1.8

*Released on 2020-10-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.8) - [PyPI](https://pypi.org/project/vizdoom/1.1.8/)*

### Changes in ViZDoom 1.1.8

#### Objects and sectors

- Added `is/setObjectsInfoEnabled`, `is/setSectorsInfoEnabled` methods to Python and C++ to enable information about all objects or/and sectors (map layout) present in the current episode/level.
- Added `objects` and `sectors` fields to `GameState` in Python and C++.

#### Config files

- Added missing GameVariables introduced in 1.1.5 to the Config parser.
- Added missing GameVariables introduced in 1.1.7 to the Config parser.
- Added `objectsInfoEnabled/objects_info_enabled`.

#### Python, Java, Lua

- Dropped support for Python 2.7
- Dropped support for Java bindings
- Dropped support for Lua/Torch bindings

## ViZDoom 1.1.8pre

*Released on 2019-08-27 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.8pre) - [PyPI](https://pypi.org/project/vizdoom/1.1.8pre/)*

## ViZDoom 1.1.7

*Released on 2018-12-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.7) - [PyPI](https://pypi.org/project/vizdoom/1.1.7/)*

### Changes in ViZDoom 1.1.7

#### Python & Julia

- Added missing `is_multiplayer_game` method to Python and Julia binding.

#### CVARS

- Added `VIEW_HEIGHT`, `CAMERA_POSITION_X`/`Y`/`Z`, `CAMERA_ANGLE`, `CAMERA_PITCH`, `CAMERA_ROLL` and `CAMERA_FOV` GameVariables.

## ViZDoom 1.1.6

*Released on 2018-07-16 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.6) - [PyPI](https://pypi.org/project/vizdoom/1.1.6/)*

### Changes in ViZDoom 1.1.6

#### Julia specific

- Julia binding added.

#### Server state

- Added `getServerState` method that returns `ServerState` object.

#### Multiplayer

- Added timeout for network game synchronization controlled by `viz_connect_timeout` CVAR.
- Fixed `viz_spectator` CVAR.

#### Python specific

- Added Python interpreter version check.

## ViZDoom 1.1.5

*Released on 2018-05-14 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.5) - [PyPI](https://pypi.org/project/vizdoom/1.1.5/)*

### Changes in ViZDoom 1.1.5

#### Automap

- Added `viz_am_scale` CVAR (CVAR version of `am_scale` CCMD).
- Added `viz_am_center` CVAR (and `am_center` CCMD).

#### Buttons and actions

- **Added `getButton` method.**

#### Episode recording and replaying

- Added `isRecordingEpisode` and `isReplayingEpisode` methods.

#### GameVariables

- **`KILLCOUNT` counts all kills, including multilayer kills.**
- **`HITCOUNT`, `HITS_TAKEN`, `DAMAGECOUNT`, `DAMAGE_TAKEN` game variables added.**

#### Labels

- **Added appending “Dead” prefix to label’s name when actor is a corpse.**
- **Added bounding box information to Label object in `x`, `y`, `width` and `height` fields.**
- **Added `objectAngle`, `objectPitch`, `objectRoll`, `objectVelocityX/Y/Z` fields to Label object.**

#### Windows specific

- Fixed problem with building on Windows 8.1 and 10.
- Added scripts for downloading freedoom2.wad and assembling Python packages.

#### Rendering

- Fixed minor rendering issues in the depth and labels buffers.
- Fixed order of color values in `RGB/BGR` modes of `ScreenFormat`.

## ViZDoom 1.1.5pre

*Released on 2017-10-22 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.5pre) - [PyPI](https://pypi.org/project/vizdoom/1.1.5pre/)*

## ViZDoom 1.1.4

*Released on 2017-09-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.4) - [PyPI](https://pypi.org/project/vizdoom/1.1.4/)*

### Changes in ViZDoom 1.1.4

#### Automap

- Added `am_scale` CCMD.

#### Scenarios

- Fixed `KILLCOUNT` GameVariable for ChainsawMarine in `defend_the_center` and `deathmatch` scenarios.

#### Python specific

- **Ported Python binding to pybind11 as a replacement for Boost.Python.**
- Fixed problems with `pip install` detecting Python interpreter, includes and libraries from different Python versions.

## ViZDoom 1.1.3

*Released on 2017-07-08 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.3) - [PyPI](https://pypi.org/project/vizdoom/1.1.3/)*

### Changes in ViZDoom 1.1.3

#### Rendering options

- Added `setRenderScreenFlashes` and `setRenderAllFrames` methods.
- Added `viz_ignore_render_mode` CVAR which disables overriding rendering settings.

#### GameVariables

- **Added `ANGLE`, `PITCH`, `ROLL`, `VELOCITY_X`/`Y`/`Z` GameVariables.**

#### Missing config keys

- Added support for `DEATHCOUNT`, `USER31` - `USER60`, `PLAYER_NUMBER`, `PLAYER_COUNT`, `PLAYER1_FRAGCOUNT` - `PLAYER16_FRAGCOUNT`, `POSITION_X`/`Y`/`Z` GameVariables in the config file.
- Added support for `ALTATTACK` Button in the config file.

#### Java specific

- Fixed `makeAction`.
- Added missing `POSITION_X`/`Y`/`Z` Game Variables.

#### Python specific

- Added manual GIL management for better performance when used with Python threads.

#### Windows specific

- Fixed building for Windows 10.

## ViZDoom 1.1.2

*Released on 2017-06-11 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.2) - [PyPI](https://pypi.org/project/vizdoom/1.1.2/)*

### Changes in ViZDoom 1.1.2

#### Multiplayer

- Added `isMultiplayerGame` method.
- Added `viz_respawn_delay` CVAR, which allows controlling the delay between respawns in multiplayer games.
- Added `viz_spectator` CVAR, which allows connecting to multiplayer games as a spectator.
- **Maximum number of connected players raised to 16, `PLAYER9_FRAGCOUNT` - `PLAYER16_FRAGCOUNT` GameVariables added.**

#### Missing methods

- Added `isRunning`, `isDepthBufferEnabled`, `isLabelsBufferEnabled` and `isAutomapBufferEnabled` missing methods to Python and Lua bindings.

## ViZDoom 1.1.1

*Released on 2017-03-23 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.1) - [PyPI](https://pypi.org/project/vizdoom/1.1.1/)*

### Changes in ViZDoom 1.1.1

#### GameState

- Added `tic` field.
- `GameVariable.DEATHCOUNT` fixed.

#### Lua specific

- Fixed crash when calling `getState` in a terminal state.

#### Python specific

- Fixed minor memory leak
- Fixed crash when calling `getState` in a terminal state.

## ViZDoom 1.1.0

*Released on 2016-12-23 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.0) - [PyPI](https://pypi.org/project/vizdoom/1.1.0/)*

### Changes in ViZDoom 1.1.0

#### Buffers

- Depth buffer is now a separate buffer in state and `ScreenFormat` values with it were removed - `is/setDepthBufferEnabled` added.
- Added in frame actors labeling feature -`is/setLabelsBufferEnabled` added.
- Added buffer with in game automap - `is/setAutomapBufferEnabled`, `setAutomapMode`, `setAutomapRoate`, `setAutomapRenderTextures`, `AutomapMode` enum added.

#### GameState

- `getState` will now return `nullptr/null/None` if game is in the terminal state.
- `imageBuffer` renamed to `screenBuffer`.
- Added `depthBuffer`, `labelsBuffer` and `automapBuffer` and `labels` fields.

#### Rendering options

- The option to use minimal hud instead of default full hud - `setRenderMinimalHud` added.
- The option to enable/disable effects that use sprites - `setRenderEffectsSprites` added.
- The option to enable/disable in game messages independently of the console output - `setRenderMessages` added.
- The option to enable/disable corpses - `setRenderCorpses` added.

#### Episode recording and replaying

- The option to record and replay episodes, based on adapted ZDoom’s demo mechanism -
  recording `filePath` argument added to `newEpisode`, `replayEpisode` added.
- The option to replay demo from other players’ perspective.

#### Ticrate

- The option to set number of tics executed per second in ASNYC Modes.
- New `ticrate` optional argument in `doomTicsToMs`, `msToDoomTics`.
- `doomTicsToSec` and `secToDoomTics` added.

#### Paths

- **Paths in config files are now relative to config file.**
- setting **vizdoom_path** and **doom_game_path** is no longer needed - they default to location(installation) of vizdoom.so.

#### Others

- ZDoom engine updated to 2.8.1.
- **Basic support for multiplayer in PLAYER and SPECTATOR Modes.**
- Improved exceptions messages.
- Bugs associated with paths handling were fixed.
- Many minor bugs were fixed.
- Possibility to change scenario wad during runtime (only first map from WAD file).
- Added `viz_debug` CVAR to control some diagnostic messages.

#### C++ specific

- A lot of overloaded methods turned into a methods with default arguments.
- `getState()` now returns `GameStatePtr (std::shared_ptr<GameState>)` instead of `GameState`.
- Buffers are now copied.
- GameState’s buffer has now `ImageBufferPtr (std::shared_ptr<ImageBuffer>)` type - `Buffer (std::vector<uint8_t>)`.
- GameState’s gameVariables are now vector of doubles instead of ints.

#### Lua specific

- Lua binding added.
- Support for LuaRocks installation for Linux and MacOS.

#### Java specific

- GameState buffers type changed to byte[].
- Performance improved.
- Java exceptions handling fixed.
- Few functions fixed.

#### Python specific

- Consts added to Python.
- Aliases for `doom_fixed_to_double` - `doom_fixed_to_float` added.
- Support for pip installation for Linux and MacOS.

## ViZDoom 1.1.0rc

*Released on 2016-11-26 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.0rc) - [PyPI](https://pypi.org/project/vizdoom/1.1.0rc/)*

## ViZDoom 1.0.4

*Released on 2016-06-14 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.4) - [PyPI](https://pypi.org/project/vizdoom/1.0.4/)*

## 1.1.0pre-CIG2016-warm-up-fixed: ViZDoom 1.1.0pre-CIG2016

*Released on 2016-06-12 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.1.0pre-CIG2016-warm-up-fixed) - [PyPI](https://pypi.org/project/vizdoom/1.1.0pre-CIG2016-warm-up-fixed/)*

## ViZDoom 1.0.3

*Released on 2016-05-29 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.3) - [PyPI](https://pypi.org/project/vizdoom/1.0.3/)*

## ViZDoom 1.0.2

*Released on 2016-05-17 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.2) - [PyPI](https://pypi.org/project/vizdoom/1.0.2/)*

## ViZDoom 1.0.1

*Released on 2016-05-08 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.1) - [PyPI](https://pypi.org/project/vizdoom/1.0.1/)*

## ViZDoom 1.0.0

*Released on 2016-04-18 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.0) - [PyPI](https://pypi.org/project/vizdoom/1.0.0/)*

## 1.0.0-rc: ViZDoom 1.0.0rc

*Released on 2016-03-25 - [GitHub](https://github.com/Farama-Foundation/ViZDoom/releases/tag/1.0.0-rc) - [PyPI](https://pypi.org/project/vizdoom/1.0.0-rc/)*
