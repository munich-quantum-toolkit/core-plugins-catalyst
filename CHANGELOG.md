<!-- Entries in each category are sorted by merge time, with the latest PRs appearing first. -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on a mixture of [Keep a Changelog] and [Common Changelog].
This project adheres to [Semantic Versioning], with the exception that minor
releases may include breaking changes.

## [1.2.0] - 2026-12-09

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#120)._

This is the final release of the Catalyst plugin before the repository is
archived. Development continues in [MQT Core]. Program exchange is also possible
through [`jeff`][jeff].

This release is compatible with Catalyst 0.15.0 and PennyLane 0.45.1.

### Added

- 🐍 Start building CPython 3.15 wheels ([#198]) ([**@denialhaag**])

### Changed

- 📦 Download the pinned LLVM/MLIR SDK during CMake configuration ([#296])
  ([**@denialhaag**])
- ⬆️ Update [munich-quantum-toolkit/workflows] to `v3.0.0` ([#296])
  ([**@denialhaag**])
- ⬆️ Require Python 3.11.5 or newer ([#287]) ([**@denialhaag**])
- ⬆️ Update `clang-tidy` to version 23 ([#251]) ([**@denialhaag**])
- ⬆️ Require CMake 3.28 or newer for source builds ([#235]) ([**@burgholzer**])
- ⬆️ Raise the macOS deployment target to 13.3 to enable `std::format` in libc++
  ([#219]) ([**@denialhaag**])

## [1.1.0] - 2026-07-15

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#110)._

This release is compatible with Catalyst 0.15.0 and PennyLane 0.45.0.

### Changed

- ⬆️ Update Catalyst to version 0.15.0 ([#135]) ([**@flowerthrower**])

## [1.0.1] - 2026-06-02

This release is compatible with Catalyst 0.14.1 and PennyLane 0.44.1.

### Added

- 🚸 Add [CMake presets] to provide a standardized and reproducible way to
  configure builds ([#137]) ([**@denialhaag**])

### Changed

- ⬆️ Update [munich-quantum-toolkit/workflows] to version `v2.0.2` ([#137])
  ([**@denialhaag**])
- 📌 Pin `pennylane` to 0.44 to ensure compatibility with Catalyst 0.14.1
  ([#139]) ([**@flowerthrower**])
- ⬆️ Update Catalyst to version 0.14.1 ([#77]) ([**@denialhaag**])

## [1.0.0] - 2026-01-26

This release is compatible with Catalyst 0.14.0 and PennyLane 0.44.0.

### Added

- ⬆️ Add Python 3.14 support ([#45]) ([**@flowerthrower**], [**@burgholzer**])
- 🐍 Introduce Python package providing Catalyst plugin utilities and device
  configuration ([#20]) ([**@flowerthrower**])
- 🧪 Add comprehensive round-trip Python integration tests ([#20])
  ([**@flowerthrower**])
- 🔌 Add MLIR plugin for connecting MQT Core with Catalyst ([#3])
  ([**@flowerthrower**], [**@burgholzer**])
- 📦 Set up the initial repo structure and configuration ([#1])
  ([**@flowerthrower**], [**@burgholzer**])

### Changed

- ⬆️ Update Catalyst to version 0.14.0 ([#45]) ([**@flowerthrower**],
  [**@burgholzer**])
- 🔄 Migrate testing infrastructure from LIT/MLIR-level to Python/pytest ([#20])
  ([**@flowerthrower**])
- 👷 Update CI/CD macOS runners to `macos-15` ([#20]) ([**@flowerthrower**])
- 📦 Bump `mqt-core` to version 3.4.0 ([#20]) ([**@flowerthrower**])

### Removed

- 🗑️ Remove LIT/MLIR test infrastructure and files ([#20])
  ([**@flowerthrower**])

## Initial discussions

_📚 Refer to the [original MQT Core PR] for initial discussions and decisions
leading to this project._

<!-- Version links -->

[1.2.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/releases/tag/v1.2.0
[1.1.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/releases/tag/v1.1.0
[1.0.1]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/releases/tag/v1.0.1
[1.0.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/releases/tag/v1.0.0

<!-- PR links (sorted by PR number in descending order) -->

[#296]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/296
[#287]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/287
[#251]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/251
[#235]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/235
[#219]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/219
[#198]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/198
[#139]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/139
[#137]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/137
[#135]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/135
[#77]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/77
[#45]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/45
[#20]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/20
[#3]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/3
[#1]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/pull/1

<!-- Contributor -->

[**@flowerthrower**]: https://github.com/flowerthrower
[**@burgholzer**]: https://github.com/burgholzer
[**@denialhaag**]: https://github.com/denialhaag

<!-- General links -->

[Keep a Changelog]: https://keepachangelog.com/en/1.1.0/
[Common Changelog]: https://common-changelog.org
[Semantic Versioning]: https://semver.org/spec/v2.0.0.html
[CMake presets]: https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html
[munich-quantum-toolkit/workflows]: https://github.com/munich-quantum-toolkit/workflows
[original MQT Core PR]: https://github.com/munich-quantum-toolkit/core/pull/881
[MQT Core]: https://github.com/munich-quantum-toolkit/core
[jeff]: https://github.com/unitaryfoundation/jeff
