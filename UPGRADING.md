# Upgrade Guide

This document describes breaking changes and how to upgrade. For a complete list
of changes including minor and patch releases, please refer to the
[changelog](CHANGELOG.md).

## [1.2.0]

This is the final release of the Catalyst plugin before the repository is
archived. Development continues in [MQT Core]. Program exchange is also possible
through [`jeff`][jeff].

### Minimum versions

- Use Python 3.11.5 or newer.
- On a Mac, use macOS 13.3 or newer for `std::format` support in libc++.
- To build from source, use CMake 3.28 or newer.

## [1.1.0]

### Explicit Catalyst plugin loading

Catalyst 0.15.0 migrated `apply_pass()` to PennyLane's standard transform API.
It no longer resolves the `catalyst.passes_resolution` entry point via
`name2pass()`.

Pass the plugin path explicitly to `qml.qjit()` instead:

```python
import pennylane as qml

from mqt.core.plugins.catalyst import get_catalyst_plugin_abs_path

plugin_path = str(get_catalyst_plugin_abs_path())


@qml.qjit(pass_plugins={plugin_path}, dialect_plugins={plugin_path})
def module():
    return circuit()
```

<!-- Version links -->

[1.2.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/compare/v1.0.1...v1.1.0

<!-- General links -->

[MQT Core]: https://github.com/munich-quantum-toolkit/core
[jeff]: https://github.com/unitaryfoundation/jeff
