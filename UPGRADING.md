# Upgrade Guide

This document describes breaking changes and how to upgrade. For a complete list
of changes including minor and patch releases, please refer to the
[changelog](CHANGELOG.md).

## [Unreleased]

### PennyLane 2 and the Catalyst compiler transform

The candidate supports CPython 3.12–3.14 on Linux x86-64 and ARM64, and macOS
15 or newer on Apple Silicon. Source builds require CMake 3.29 or newer.

Import PennyLane as `pennylane2`. Create devices with `qp.device`.
Replace the native plugin path, dialect registrations, and paired MQTOpt
conversion passes with `mqt_pipeline()(qnode)` before calling `qp.qjit`.
To obtain a circuit for use outside Catalyst, call `to_qco(qnode, *args)`.
The returned `QCOProgram` accepts Core's ordinary compiler passes.
See the [compiler example](https://github.com/munich-quantum-toolkit/core-plugins-catalyst#using-the-compiler-bridge).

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

[unreleased]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/munich-quantum-toolkit/core-plugins-catalyst/compare/v1.0.1...v1.1.0
