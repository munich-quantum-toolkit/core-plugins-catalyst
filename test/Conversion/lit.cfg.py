# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# SPDX-License-Identifier: MIT

"""Run the native translator fixtures with the SDK's FileCheck."""

import os
from pathlib import Path

import lit.formats

config = globals()["config"]

config.name = "MQT Catalyst"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir"]
config.test_source_root = str(Path(__file__).parent)
config.test_exec_root = os.environ.get("MQT_CATALYST_LIT_DIR", str(Path(__file__).parent / ".lit"))
