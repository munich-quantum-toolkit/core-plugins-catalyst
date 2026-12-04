# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Import and optimize PennyLane 2 QNodes through the Catalyst compiler."""

from __future__ import annotations

from mqt.core.plugins.catalyst._bridge import mqt_pipeline, to_qco  # ruff: ignore[import-private-name]

__all__ = ["mqt_pipeline", "to_qco"]
