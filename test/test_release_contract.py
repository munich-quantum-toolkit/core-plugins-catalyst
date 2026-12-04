# Copyright (c) 2026 Chair for Design Automation, TUM
# Copyright (c) 2026 Munich Quantum Software Company GmbH
# SPDX-License-Identifier: MIT

"""Check the upstream Core tag required to publish a plugin wheel."""

from __future__ import annotations

from pathlib import Path
from runpy import run_path
from typing import TYPE_CHECKING, cast

import pytest
from packaging.requirements import Requirement

if TYPE_CHECKING:
    from collections.abc import Callable

_check_public_core = cast(
    "Callable[[str, Requirement], None]",
    run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check_wheel.py"))["_check_public_core"],
)


@pytest.mark.parametrize(
    ("tag", "bounds"),
    [
        ("v4.3.0", ">=4.3.0,<4.4"),
        ("v4.3.0-rc.1", ">=4.3.0rc1,<4.4"),
        ("v4.3.0.dev7", ">=4.3.0.dev7,<4.4"),
    ],
)
def test_core_release_floor(tag: str, bounds: str) -> None:
    """Accept upstream release versions explicitly selected as the minimum."""
    _check_public_core(tag, Requirement(f"mqt-core[pennylane]{bounds}"))


@pytest.mark.parametrize(
    ("ref", "bounds"),
    [
        ("f51af3b", ">=4.3.0.dev0,<4.4"),
        ("v4.3.0rc1", ">=4.3.0,<4.4"),
        ("v4.3.0", ">=4.3.0.dev0,<4.4"),
        ("v4.3.0+local", ">=4.3.0,<4.4"),
        ("v4.3.0rc1", ">=4.3.0rc1,!=4.3.0rc1"),
        ("v4.3.0", "<4.4"),
    ],
)
def test_incompatible_core_revision(ref: str, bounds: str) -> None:
    """Reject candidate commits, nonpublic versions, and mismatched or excluded floors."""
    with pytest.raises(ValueError, match="Core"):
        _check_public_core(ref, Requirement(f"mqt-core[pennylane]{bounds}"))
