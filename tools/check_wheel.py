# Copyright (c) 2026 Chair for Design Automation, TUM
# Copyright (c) 2026 Munich Quantum Software Company GmbH
# SPDX-License-Identifier: MIT

"""Check the installed wheel and the Core dependency used for release."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import re
import subprocess
import sys
import tomllib
from importlib.metadata import distribution, distributions
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from packaging.requirements import Requirement


def _core_ref() -> str:
    config = Path(__file__).resolve().parents[1] / "cmake" / "ExternalDependencies.cmake"
    match = re.search(r'^set\(MQT_CORE_REV\s+"([^"]+)"\s+', config.read_text(encoding="utf-8"), re.MULTILINE)
    if match is None:
        msg = "Cannot determine MQT_CORE_REV"
        raise ValueError(msg)
    pyproject = config.parents[1] / "pyproject.toml"
    with pyproject.open("rb") as stream:
        uv = tomllib.load(stream)["tool"]["uv"]
    dev_source = uv.get("sources", {}).get("mqt-core")
    if dev_source and dev_source.get("rev", dev_source.get("tag")) != match[1]:
        msg = "The uv development source and the translator select different Core revisions"
        raise ValueError(msg)
    return match[1]


def _check_public_core(ref: str, requirement: Requirement) -> None:
    from packaging.version import Version  # ruff: ignore[import-outside-top-level]

    floor = max((Version(spec.version) for spec in requirement.specifier if spec.operator == ">="), default=None)
    if not ref.startswith("v") or floor is None:
        msg = f"Expected a Core release tag and an explicit minimum in {requirement}, got {ref}"
        raise ValueError(msg)
    tagged = Version(ref.removeprefix("v"))
    if tagged.local or tagged != floor or not requirement.specifier.contains(tagged, prereleases=True):
        msg = f"Core release tag {ref} must match the minimum public version in {requirement}"
        raise ValueError(msg)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-ref", action="store_true")
    parser.add_argument("--bin-dir", action="store_true")
    args = parser.parse_args()
    if args.core_ref:
        print(_core_ref())
        return

    plugin = distribution("mqt-core-plugins-catalyst")
    executable = Path(str(plugin.locate_file("mqt/core/plugins/catalyst/bin/mqt-catalyst-opt")))
    if args.bin_dir:
        print(executable.parent)
        return

    from mqt.core.mlir import QCOProgram  # ruff: ignore[import-outside-top-level]
    from packaging.requirements import Requirement  # ruff: ignore[import-outside-top-level]
    from packaging.utils import canonicalize_name  # ruff: ignore[import-outside-top-level]

    core = distribution("mqt-core")
    requirements = [Requirement(item) for item in core.requires or []]
    extra = {req.name for req in requirements if req.marker and req.marker.evaluate({"extra": "pennylane"})}
    if not {"pennylane2", "pennylane-catalyst"} <= extra or not core.entry_points.select(
        group="pennylane2.plugins", name="mqt.ddsim.default"
    ):
        msg = "Installed Core wheel lacks its PennyLane 2 integration"
        raise RuntimeError(msg)

    if os.environ.get("CHECK_PUBLIC", "").lower() == "true":
        bounds = (Requirement(item) for item in plugin.requires or [])
        _check_public_core(_core_ref(), next(req for req in bounds if canonicalize_name(req.name) == "mqt-core"))
        for dist in distributions():
            if (
                canonicalize_name(dist.metadata["Name"]) != "mqt-core-plugins-catalyst"
                and dist.read_text("direct_url.json") is not None
            ):
                msg = f"{dist.metadata['Name']} came from a direct source instead of the public package index"
                raise RuntimeError(msg)

    from catalyst.utils.runtime_environment import get_cli_path  # ruff: ignore[import-outside-top-level]

    catalyst = distribution("pennylane-catalyst")
    cli_record = next(item for item in catalyst.files or () if item.as_posix() == "catalyst/bin/catalyst")
    cli = Path(get_cli_path())
    if cli.resolve() != Path(cli_record.locate()).resolve() or cli_record.hash is None:
        msg = f"Catalyst selected a CLI outside the installed wheel: {cli}"
        raise RuntimeError(msg)
    with cli.open("rb") as stream:
        binary_digest = hashlib.file_digest(stream, cli_record.hash.mode).digest()
    if base64.urlsafe_b64encode(binary_digest).decode().rstrip("=") != cli_record.hash.value:
        msg = f"Installed Catalyst CLI differs from the wheel RECORD: {cli}"
        raise RuntimeError(msg)

    QCOProgram.from_mlir_str(
        "module { func.func @probe() -> i1 attributes {mqt.entry_point} {"
        ' %c = "bridge_probe.classical"() : () -> i1 return %c : i1 } }',
        allow_unregistered_dialects=True,
    )
    subprocess.run([executable, "--version"], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    tool = ["/usr/bin/otool", "-L"] if sys.platform == "darwin" else ["/usr/bin/ldd"]
    result = subprocess.run([*tool, executable], check=True, capture_output=True, text=True)  # ruff: ignore[subprocess-without-shell-equals-true]
    if re.search(r"lib(?:LLVM|MLIR|mqt-core)|not found", result.stdout, re.IGNORECASE):
        msg = f"Unexpected compiler runtime dependency in {executable.name}:\n{result.stdout}"
        raise RuntimeError(msg)


if __name__ == "__main__":
    _main()
