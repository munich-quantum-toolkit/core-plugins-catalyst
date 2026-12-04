# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Adapt Catalyst's compile-time QNode payload to the installed MQT Core."""

from __future__ import annotations

import subprocess
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.resources import as_file, files
from io import StringIO
from itertools import chain
from typing import TYPE_CHECKING, ClassVar, override

import mqt.core.mlir as core_mlir
import pennylane2 as qp
from xdsl.dialects import arith
from xdsl.dialects.builtin import (
    ArrayAttr,
    DenseIntOrFPElementsAttr,
    DictionaryAttr,
    ModuleOp,
    OpaqueAttr,
    StringAttr,
    SymbolRefAttr,
    UnregisteredAttr,
)
from xdsl.dialects.func import FuncOp
from xdsl.ir import BlockArgument, ParametrizedAttribute
from xdsl.parser import Parser
from xdsl.passes import ModulePass
from xdsl.printer import Printer
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.utils.exceptions import DiagnosticException, ParseError
from xdsl_jax.dialects import stablehlo

from catalyst.python_interface import Compiler, compiler_transform
from catalyst.python_interface.dialects.catalyst import LaunchKernelOp
from catalyst.python_interface.dialects.quantum import QubitUnitaryOp
from catalyst.utils.exceptions import CompileError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from pennylane2.transforms.core import BoundTransform
    from xdsl.context import Context
    from xdsl.ir import Attribute, Operation, SSAValue


def _translate(source: str, conversion: str) -> str:
    executable = files("mqt.core.plugins.catalyst").joinpath("bin", "mqt-catalyst-opt")
    try:
        with as_file(executable) as path:
            result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                [path, conversion, "--allow-unregistered-dialect", "--mlir-print-op-generic"],
                input=source,
                capture_output=True,
                encoding="utf-8",
                check=False,
            )
    except OSError as exc:
        msg = f"Cannot run packaged mqt-catalyst-opt: {exc}"
        raise CompileError(msg) from exc
    if result.returncode:
        msg = f"mqt-catalyst-opt {conversion} exited with status {result.returncode}: {result.stderr.strip()}"
        raise CompileError(msg)
    return result.stdout


def _literal(value: SSAValue) -> DenseIntOrFPElementsAttr | None:
    definition = value.owner
    if isinstance(definition, (arith.ConstantOp, stablehlo.ConstantOp)) and isinstance(
        definition.value, DenseIntOrFPElementsAttr
    ):
        return definition.value
    return None


def _symbols(attr: Attribute) -> Iterator[SymbolRefAttr | None]:
    if isinstance(attr, SymbolRefAttr):
        yield attr
    elif isinstance(attr, (UnregisteredAttr, OpaqueAttr)):
        if "@" in attr.value.data:
            yield None  # An opaque dialect may encode a reference in its own grammar.
        if isinstance(attr, OpaqueAttr):
            yield from _symbols(attr.type)
    elif isinstance(attr, ArrayAttr):
        for value in attr:
            yield from _symbols(value)
    elif isinstance(attr, DictionaryAttr):
        for value in attr.data.values():
            yield from _symbols(value)
    elif isinstance(attr, ParametrizedAttribute):
        for value in attr.parameters:
            yield from _symbols(value)


def _function_references(operations: Iterable[Operation], names: set[StringAttr]) -> set[StringAttr]:
    references = set()
    for operation in operations:
        block_types = (arg.type for region in operation.regions for block in region.blocks for arg in block.args)
        for attr in chain(
            operation.attributes.values(), operation.properties.values(), operation.result_types, block_types
        ):
            for symbol in _symbols(attr):
                if symbol is None:
                    return names
                references.add(symbol.root_reference)
                references.update(symbol.nested_references)
    return references & names


def _decomposition_catalog(module: ModuleOp) -> tuple[set[StringAttr], set[StringAttr]]:
    # Catalyst supplies a device's decomposition catalog alongside the QNode.
    # Preserve the separate rules in place, including the private functions they
    # use. Only the reachable part belongs to Core's compilation unit.
    functions = {item.sym_name: item for item in module.ops if isinstance(item, FuncOp)}
    if not any("target_gate" in item.attributes for item in functions.values()):
        return set(), set()
    names = set(functions)
    outgoing = {name: _function_references(item.walk(), names) for name, item in functions.items()}
    roots = _function_references((module,), names)
    roots.update(name for name, item in functions.items() if "quantum.node" in item.attributes)
    for item in module.ops:
        if not isinstance(item, FuncOp):
            roots.update(_function_references(item.walk(), names))
    reachable = set()
    while roots:
        name = roots.pop()
        if name not in reachable:
            reachable.add(name)
            roots.update(outgoing[name] - reachable)
    preserved = names - reachable
    shared = set()
    callers = set(preserved)
    while callers:
        for callee in outgoing[callers.pop()] & reachable - shared:
            shared.add(callee)
            callers.add(callee)
    return preserved, shared


def _is_unitary_matrix(value: SSAValue) -> bool:
    return any(use.index == 0 and isinstance(use.operation, QubitUnitaryOp) for use in value.uses)


def _closed_matrices(module: ModuleOp) -> dict[BlockArgument, DenseIntOrFPElementsAttr]:
    # Capture lifts a Python matrix literal into the host and passes it to the
    # kernel. Specialize only matrix arguments with the same literal at every launch.
    kernels = [f for f in module.ops if isinstance(f, FuncOp) and "quantum.node" in f.attributes]
    if len(kernels) != 1 or module.sym_name is None or (host := module.parent_op()) is None:
        return {}
    (kernel,) = kernels
    matrices = [
        arg
        for arg in kernel.args
        if _is_unitary_matrix(arg)
        or any(
            isinstance(use.operation, stablehlo.ConvertOp) and _is_unitary_matrix(use.operation.result)
            for use in arg.uses
        )
    ]
    if not matrices:
        return {}
    callee = SymbolRefAttr(module.sym_name, [kernel.sym_name])
    callees = {callee, SymbolRefAttr(kernel.sym_name)}
    launches = []
    for op in host.walk():
        launch = isinstance(op, LaunchKernelOp) and op.callee == callee
        if launch:
            launches.append(op)
        for name, attr in chain(op.attributes.items(), op.properties.items()):
            if not (launch and name == "callee") and any(ref is None or ref in callees for ref in _symbols(attr)):
                return {}
    if not launches:
        return {}
    constants = {}
    for arg in matrices:
        value = _literal(launches[0].inputs[arg.index])
        if value is not None and all(_literal(call.inputs[arg.index]) == value for call in launches[1:]):
            constants[arg] = value
    return constants


def _payload(module: ModuleOp, preserved: set[StringAttr], *, pure_circuit: bool) -> ModuleOp:
    constants = _closed_matrices(module)
    if not constants and not preserved:
        return module
    mapped: dict[SSAValue, SSAValue] = {}
    specialized = ModuleOp(
        (
            item.clone(value_mapper=mapped)
            for item in module.ops
            if not isinstance(item, FuncOp) or item.sym_name not in preserved
        ),
        attributes=module.attributes,
        sym_name=module.sym_name,
    )
    for arg, value in constants.items():
        local = mapped[arg]
        assert isinstance(local, BlockArgument)
        constant = arith.ConstantOp(value)
        Rewriter.insert_op(constant, InsertPoint.at_start(local.owner))
        local.replace_all_uses_with(constant.result)
        if pure_circuit:
            local.owner.erase_arg(local)
    if pure_circuit and constants:
        kernel = next(iter(constants)).owner.parent_op()
        assert isinstance(kernel, FuncOp)
        function = next(op for op in specialized.ops if isinstance(op, FuncOp) and op.sym_name == kernel.sym_name)
        function.update_function_type()
        if attrs := function.arg_attrs:
            function.properties["arg_attrs"] = ArrayAttr(
                attr for arg, attr in zip(kernel.args, attrs, strict=True) if arg not in constants
            )
    return specialized


def _import_module(module: ModuleOp, preserved: set[StringAttr], *, pure_circuit: bool) -> core_mlir.QCOProgram:
    source = StringIO()
    payload = _payload(module, preserved, pure_circuit=pure_circuit)
    Printer(stream=source, print_generic_format=True).print_op(payload)
    conversion = "--catalyst-to-qco=pure-circuit=true" if pure_circuit else "--catalyst-to-qco"
    qco = _translate(source.getvalue(), conversion)
    try:
        return core_mlir.QCOProgram.from_mlir_str(qco, allow_unregistered_dialects=True)
    except (RuntimeError, ValueError) as exc:
        msg = f"MQT Core failed to import the translated QNode: {exc}"
        raise CompileError(msg) from exc


def _install_module(
    module: ModuleOp, replacement: ModuleOp, preserved: set[StringAttr], shared: set[StringAttr]
) -> None:
    # Catalyst may hold an insertion point before the kernel function to run the
    # next native pass group. Keep the payload block and surviving function objects.
    functions = {item.sym_name: item for item in replacement.ops if isinstance(item, FuncOp)}
    if not shared and (collision := preserved.intersection(functions)):
        msg = f"Translated Catalyst function collides with a preserved symbol: {next(iter(collision)).data!r}."
        raise CompileError(msg)
    original_bodies = preserved | {
        item.sym_name
        for item in module.ops
        if isinstance(item, FuncOp) and item.sym_name in shared and "quantum.node" not in item.attributes
    }
    for item in module.ops:
        if not isinstance(item, FuncOp):
            continue
        # A rule is an independent Catalyst entry point. Preserve its original
        # implementation and callees even if Core specializes or removes copies.
        updated = functions.get(item.sym_name)
        if item.sym_name in original_bodies:
            if updated is not None and updated.function_type != item.function_type:
                msg = f"Translated Catalyst function {item.sym_name.data!r} has an incompatible shared signature."
                raise CompileError(msg)
            continue
        visibility = item.sym_visibility.data if item.sym_visibility else "public"
        markers = {"quantum.node", "quantum.kernel_entry_point"}.intersection(item.attributes)
        if visibility == "private" and not markers:
            continue
        if (
            updated is None
            or updated.function_type != item.function_type
            or (updated.sym_visibility.data if updated.sym_visibility else "public") != visibility
            or not markers.issubset(updated.attributes)
        ):
            msg = f"Translated Catalyst module changed or removed externally visible function {item.sym_name.data!r}."
            raise CompileError(msg)

    for item in tuple(module.ops):
        if isinstance(item, FuncOp) and item.sym_name in original_bodies:
            if updated := functions.get(item.sym_name):
                replacement.body.block.erase_op(updated)
            continue
        if isinstance(item, FuncOp) and (updated := functions.get(item.sym_name)) is not None:
            item.detach()
            item.detach_region(0).drop_all_references()
            item.add_region(updated.detach_region(0))
            item.attributes = updated.attributes
            item.properties = updated.properties
            item.location = updated.location
            Rewriter.replace_op(updated, item)
        else:
            module.body.block.erase_op(item, safe_erase=False)
    Rewriter.inline_block(replacement.body.block, InsertPoint.at_end(module.body.block))


@dataclass(frozen=True)
class _Pipeline(ModulePass):
    name: ClassVar[str] = "mqt-catalyst-pipeline"
    pipeline: str

    @override
    def apply(self, ctx: Context, op: ModuleOp) -> None:
        preserved, shared = _decomposition_catalog(op)
        # With a shared callee, Core must see every caller before it can
        # propagate constants or specialize any native helper.
        program = _import_module(op, set() if shared else preserved, pure_circuit=False)
        try:
            program.run_pass_pipeline(self.pipeline)
        except (RuntimeError, ValueError) as exc:
            msg = f"MQT Core pipeline {self.pipeline!r} failed: {exc}"
            raise CompileError(msg) from exc

        source = _translate(program.ir, "--qco-to-catalyst")
        try:
            replacement = Parser(ctx, source).parse_module()
        except (ParseError, DiagnosticException) as exc:
            msg = f"Invalid translated Catalyst module: {exc}"
            raise CompileError(msg) from exc

        # Catalyst's native compiler verifies its Quantum and StableHLO dialects
        # on resumption. Its xDSL schemas reject valid native control regions.
        _install_module(op, replacement, preserved, shared)


_pipeline_transform = compiler_transform(_Pipeline)


def mqt_pipeline(pipeline: str = "mqt-qco-default") -> BoundTransform:
    """Run an MQT Core pass pipeline during Catalyst compilation.

    Args:
        pipeline: Textual pass pipeline accepted by QCOProgram.run_pass_pipeline.

    Returns:
        A PennyLane transform to apply to a QNode inside qp.qjit.
    """
    return _pipeline_transform(pipeline=pipeline)


_imports: ContextVar[list[core_mlir.QCOProgram]] = ContextVar("mqt_catalyst_imports")


@dataclass(frozen=True)
class _Import(ModulePass):
    name: ClassVar[str] = "mqt-catalyst-import"

    @override
    def apply(self, ctx: Context, op: ModuleOp) -> None:
        captured = _imports.get()
        if captured:
            msg = "Expected a single Catalyst QNode to import."
            raise CompileError(msg)
        preserved, _ = _decomposition_catalog(op)
        captured.append(_import_module(op, preserved, pure_circuit=True))


_import_transform = compiler_transform(_Import)


def to_qco(qnode: qp.QNode, *args: object, **kwargs: object) -> core_mlir.QCOProgram:
    """Lower a PennyLane 2 QNode to a pure QCO circuit without executing it.

    Args:
        qnode: QNode to lower with Catalyst program capture.
        *args: Positional arguments used for capture.
        **kwargs: Keyword arguments used for capture.

    Returns:
        The imported circuit, including measurements used by the circuit.

    Raises:
        CompileError: Catalyst did not produce the requested QNode.
    """
    # Pure import consumes the captured circuit before device preprocessing;
    # the device's decomposition rules are never executed by Core.
    lowered = qp.qjit(
        _import_transform(qnode),
        target="mlir",
        enable_aot_compilation=False,
        collect_decomp_rules=False,
        skip_preprocess=True,
    )
    lowered.aot_compile(*args, **kwargs)
    captured: list[core_mlir.QCOProgram] = []
    token = _imports.set(captured)
    try:
        Compiler.run(lowered.mlir_module)
    finally:
        _imports.reset(token)
    if not captured:
        msg = "Catalyst did not produce a QNode to import."
        raise CompileError(msg)
    return captured[0]
