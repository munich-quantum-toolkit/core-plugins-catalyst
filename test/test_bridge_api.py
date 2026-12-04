# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Check failures at the Python-to-native compiler boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import patch

import numpy as np
import pennylane2 as qp
import pytest
from catalyst.python_interface.dialects.catalyst import Catalyst
from catalyst.python_interface.dialects.quantum import Quantum, QubitUnitaryOp
from catalyst.python_interface.pass_api import available_passes
from catalyst.utils.exceptions import CompileError
from xdsl.context import Context
from xdsl.dialects import arith
from xdsl.dialects.builtin import Builtin, ModuleOp, StringAttr
from xdsl.dialects.func import Func
from xdsl.interpreter import Interpreter
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.ir import BlockArgument
from xdsl.parser import Parser
from xdsl.rewriter import InsertPoint, Rewriter

from mqt.core.plugins.catalyst import mqt_pipeline, to_qco

if TYPE_CHECKING:
    from pathlib import Path

    from pennylane2.core.operator import Operator
    from xdsl.passes import ModulePass


def _compiler_pass(pipeline: str = "mqt-qco-default") -> ModulePass:
    bound = mqt_pipeline(pipeline)
    assert bound.pass_name is not None
    return available_passes[bound.pass_name]()(**bound.kwargs)


def test_capture_forwards_keyword_arguments_without_running_the_circuit() -> None:
    """Capture fully annotated QNodes with the caller's positional and named arguments."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(angle: float, *, phase: float) -> qp.measurements.StateMP:
        qp.RX(angle, wires=0)
        qp.RY(phase, wires=0)
        return qp.state()

    with (
        patch("catalyst.jit.QJIT.compile", side_effect=AssertionError("unexpected binary compilation")),
        patch("catalyst.jit.QJIT.run", side_effect=AssertionError("unexpected circuit execution")),
    ):
        program = to_qco(circuit, 0.1, phase=0.2)
    assert program.gate_counts() == {"rx": 1, "ry": 1}


def test_closed_matrix_import_has_no_runtime_matrix_argument() -> None:
    """A closed real-valued matrix can be evaluated directly by Core."""
    matrix = np.array([[0, 1], [1, 0]], dtype=np.float64)
    device = qp.device("lightning.qubit", wires=1)

    @qp.qnode(device)
    def circuit() -> qp.measurements.StateMP:
        qp.QubitUnitary(matrix, wires=0)
        return qp.state()

    program = to_qco(circuit)
    assert "func.func @circuit()" in program.ir
    assert program.expectation_values([{"Z": 1.0}]) == pytest.approx([-1.0])

    @qp.qnode(device)
    def parameterized(angle: float) -> qp.measurements.StateMP:
        qp.QubitUnitary(matrix, wires=0)
        qp.RY(angle, wires=0)
        return qp.state()

    dynamic = to_qco(parameterized, 0.4)
    signature = next(line for line in dynamic.ir.splitlines() if "func.func @parameterized(" in line)
    assert signature.count("%arg") == 1
    assert "tensor<f64>" in signature


def test_pure_import_of_controlled_adjoint_multiwire_unitary() -> None:
    """Evaluate the pure circuit directly through Core's decision diagrams."""
    matrix = np.diag([1, 1j, -1, -1j])

    @qp.qnode(qp.device("lightning.qubit", wires=3))
    def circuit() -> qp.measurements.StateMP:
        qp.Hadamard(0)
        qp.X(2)
        operation = cast("Operator", qp.QubitUnitary(matrix, wires=[1, 2]))
        qp.ctrl(qp.adjoint(operation), control=0)
        return qp.state()

    program = to_qco(circuit)
    assert "func.func @circuit()" in program.ir
    assert program.expectation_values([{"IIY": 1.0}]) == pytest.approx([-1.0])


def test_native_diagnostic(tmp_path: Path) -> None:
    """Keep the original native diagnostic and the failed pass in CompileError."""
    directory = tmp_path / "bin"
    directory.mkdir()
    translator = directory / "mqt-catalyst-opt"
    translator.write_text("#!/bin/sh\necho 'unsupported postselection' >&2\nexit 2\n", encoding="utf-8")
    translator.chmod(0o755)
    with (
        patch("mqt.core.plugins.catalyst._bridge.files", return_value=tmp_path),
        pytest.raises(CompileError, match=r"--catalyst-to-qco exited with status 2: unsupported postselection"),
    ):
        _compiler_pass().apply(Context(), ModuleOp([]))


@pytest.mark.parametrize(
    ("pipeline", "reverse_result", "diagnostic"),
    [
        ("not-a-registered-mqt-pass", "", "not-a-registered-mqt-pass"),
        ("canonicalize", "incomplete MLIR", "Invalid translated Catalyst module"),
    ],
)
def test_pipeline_failure_preserves_catalyst_module(pipeline: str, reverse_result: str, diagnostic: str) -> None:
    """Both native pipelines must finish successfully before replacing the module."""
    ctx = Context()
    ctx.load_dialect(Builtin)
    module = ModuleOp([], sym_name=StringAttr("circuit"))
    body = module.body
    qco = "module { func.func @circuit() attributes {mqt.entry_point} { return } }"
    with (
        patch("mqt.core.plugins.catalyst._bridge._translate", side_effect=[qco, reverse_result]),
        pytest.raises(CompileError, match=diagnostic),
    ):
        _compiler_pass(pipeline).apply(ctx, module)

    assert module.body is body
    assert module.sym_name == StringAttr("circuit")
    module.verify()


def test_next_catalyst_pass_retains_its_insertion_point() -> None:
    """Catalyst schedules the next native pass relative to the original QNode function."""
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)
    before = "module @kernel { func.func @circuit() attributes {quantum.node} { return } }"
    after = before.replace("quantum.node", 'quantum.node, test.changed = "yes"')
    module = Parser(ctx, before).parse_module()
    kernel = module.body.block.first_op
    assert kernel is not None
    insertion_point = InsertPoint.before(kernel)
    qco = "module { func.func @circuit() attributes {mqt.entry_point} { return } }"
    with patch("mqt.core.plugins.catalyst._bridge._translate", side_effect=[qco, after]):
        _compiler_pass("canonicalize").apply(ctx, module)

    next_schedule = ModuleOp([])
    Rewriter.insert_op(next_schedule, insertion_point)
    assert tuple(module.ops) == (next_schedule, kernel)
    assert kernel.attributes["test.changed"] == StringAttr("yes")
    module.verify()


def test_pipeline_cannot_discard_an_exported_sibling() -> None:
    """Even a symbol-DCE pipeline must preserve Catalyst's external entry points."""
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)
    kernel = "func.func @circuit() attributes {quantum.node} { return }"
    module = Parser(ctx, "module { " + kernel + " func.func @other() { return } }").parse_module()
    original = tuple(module.ops)
    qco = "module { func.func @circuit() attributes {mqt.entry_point} { return } }"
    optimized = "module { " + kernel + " }"
    with (
        patch("mqt.core.plugins.catalyst._bridge._translate", side_effect=[qco, optimized]),
        pytest.raises(CompileError, match="externally visible function 'other'"),
    ):
        _compiler_pass("symbol-dce").apply(ctx, module)

    assert tuple(module.ops) == original
    module.verify()


def test_catalog_preserves_unreachable_rules_and_nested_symbol_references() -> None:
    """Keep unknown symbol users and preserve the original device decomposition rule."""
    ctx = Context(allow_unregistered=True)
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)
    kernel = "func.func @circuit() attributes {quantum.node, test.ref = {targets = [@shared]}} { return }"
    helper = "func.func private @shared() { return }"
    rule = 'func.func private @rule() attributes {target_gate = "X"} { return }'
    module = Parser(ctx, f"module {{ {kernel} {helper} {rule} }}").parse_module()
    original_rule = module.body.block.last_op
    assert original_rule is not None
    original_body = original_rule.regions[0]
    qco = "module { func.func @circuit() attributes {mqt.entry_point} { return } }"

    with (
        patch("mqt.core.plugins.catalyst._bridge._translate", side_effect=[qco, f"module {{ {kernel} {rule} }}"]),
        pytest.raises(CompileError, match="collides with a preserved symbol"),
    ):
        _compiler_pass().apply(ctx, module)

    with patch(
        "mqt.core.plugins.catalyst._bridge._translate", side_effect=[qco, f"module {{ {kernel} {helper} }}"]
    ) as translator:
        _compiler_pass().apply(ctx, module)
    imported = translator.call_args_list[0].args[0]
    assert 'sym_name = "shared"' in imported
    assert 'sym_name = "rule"' not in imported
    assert original_rule in module.ops
    assert original_rule.regions[0] is original_body
    module.verify()


@pytest.mark.parametrize("pipeline", ["sccp", "symbol-dce"])
def test_runtime_caller_of_shared_helper(pipeline: str) -> None:
    """Keep unknown arguments in a device rule even when the QNode's input is constant."""
    ctx = Context()
    for dialect in (Builtin, Func, arith.Arith):
        ctx.load_dialect(dialect)
    source = """
        module {
          func.func @circuit() -> i64 attributes {quantum.node} {
            %n = arith.constant 3 : i64
            %r = func.call @twice(%n) : (i64) -> i64
            return %r : i64
          }
          func.func private @rule(%x: i64) -> i64 attributes {target_gate = "X"} {
            %r = func.call @twice(%x) : (i64) -> i64
            return %r : i64
          }
          func.func private @twice(%x: i64) -> i64 {
            %r = arith.addi %x, %x : i64
            return %r : i64
          }
        }
    """
    module = Parser(ctx, source).parse_module()
    _compiler_pass(pipeline).apply(ctx, module)
    module.verify()
    interpreter = Interpreter(module)
    interpreter.register_implementations(ArithFunctions())
    interpreter.register_implementations(FuncFunctions())
    assert interpreter.call_op("circuit", ()) == (6,)
    assert interpreter.call_op("rule", (7,)) == (14,)


@pytest.mark.parametrize("second_matrix", ["same", "different", "dynamic", "other-caller", "indirect"])
def test_unitary_must_be_constant_at_every_launch(second_matrix: str) -> None:
    """Keep distinct or dynamic launch operands and the original payload intact."""
    ctx = Context()
    for dialect in (Builtin, Func, arith.Arith, Catalyst, Quantum):
        ctx.load_dialect(dialect)
    matrix_type = "tensor<2x2xcomplex<f64>>"
    operand = {"different": "%b", "dynamic": "%input"}.get(second_matrix, "%a")
    recursive = f"func.call @circuit(%input, %q) : ({matrix_type}, !quantum.bit) -> ()"
    indirect = "attributes {test.ref = {targets = [@inner::@circuit]}}" if second_matrix == "indirect" else ""
    source = f"""
    builtin.module {{
      func.func @entry(%input: {matrix_type}, %q: !quantum.bit) {indirect} {{
        %a = arith.constant dense<[[(1.0,0.0),(0.0,0.0)],[(0.0,0.0),(1.0,0.0)]]> : {matrix_type}
        %b = arith.constant dense<[[(0.0,0.0),(1.0,0.0)],[(1.0,0.0),(0.0,0.0)]]> : {matrix_type}
        catalyst.launch_kernel @inner::@circuit(%a, %q) : ({matrix_type}, !quantum.bit) -> ()
        catalyst.launch_kernel @inner::@circuit({operand}, %q) : ({matrix_type}, !quantum.bit) -> ()
        func.return
      }}
      builtin.module @inner {{
        func.func @circuit(%input: {matrix_type}, %q: !quantum.bit) attributes {{quantum.node}} {{
          %out = quantum.unitary(%input : {matrix_type}) %q : !quantum.bit
          {recursive if second_matrix == "other-caller" else ""}
          func.return
        }}
      }}
    }}
    """
    host = Parser(ctx, source).parse_module()
    payload = host.body.block.last_op
    assert isinstance(payload, ModuleOp)
    with (
        patch("mqt.core.plugins.catalyst._bridge._translate", side_effect=CompileError("end probe")) as translator,
        pytest.raises(CompileError, match="end probe"),
    ):
        _compiler_pass().apply(ctx, payload)

    original_gate = next(op for op in payload.walk() if isinstance(op, QubitUnitaryOp))
    assert isinstance(original_gate.matrix, BlockArgument)
    captured = Parser(ctx, translator.call_args.args[0]).parse_module()
    gate = next(op for op in captured.walk() if isinstance(op, QubitUnitaryOp))
    if second_matrix == "same":
        assert isinstance(gate.matrix.owner, arith.ConstantOp)
    else:
        assert isinstance(gate.matrix, BlockArgument)
    captured.verify()
