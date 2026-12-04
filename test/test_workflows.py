# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Exercise the installed translator through PennyLane 2, Catalyst, and MQT Core."""

from __future__ import annotations

from math import cos, sin
from typing import TYPE_CHECKING, cast

import numpy as np
import pennylane2 as qp
import pytest
from catalyst.passes import cancel_inverses
from catalyst.python_interface import Compiler
from catalyst.utils.exceptions import CompileError
from mqt.core.mlir import QCOProgram

from mqt.core.plugins.catalyst import mqt_pipeline, to_qco

if TYPE_CHECKING:
    from pennylane2.core.operator import Operator

# PennyLane 2 registers its Operator2 gates as virtual subclasses of Operator.
_PauliZ = cast("type[Operator]", qp.Z)


def test_state_import_and_optimization() -> None:
    """Run a parameterized pure import through Core and execute its Catalyst round trip."""

    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(angle: float) -> qp.measurements.StateMP:
        qp.Hadamard(0)
        qp.Hadamard(0)
        qp.RY(angle, wires=1)
        return qp.state()

    program = to_qco(circuit, 0.3)
    assert isinstance(program, QCOProgram)
    assert program.gate_counts() == {"h": 2, "ry": 1}
    assert "quantum.state" not in program.ir
    assert "unrealized_conversion_cast" not in program.ir
    program.run_pass_pipeline("mqt-qco-default")
    assert program.to_qc().gate_counts() == {"ry": 1}

    reference = qp.qjit(circuit)
    optimized = qp.qjit(mqt_pipeline()(circuit))
    for angle in (0.3, -1.1):
        state = optimized(angle)
        np.testing.assert_allclose(state, reference(angle), rtol=0, atol=1e-10)
        np.testing.assert_allclose(state, [cos(angle / 2), sin(angle / 2), 0, 0], rtol=0, atol=1e-10)


def test_mqt_and_catalyst_pass_composition() -> None:
    """Distinguish identity, Core-only, and Core-then-Catalyst pipelines in the returned IR."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit() -> qp.measurements.StateMP:
        qp.Hadamard(0)
        qp.Hadamard(0)
        return qp.state()

    def hadamards_after(qnode: qp.QNode) -> int:
        lowered = qp.qjit(qnode, target="mlir", enable_aot_compilation=False, skip_preprocess=True)
        lowered.aot_compile()
        ir = str(Compiler.run(lowered.mlir_module))
        assert "quantum.state" in ir
        assert "qco." not in ir
        assert "qtensor." not in ir
        assert "unrealized_conversion_cast" not in ir
        return ir.count('"Hadamard"')

    identity = mqt_pipeline("canonicalize")(circuit)
    assert hadamards_after(identity) == 2
    assert hadamards_after(mqt_pipeline("simplify-quantum")(circuit)) == 0
    assert hadamards_after(cancel_inverses(identity)) == 0


def test_probability_wire_order() -> None:
    """Keep the original register width and requested bit order after removing idle qubits."""

    @qp.qnode(qp.device("lightning.qubit", wires=3))
    def circuit(angle: float) -> qp.measurements.ProbabilityMP:
        qp.X(0)
        qp.RY(angle, wires=2)
        return qp.probs(wires=[2, 1, 0])

    reference = qp.qjit(circuit)
    optimized = qp.qjit(mqt_pipeline()(circuit))
    for angle in (0.3, 1.4):
        probabilities = optimized(angle)
        expected = np.zeros(8)
        expected[[1, 5]] = [cos(angle / 2) ** 2, sin(angle / 2) ** 2]
        np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(probabilities, reference(angle), rtol=0, atol=1e-10)


# This computational-basis readout needs neither of the transforms Catalyst warns about.
@pytest.mark.filterwarnings(
    "ignore:The following device-preprocessing transforms are currently not supported:UserWarning:catalyst"
)
def test_core_ddsim_device() -> None:
    """Run transformed Catalyst IR through Core's wheel-provided QDMI device."""

    @qp.qnode(qp.device("mqt.ddsim.default", wires=3), shots=16)
    def circuit(selector: int) -> qp.measurements.ProbabilityMP:
        qp.Hadamard(0)
        qp.Hadamard(0)
        qp.X(0)
        qp.cond(selector > 0, qp.X)(2)
        return qp.probs(wires=[2, 0, 1])

    optimized = mqt_pipeline("simplify-quantum")(circuit)
    lowered = qp.qjit(optimized, target="mlir", enable_aot_compilation=False)
    lowered.aot_compile(0)
    assert '"Hadamard"' in lowered.mlir
    assert '"Hadamard"' not in str(Compiler.run(lowered.mlir_module))

    reference = qp.qjit(circuit)
    compiled = qp.qjit(optimized)
    for selector, outcome in ((0, 2), (1, 6)):
        expected = np.zeros(8)
        expected[outcome] = 1
        np.testing.assert_array_equal(reference(selector), expected)
        np.testing.assert_array_equal(compiled(selector), expected)


def test_finite_shot_result_order_and_shape() -> None:
    """Preserve both result components of counts and the shot and wire axes of samples."""

    @qp.qnode(qp.device("lightning.qubit", wires=3), shots=16)
    def circuit() -> tuple[qp.measurements.SampleMP, qp.measurements.CountsMP]:
        qp.X(0)
        return qp.sample(wires=[0, 2, 1]), qp.counts(wires=[1, 0], all_outcomes=True)

    samples, (keys, counts) = qp.qjit(mqt_pipeline()(circuit))()
    np.testing.assert_array_equal(samples, np.tile([1, 0, 0], (16, 1)))
    np.testing.assert_array_equal(keys, np.arange(4))
    np.testing.assert_array_equal(counts, [0, 16, 0, 0])


def test_variance() -> None:
    """Forward the terminal variance and its input state for each runtime parameter."""

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(angle: float) -> qp.measurements.VarianceMP:
        qp.RY(angle, wires=0)
        return qp.var(_PauliZ(0))

    compiled = qp.qjit(mqt_pipeline()(circuit))
    for angle in (0.25, 1.2):
        assert float(compiled(angle)) == pytest.approx(sin(angle) ** 2, abs=1e-10)


def test_measurement_feedback_and_host_control() -> None:
    """Keep the feedback bit and transform only the decorated QNode of the hybrid workflow."""
    device = qp.device("lightning.qubit", wires=2)

    @qp.qnode(device)
    def feedback(selector: int) -> qp.measurements.ExpectationMP:
        qp.cond(selector > 0, qp.X)(0)
        bit = qp.measure(0)
        qp.cond(bit, qp.X)(1)
        return qp.expval(_PauliZ(1))

    @qp.qnode(device)
    def untouched() -> qp.measurements.ExpectationMP:
        return qp.expval(_PauliZ(0))

    pure = to_qco(feedback, 0)
    assert pure.operation_counts().get("qco.measure") == 1
    assert "quantum.expval" not in pure.ir
    pure.run_pass_pipeline("mqt-qco-default")
    assert pure.to_qc().operation_counts().get("qc.measure") == 1

    optimized = mqt_pipeline()(feedback)

    @qp.qjit
    def workflow(selector: int) -> float:
        return 2.0 * optimized(selector) + untouched()

    reference = qp.qjit(feedback)
    for selector, expected in ((0, 3.0), (1, -1.0)):
        result = float(workflow(selector))
        assert result == pytest.approx(expected)
        assert result == pytest.approx(2.0 * float(reference(selector)) + 1.0)


def test_postselection_reports_a_compile_error() -> None:
    """Postselection cannot disappear while importing a mid-circuit measurement."""

    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit() -> qp.measurements.ExpectationMP:
        qp.Hadamard(0)
        bit = qp.measure(0, postselect=1)
        qp.cond(bit, qp.X)(1)
        return qp.expval(_PauliZ(1))

    with pytest.raises(CompileError, match=r"(?i)postselect"):
        to_qco(circuit)
