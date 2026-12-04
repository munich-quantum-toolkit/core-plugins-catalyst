# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# SPDX-License-Identifier: MIT

"""Numerical gate and modifier contracts for the Catalyst backend."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pennylane2 as qp
import pytest

from mqt.core.plugins.catalyst import mqt_pipeline

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("gate", "args", "targets"),
    [
        (qp.X, (), [2]),
        (qp.Y, (), [2]),
        (qp.Z, (), [2]),
        (qp.Hadamard, (), [2]),
        (qp.S, (), [2]),
        (qp.T, (), [2]),
        (qp.RX, (0.32,), [2]),
        (qp.RY, (0.22,), [2]),
        (qp.RZ, (-0.38,), [2]),
        (qp.PhaseShift, (0.61,), [2]),
        (qp.IsingXY, (-0.73,), [2, 1]),
        (qp.SWAP, (), [2, 1]),
        (qp.Rot, (0.42, 0.16, -0.75), [2]),
        (qp.CRot, (-0.62, 0.49, 0.27), [1, 2]),
        (qp.MultiRZ, (0.36,), [2, 1]),
        (qp.PauliRot, (-0.77, "XY"), [2, 1]),
        (qp.PauliRot, (0.63, "II"), [2, 1]),
        (qp.QubitUnitary, (np.diag([1, 1j, -1, -1j]),), [2, 1]),
        (qp.QubitUnitary, (np.array([[0, 1], [1, 0]], dtype=np.float64),), [2]),
        (qp.QubitUnitary, (np.array([[0, 1j], [1, 0]], dtype=np.complex64),), [2]),
        (qp.QubitUnitary, (np.array([[0, -1], [1, 0]], dtype=np.int64),), [2]),
        (qp.Toffoli, (), [3, 1, 2]),
    ],
    ids=lambda x: getattr(x, "__name__", None),
)
def test_controlled_adjoint(gate: Callable, args: tuple, targets: list[int]) -> None:
    """Check matrix order, phase and control polarity on an asymmetric superposition."""

    @qp.qnode(qp.device("lightning.qubit", wires=4))
    def circuit() -> qp.measurements.StateMP:
        for wire in range(4):
            qp.RY(0.31 + wire * 0.26, wires=wire)
            qp.RZ(wire * 0.19, wires=wire)
        qp.ctrl(qp.adjoint(gate(*args, wires=targets)), control=0, control_values=[False])
        return qp.state()

    reference = circuit()
    # Lightning natively supports this controlled adjoint. Catalyst dev164's
    # distributed multiwire rules contain a complex literal its Python reader rejects.
    options = (
        {"collect_decomp_rules": False, "skip_preprocess": True} if gate is qp.QubitUnitary and len(targets) > 1 else {}
    )
    actual = qp.qjit(mqt_pipeline()(circuit), **options)()
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-10)
