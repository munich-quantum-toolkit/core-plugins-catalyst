// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --split-input-file --qco-to-catalyst --allow-unregistered-dialect --mlir-print-op-generic %s | FileCheck %s --check-prefixes=CHECK,MODIFIER
// RUN: mqt-catalyst-opt --split-input-file --allow-unregistered-dialect --mlir-print-op-generic --pass-pipeline='builtin.module(qco-to-catalyst,catalyst-to-qco,qco-to-catalyst)' %s | FileCheck %s --check-prefixes=CHECK,MODIFIER

// The optimized circuit still returns the state of both qubits. QTensor
// threads the remaining register through extraction; Catalyst borrows it.
module @module_circuit {
  func.func private @readout(tensor<2x!qco.qubit>) -> (!quantum.obs, tensor<2x!qco.qubit>)
      attributes {catalyst.bridge_observable = "quantum.compbasis",
                  catalyst.bridge_properties = {operandSegmentSizes = array<i32: 0, 1>}}
  func.func @circuit() -> tensor<4xcomplex<f64>> attributes {mqt.entry_point, quantum.node} {
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %reg = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
    %rest, %q = qtensor.extract %reg[%c1] : tensor<2x!qco.qubit>
    %x = qco.x %q : !qco.qubit
    %whole = qtensor.insert %x into %rest[%c1] : tensor<2x!qco.qubit>
    %obs, %borrowed = func.call @readout(%whole) {catalyst.bridge_attributes = {test.label = "wires"}} : (tensor<2x!qco.qubit>) -> (!quantum.obs, tensor<2x!qco.qubit>)
    %state = "quantum.state"(%obs) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (!quantum.obs) -> tensor<4xcomplex<f64>>
    qtensor.dealloc %borrowed : tensor<2x!qco.qubit>
    return %state : tensor<4xcomplex<f64>>
  }
}

// CHECK: %[[REG:[a-zA-Z0-9_]+]] = "quantum.alloc"() <{nqubits_attr = 2 : i64}>
// CHECK: %[[BIT:[a-zA-Z0-9_]+]] = "quantum.extract"(%[[REG]]) <{idx_attr = 1 : i64}>
// CHECK: %[[X:[a-zA-Z0-9_]+]] = "quantum.custom"(%[[BIT]]) <{gate_name = "PauliX"
// CHECK: %[[WHOLE:[a-zA-Z0-9_]+]] = "quantum.insert"(%[[REG]], %[[X]]) <{idx_attr = 1 : i64}>
// CHECK: %[[OBS:[a-zA-Z0-9_]+]] = "quantum.compbasis"(%[[WHOLE]]) <{operandSegmentSizes = array<i32: 0, 1>}> {test.label = "wires"}
// CHECK: %[[STATE:[a-zA-Z0-9_]+]] = "quantum.state"(%[[OBS]])
// CHECK: "quantum.dealloc"(%[[WHOLE]])
// CHECK: "func.return"(%[[STATE]])

// -----

// A multi-gate controlled inverse Rot must survive consecutive transforms.
// The angles are dynamic, and the inverse executes in reverse gate order.
module {
  func.func @controlled_rot(%phi: f64, %theta: f64, %omega: f64) attributes {mqt.entry_point, quantum.node} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %r = qtensor.alloc(%c2) : tensor<2x!qco.qubit>
    %rr, %a = qtensor.extract %r[%c0] : tensor<2x!qco.qubit>
    %rrr, %b = qtensor.extract %rr[%c1] : tensor<2x!qco.qubit>
    %ctrl, %target = qco.ctrl(%a) targets (%t = %b) {
      %i = qco.inv(%arg = %t) {
        %first = qco.rz(%phi) %arg : !qco.qubit
        %mid = qco.ry(%theta) %first : !qco.qubit
        %last = qco.rz(%omega) %mid : !qco.qubit
        qco.yield %last : !qco.qubit
      } : {!qco.qubit} -> {!qco.qubit}
      qco.yield %i : !qco.qubit
    } : ({!qco.qubit}, {!qco.qubit})
    %high, %low = qco.dcx %target, %ctrl : !qco.qubit, !qco.qubit
    %s = qtensor.insert %low into %rrr[%c0] : tensor<2x!qco.qubit>
    %ss = qtensor.insert %high into %s[%c1] : tensor<2x!qco.qubit>
    qtensor.dealloc %ss : tensor<2x!qco.qubit>
    return
  }
}

// MODIFIER: %[[CTRL:[[:alnum:]_]+]] = "quantum.extract"({{.*}}) <{idx_attr = 0 : i64}>
// MODIFIER: %[[T:[[:alnum:]_]+]] = "quantum.extract"({{.*}}) <{idx_attr = 1 : i64}>
// MODIFIER: %[[LAST:[[:alnum:]_]+]]:2 = "quantum.custom"(%arg2, %[[T]], %[[CTRL]], {{.*}}) <{adjoint, gate_name = "RZ", operandSegmentSizes = array<i32: 1, 1, 1, 1>
// MODIFIER: %[[MID:[[:alnum:]_]+]]:2 = "quantum.custom"(%arg1, %[[LAST]]#0, %[[LAST]]#1, {{.*}}) <{adjoint, gate_name = "RY"
// MODIFIER: %[[FIRST:[[:alnum:]_]+]]:2 = "quantum.custom"(%arg0, %[[MID]]#0, %[[MID]]#1, {{.*}}) <{adjoint, gate_name = "RZ"
// DCX is CNOT(high, low) followed by CNOT(low, high). Check all 16 matrix
// entries and the target order, with the high wire in register slot 1.
// MODIFIER: %[[MATRIX:[[:alnum:]_]+]] = "arith.constant"() <{value = dense<
// MODIFIER-SAME: {{\[\[}}[[ONE:\(1\.000000e\+00,0\.000000e\+00\)]], [[ZERO:\(0\.000000e\+00,0\.000000e\+00\)]], [[ZERO]], [[ZERO]]],
// MODIFIER-SAME: {{\[}}[[ZERO]], [[ZERO]], [[ONE]], [[ZERO]]],
// MODIFIER-SAME: {{\[}}[[ZERO]], [[ZERO]], [[ZERO]], [[ONE]]],
// MODIFIER-SAME: {{\[}}[[ZERO]], [[ONE]], [[ZERO]], [[ZERO]]]]> : tensor<4x4xcomplex<f64>>
// MODIFIER: %[[DCX:[[:alnum:]_]+]]:2 = "quantum.unitary"(%[[MATRIX]], %[[FIRST]]#0, %[[FIRST]]#1)
// MODIFIER: "quantum.insert"({{.*}}, %[[DCX]]#1) <{idx_attr = 0 : i64}>
// MODIFIER: "quantum.insert"({{.*}}, %[[DCX]]#0) <{idx_attr = 1 : i64}>
