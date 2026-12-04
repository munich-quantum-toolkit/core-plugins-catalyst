// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco{pure-circuit=true})' %s | FileCheck %s --check-prefix=IMPORT
// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco)' %s | FileCheck %s --check-prefix=TRANSFORM

// The second qubit participates only in state readout.
// IMPORT: func.func @circuit()
// IMPORT-SAME: mqt.entry_point
// IMPORT: qco.h
// IMPORT: qco.h
// IMPORT-NOT: quantum.
// IMPORT: return
// TRANSFORM: func.func @circuit() -> tensor<4xcomplex<f64>>
// TRANSFORM: "quantum.device"
// TRANSFORM-SAME: device_name = "LightningSimulator"
// TRANSFORM: qco.h
// TRANSFORM: qco.h
// TRANSFORM: %[[CALL:[a-zA-Z0-9_]+]]:2 = {{(func\.)?}}call @[[OBS_FN:[a-zA-Z0-9_]+]]({{.*}}) {catalyst.bridge_attributes = {test.label = "wires"}} : (tensor<2x!qco.qubit>) -> (!quantum.obs, tensor<2x!qco.qubit>)
// TRANSFORM: "quantum.state"(%[[CALL]]#0)
// TRANSFORM: qtensor.dealloc %[[CALL]]#1
// TRANSFORM: func.func private @[[OBS_FN]]
// TRANSFORM-SAME: catalyst.bridge_observable = "quantum.compbasis"

module @module_circuit {
  func.func public @circuit() -> tensor<4xcomplex<f64>> attributes {quantum.node} {
    %c0 = arith.constant 0 : i64
    "quantum.device"(%c0) <{device_name = "LightningSimulator", kwargs = "{}", lib = "lightning.qubit"}> : (i64) -> ()
    %reg = "quantum.alloc"() <{nqubits_attr = 2 : i64}> : () -> !quantum.reg
    %q0 = "quantum.extract"(%reg, %c0) : (!quantum.reg, i64) -> !quantum.bit
    %h = "quantum.custom"(%q0) <{gate_name = "Hadamard", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
    %hh = "quantum.custom"(%h) <{gate_name = "Hadamard", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
    %final = "quantum.insert"(%reg, %hh) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
    %obs = "quantum.compbasis"(%final) <{operandSegmentSizes = array<i32: 0, 1>}> {test.label = "wires"} : (!quantum.reg) -> !quantum.obs
    %state = "quantum.state"(%obs) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (!quantum.obs) -> tensor<4xcomplex<f64>>
    "quantum.dealloc"(%final) : (!quantum.reg) -> ()
    "quantum.device_release"() : () -> ()
    return %state : tensor<4xcomplex<f64>>
  }
}
