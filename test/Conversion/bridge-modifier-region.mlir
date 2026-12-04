// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco)' %s | FileCheck %s
// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco,qco-to-catalyst,catalyst-to-qco)' %s | FileCheck %s --check-prefix=AGAIN

// An open control surrounds RX(sin(theta)) followed by the inverse of S, T. The adjoint
// takes a register and discovers its target through a region-local extract.
// CHECK-LABEL: func.func @nested
// CHECK: %[[SINE:.*]] = "stablehlo.sine"
// CHECK: %[[ANGLE:.*]] = tensor.extract %[[SINE]]
// CHECK: qco.x
// CHECK: qco.ctrl
// CHECK: qco.rx(%[[ANGLE]])
// CHECK: qco.ctrl
// CHECK: qco.inv
// CHECK: qco.t
// CHECK: qco.ctrl
// CHECK: qco.inv
// CHECK: qco.s
// CHECK: qco.x
// AGAIN-LABEL: func.func @nested
// AGAIN: qco.ctrl
module {
  func.func @nested(%theta: tensor<f64>) attributes {quantum.node} {
    %false = arith.constant false
    %controlReg = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %targetReg = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %control = "quantum.extract"(%controlReg) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %c, %r = "quantum.ctrl"(%control, %false, %targetReg) <{operandSegmentSizes = array<i32: 1, 1, 0, 1>, resultSegmentSizes = array<i32: 1, 0, 1>}> ({
    ^bb0(%reg: !quantum.reg):
      %q = "quantum.extract"(%reg) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
      %sin = "stablehlo.sine"(%theta) : (tensor<f64>) -> tensor<f64>
      %angle = tensor.extract %sin[] : tensor<f64>
      %h = "quantum.custom"(%angle, %q) <{gate_name = "RX", operandSegmentSizes = array<i32: 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (f64, !quantum.bit) -> !quantum.bit
      %a = "quantum.insert"(%reg, %h) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
      %b = "quantum.adjoint"(%a) ({
      ^bb0(%inner: !quantum.reg):
        %bit = "quantum.extract"(%inner) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
        %s = "quantum.custom"(%bit) <{gate_name = "S", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
        %t = "quantum.custom"(%s) <{gate_name = "T", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
        %out = "quantum.insert"(%inner, %t) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
        "quantum.yield"(%out) : (!quantum.reg) -> ()
      }) : (!quantum.reg) -> !quantum.reg
      "quantum.yield"(%b) : (!quantum.reg) -> ()
    }) : (!quantum.bit, i1, !quantum.reg) -> (!quantum.bit, !quantum.reg)
    %r0 = "quantum.insert"(%controlReg, %c) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%r) : (!quantum.reg) -> ()
    "quantum.dealloc"(%r0) : (!quantum.reg) -> ()
    return
  }
}
