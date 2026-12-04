// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco,qco-to-catalyst)' %s | FileCheck %s

// The untouched caller retains the original helper. The QNode calls a private
// specialization with the same Catalyst ABI after returning from QCO.
// CHECK-LABEL: func.func @read(%{{.*}}: !quantum.bit) -> (!quantum.bit, i1)
// CHECK: "quantum.measure"
// CHECK-LABEL: func.func @other(
// CHECK: "stablehlo.reduce"
// CHECK: call @read({{.*}}) : (!quantum.bit) -> (!quantum.bit, i1)
// CHECK-LABEL: func.func @circuit(
// CHECK: call @[[SPECIAL:read_[[:digit:]]+]]({{.*}}) : (!quantum.bit) -> (!quantum.bit, i1)
// CHECK: func.func private @[[SPECIAL]](%{{.*}}: !quantum.bit) -> (!quantum.bit, i1)
// CHECK: "quantum.measure"

module {
  func.func @read(%q: !quantum.bit) -> (!quantum.bit, i1) {
    %b, %next = "quantum.measure"(%q) : (!quantum.bit) -> (i1, !quantum.bit)
    return %next, %b : !quantum.bit, i1
  }
  func.func @other(%q: !quantum.bit) -> (!quantum.bit, i1) {
    %x = arith.constant dense<0.0> : tensor<2xf64>
    %init = arith.constant dense<0.0> : tensor<f64>
    %sum = "stablehlo.reduce"(%x, %init) ({
    ^bb0(%a: tensor<f64>, %b: tensor<f64>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f64>, tensor<f64>) -> tensor<f64>
      "stablehlo.return"(%s) : (tensor<f64>) -> ()
    }) {dimensions = array<i64: 0>} : (tensor<2xf64>, tensor<f64>) -> tensor<f64>
    %next, %b = func.call @read(%q) : (!quantum.bit) -> (!quantum.bit, i1)
    return %next, %b : !quantum.bit, i1
  }
  func.func @circuit() -> i1 attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %next, %b = func.call @read(%q) : (!quantum.bit) -> (!quantum.bit, i1)
    %s = "quantum.insert"(%r, %next) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%s) : (!quantum.reg) -> ()
    return %b : i1
  }
}
