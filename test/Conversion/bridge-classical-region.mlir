// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco{pure-circuit=true})' %s | FileCheck %s

// CHECK: "stablehlo.reduce"
// CHECK-SAME: dimensions = array<i64: 0>
// CHECK: ^bb0(%[[A:.*]]: tensor<f64>, %[[B:.*]]: tensor<f64>):
// CHECK: %[[SUM:.*]] = "stablehlo.add"(%[[A]], %[[B]])
// CHECK: "stablehlo.return"(%[[SUM]])
// CHECK: %[[ANGLE:.*]] = tensor.extract
// CHECK: qco.ry(%[[ANGLE]])
// CHECK-NOT: stablehlo.cosine
// CHECK: return
module {
  func.func @reduce_angle(%x: tensor<2xf64>) -> tensor<2xf64> attributes {quantum.node} {
    %zero = "stablehlo.constant"() <{value = dense<0.0> : tensor<f64>}> : () -> tensor<f64>
    %sum = "stablehlo.reduce"(%x, %zero) <{dimensions = array<i64: 0>}> ({
    ^bb0(%a: tensor<f64>, %b: tensor<f64>):
      %s = "stablehlo.add"(%a, %b) : (tensor<f64>, tensor<f64>) -> tensor<f64>
      "stablehlo.return"(%s) : (tensor<f64>) -> ()
    }) : (tensor<2xf64>, tensor<f64>) -> tensor<f64>
    %angle = tensor.extract %sum[] : tensor<f64>
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %next = "quantum.custom"(%angle, %q) <{gate_name = "RY", operandSegmentSizes = array<i32: 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (f64, !quantum.bit) -> !quantum.bit
    %done = "quantum.insert"(%r, %next) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
    %obs = "quantum.compbasis"(%done) <{operandSegmentSizes = array<i32: 0, 1>}> : (!quantum.reg) -> !quantum.obs
    %p = "quantum.probs"(%obs) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (!quantum.obs) -> tensor<2xf64>
    %result = "stablehlo.cosine"(%p) : (tensor<2xf64>) -> tensor<2xf64>
    "quantum.dealloc"(%done) : (!quantum.reg) -> ()
    return %result : tensor<2xf64>
  }
}
