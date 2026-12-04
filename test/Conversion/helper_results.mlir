// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco,qco-to-catalyst)' --mlir-print-op-generic %s | FileCheck %s
// CHECK: %[[CALL:[0-9]+]]:3 = "func.call"({{.*}}) <{callee = @measure_second}>
// CHECK-SAME: -> (!quantum.bit, i1, !quantum.bit)
// CHECK: "quantum.insert"({{[^,]+}}, %[[CALL]]#2) <{idx_attr = 0 : i64}>
// CHECK: "quantum.insert"({{[^,]+}}, %[[CALL]]#0) <{idx_attr = 1 : i64}>
// CHECK: "func.return"(%[[CALL]]#1)
// CHECK: sym_name = "measure_second"
// CHECK-NOT: sym_visibility = "private"
// CHECK: ^bb0(%[[LEFT:[a-zA-Z0-9_]+]]: !quantum.bit, %[[RIGHT:[a-zA-Z0-9_]+]]: !quantum.bit):
// CHECK: %[[M:[0-9]+]]:2 = "quantum.measure"(%[[RIGHT]])
// CHECK: "func.return"(%[[M]]#1, %[[M]]#0, %[[LEFT]])

module {
  func.func @measure_second(%left: !quantum.bit, %right: !quantum.bit)
      -> (!quantum.bit, i1, !quantum.bit) {
    %bit, %updated = "quantum.measure"(%right) : (!quantum.bit) -> (i1, !quantum.bit)
    return %updated, %bit, %left : !quantum.bit, i1, !quantum.bit
  }
  func.func @circuit() -> i1 attributes {quantum.node} {
    %reg = "quantum.alloc"() <{nqubits_attr = 2 : i64}> : () -> !quantum.reg
    %left = "quantum.extract"(%reg) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %right = "quantum.extract"(%reg) <{idx_attr = 1 : i64}> : (!quantum.reg) -> !quantum.bit
    %right2, %bit, %left2 = func.call @measure_second(%left, %right)
        : (!quantum.bit, !quantum.bit) -> (!quantum.bit, i1, !quantum.bit)
    %reg1 = "quantum.insert"(%reg, %left2) <{idx_attr = 0 : i64}>
        : (!quantum.reg, !quantum.bit) -> !quantum.reg
    %reg2 = "quantum.insert"(%reg1, %right2) <{idx_attr = 1 : i64}>
        : (!quantum.reg, !quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%reg2) : (!quantum.reg) -> ()
    return %bit : i1
  }
}
