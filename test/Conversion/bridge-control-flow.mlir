// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco)' %s | FileCheck %s

// The runtime-selected register slot must remain the same through a switch
// inside a counted loop and through both regions of a while loop.
// CHECK: %[[INDEX:.*]] = arith.index_cast
// CHECK: scf.for
// CHECK: qco.index_switch
// CHECK: qtensor.extract {{.*}}[%[[INDEX]]]
// CHECK: qco.x
// CHECK: qtensor.insert {{.*}}[%[[INDEX]]]
// CHECK: scf.while
// CHECK: scf.condition
// CHECK: qtensor.extract {{.*}}[%[[INDEX]]]
// CHECK: qco.h
// CHECK: qtensor.insert {{.*}}[%[[INDEX]]]
// CHECK: scf.yield
// CHECK: qtensor.dealloc
// CHECK: return

module {
  func.func @loop(%flag: i1, %case: index, %n: index, %wire: i64) attributes {quantum.node} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %false = arith.constant false
    %r = "quantum.alloc"() <{nqubits_attr = 2 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r, %wire) : (!quantum.reg, i64) -> !quantum.bit
    %q1 = scf.for %i = %c0 to %n step %c1 iter_args(%arg = %q) -> (!quantum.bit) {
      %a = scf.index_switch %case -> !quantum.bit
      case 0 {
        %b = "quantum.custom"(%arg) <{gate_name = "PauliX", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
        scf.yield %b : !quantum.bit
      }
      default {
        scf.yield %arg : !quantum.bit
      }
      scf.yield %a : !quantum.bit
    }
    %unused, %q2 = scf.while (%test = %flag, %arg = %q1) : (i1, !quantum.bit) -> (i1, !quantum.bit) {
      scf.condition(%test) %test, %arg : i1, !quantum.bit
    } do {
    ^bb0(%test: i1, %arg: !quantum.bit):
      %a = "quantum.custom"(%arg) <{gate_name = "Hadamard", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
      scf.yield %false, %a : i1, !quantum.bit
    }
    %r2 = "quantum.insert"(%r, %wire, %q2) : (!quantum.reg, i64, !quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%r2) : (!quantum.reg) -> ()
    return
  }
}
