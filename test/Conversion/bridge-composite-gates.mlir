// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --catalyst-to-qco %s | FileCheck %s
// RUN: mqt-catalyst-opt --allow-unregistered-dialect --pass-pipeline='builtin.module(catalyst-to-qco,qco-to-catalyst)' %s | FileCheck %s --check-prefix=RETURN

// The device exposes PauliRot and MultiRZ directly. This checks translation
// even on devices where Catalyst does not first decompose these operations.
module {
  func.func @gates(%theta: f64) attributes {quantum.node} {
    %false = arith.constant false
    %matrix = arith.constant dense<[[ (1.0,0.0), (0.0,0.0) ], [ (0.0,0.0), (0.0,1.0) ]]> : tensor<2x2xcomplex<f64>>
    %r = "quantum.alloc"() <{nqubits_attr = 3 : i64}> : () -> !quantum.reg
    %a = "quantum.extract"(%r) <{idx_attr = 2 : i64}> : (!quantum.reg) -> !quantum.bit
    %b = "quantum.extract"(%r) <{idx_attr = 1 : i64}> : (!quantum.reg) -> !quantum.bit
    %c = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %aa,%bb,%cc = "quantum.paulirot"(%theta,%a,%b,%c,%false) <{pauli_product = ["X","Y"], operandSegmentSizes = array<i32: 1, 2, 1, 1>, resultSegmentSizes = array<i32: 2, 1>}> : (f64,!quantum.bit,!quantum.bit,!quantum.bit,i1) -> (!quantum.bit,!quantum.bit,!quantum.bit)
    %aaa,%bbb = "quantum.multirz"(%theta,%aa,%bb) <{operandSegmentSizes = array<i32: 1, 2, 0, 0>, resultSegmentSizes = array<i32: 2, 0>}> : (f64,!quantum.bit,!quantum.bit) -> (!quantum.bit,!quantum.bit)
    %u = "quantum.unitary"(%matrix,%cc) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (tensor<2x2xcomplex<f64>>,!quantum.bit) -> !quantum.bit
    %rot = "quantum.custom"(%theta,%theta,%theta,%u) <{gate_name = "Rot", operandSegmentSizes = array<i32: 3, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (f64,f64,f64,!quantum.bit) -> !quantum.bit
    "quantum.gphase"(%theta) <{operandSegmentSizes = array<i32: 1, 0, 0>}> : (f64) -> ()
    %xy0,%xy1 = "quantum.custom"(%theta,%aaa,%bbb) <{gate_name = "IsingXY", operandSegmentSizes = array<i32: 1, 2, 0, 0>, resultSegmentSizes = array<i32: 2, 0>}> : (f64,!quantum.bit,!quantum.bit) -> (!quantum.bit,!quantum.bit)
    %r1 = "quantum.insert"(%r,%xy0) <{idx_attr = 2 : i64}> : (!quantum.reg,!quantum.bit) -> !quantum.reg
    %r2 = "quantum.insert"(%r1,%xy1) <{idx_attr = 1 : i64}> : (!quantum.reg,!quantum.bit) -> !quantum.reg
    %r3 = "quantum.insert"(%r2,%rot) <{idx_attr = 0 : i64}> : (!quantum.reg,!quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%r3) : (!quantum.reg) -> ()
    return
  }
}

// CHECK: func.func @gates(%[[THETA:[[:alnum:]_]+]]: f64)
// CHECK: qco.h
// CHECK: qco.sdg
// CHECK: qco.h
// CHECK: qco.ctrl
// CHECK: qco.x
// CHECK: qco.ctrl
// CHECK: qco.rz
// CHECK: qco.h
// CHECK: qco.s
// CHECK: qco.ctrl
// CHECK: qco.rz
// CHECK: qco.ctrl
// CHECK: qco.unitary
// CHECK: qco.rz
// CHECK: qco.ry
// CHECK: qco.rz
// CHECK: %[[NEG:[[:alnum:]_]+]] = arith.negf %[[THETA]]
// CHECK: qco.gphase{{.*}}%[[NEG]]
// CHECK: qco.xx_plus_yy
// RETURN: "quantum.custom"({{.*}}) <{gate_name = "IsingXY", operandSegmentSizes = array<i32: 1, 2, 0, 0>
