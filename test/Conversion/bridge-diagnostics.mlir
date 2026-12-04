// Copyright (c) 2026 Chair for Design Automation, TUM
// Copyright (c) 2026 Munich Quantum Software Company GmbH
// SPDX-License-Identifier: MIT

// RUN: mqt-catalyst-opt --allow-unregistered-dialect --split-input-file --verify-diagnostics --pass-pipeline='builtin.module(catalyst-to-qco{pure-circuit=true})' %s

module {
  func.func @runtime_matrix(%input: tensor<2x2xf64>) attributes {quantum.node} {
    %matrix = "stablehlo.convert"(%input) : (tensor<2x2xf64>) -> tensor<2x2xcomplex<f64>>
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    // expected-error @+1 {{requires a constant unitary matrix}}
    %out = "quantum.unitary"(%matrix, %q) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (tensor<2x2xcomplex<f64>>, !quantum.bit) -> !quantum.bit
    return
  }
}

// -----

module {
  func.func @postselection() attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    // expected-error @+1 {{expected a single mid-circuit measurement without postselection}}
    %m, %next = "quantum.measure"(%q) <{postselect = 1 : i32}> : (!quantum.bit) -> (i1, !quantum.bit)
    return
  }
}

// -----

module {
  func.func @before_catalyst_lowering() attributes {quantum.node} {
    // expected-error @+1 {{expected Catalyst Quantum IR after QRef lowering}}
    %r = "qref.alloc"() {nqubits_attr = 1 : i64} : () -> !qref.reg<1>
    return
  }
}

// -----

module {
  func.func @released_register() attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    "quantum.dealloc"(%r) : (!quantum.reg) -> ()
    // expected-error @+1 {{uses a released quantum register}}
    %m, %next = "quantum.measure"(%q) : (!quantum.bit) -> (i1, !quantum.bit)
    return
  }
}

// -----

module {
  func.func @different_slots(%i: i64, %j: i64) attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 2 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r, %i) : (!quantum.reg, i64) -> !quantum.bit
    %x = "quantum.custom"(%q) <{gate_name = "PauliX", operandSegmentSizes = array<i32: 0, 1, 0, 0>, resultSegmentSizes = array<i32: 1, 0>}> : (!quantum.bit) -> !quantum.bit
    // expected-error @+1 {{cannot prove restoration to the original register slot}}
    %final = "quantum.insert"(%r, %j, %x) : (!quantum.reg, i64, !quantum.bit) -> !quantum.reg
    "quantum.dealloc"(%final) : (!quantum.reg) -> ()
    return
  }
}

// -----

module {
  func.func @hidden_effect() attributes {quantum.node} {
    // expected-error @+1 {{cannot preserve a foreign region containing quantum operations}}
    "foreign.classical"() ({
      %reg = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
      "quantum.dealloc"(%reg) : (!quantum.reg) -> ()
      "foreign.return"() : () -> ()
    }) : () -> ()
    return
  }
}

// -----

module {
  func.func @measurement_in_adjoint() attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    %v = "quantum.adjoint"(%q) ({
    ^bb0(%arg: !quantum.bit):
      // expected-error @+1 {{expected a unitary gate, register access, or pure classical operation in modifier region}}
      %bit, %next = "quantum.measure"(%arg) : (!quantum.bit) -> (i1, !quantum.bit)
      "quantum.yield"(%next) : (!quantum.bit) -> ()
    }) : (!quantum.bit) -> !quantum.bit
    "quantum.dealloc"(%r) : (!quantum.reg) -> ()
    return
  }
}

// -----

module {
  func.func @different_registers() attributes {quantum.node} {
    %a = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %b = "quantum.alloc"() <{nqubits_attr = 1 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%a) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    // expected-error @+1 {{must restore a qubit to its original register}}
    %r = "quantum.insert"(%b, %q) <{idx_attr = 0 : i64}> : (!quantum.reg, !quantum.bit) -> !quantum.reg
    return
  }
}

// -----

module {
  func.func @unknown_slot(%i: i64) attributes {quantum.node} {
    %r = "quantum.alloc"() <{nqubits_attr = 2 : i64}> : () -> !quantum.reg
    %q = "quantum.extract"(%r) <{idx_attr = 0 : i64}> : (!quantum.reg) -> !quantum.bit
    // expected-error @+1 {{cannot prove restoration to the original register slot}}
    %out = "quantum.insert"(%r, %i, %q) : (!quantum.reg, i64, !quantum.bit) -> !quantum.reg
    return
  }
}

// -----

module {
  func.func @side_effect_in_adjoint() attributes {quantum.node} {
    "quantum.adjoint"() ({
      // expected-error @+1 {{expected a unitary gate, register access, or pure classical operation in modifier region}}
      "stablehlo.custom_call"() <{call_target_name = "callback", has_side_effect = true}> : () -> ()
      "quantum.yield"() : () -> ()
    }) : () -> ()
    return
  }
}
