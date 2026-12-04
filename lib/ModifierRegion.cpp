/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mqt/catalyst/ModifierRegion.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCInterfaces.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/catalyst/GateImport.h"
#include "mqt/catalyst/Properties.h"

#include <algorithm>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringSwitch.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Matchers.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <numeric>

namespace mqt::catalyst {
using namespace mlir;

bool isPureParameterComputation(Operation& op) {
  if (op.getNumRegions() || op.getNumSuccessors()) {
    return false;
  }
  if (isPure(&op)) {
    return true;
  }
  // StableHLO is owned by Catalyst and is unregistered in this executable.
  // Its unary and binary elementwise arithmetic has NoMemoryEffect and is
  // speculatable with static shapes. Keep callback and token operations opaque.
  const auto staticTensor = [](Type type) {
    auto tensor = dyn_cast<RankedTensorType>(type);
    return tensor && tensor.hasStaticShape();
  };
  if (op.getName().getDialectNamespace() != "stablehlo" ||
      !llvm::all_of(op.getOperandTypes(), staticTensor) ||
      !llvm::all_of(op.getResultTypes(), staticTensor)) {
    return false;
  }
  return llvm::StringSwitch<bool>(op.getName().stripDialect())
      .Cases({"abs",     "add",     "atan2",       "cbrt",
              "ceil",    "complex", "constant",    "convert",
              "cosine",  "divide",  "exponential", "exponential_minus_one",
              "floor",   "imag",    "log",         "log_plus_one",
              "maximum", "minimum", "multiply",    "negate",
              "power",   "real",    "remainder",   "rsqrt",
              "sign",    "sine",    "sqrt",        "subtract",
              "tan",     "tanh"},
             true)
      .Default(false);
}

LogicalResult
lowerModifierRegion(Operation& op, OpBuilder& builder, IRMapping& values,
                    llvm::function_ref<LogicalResult(Operation&)> lower) {
  if (op.getNumRegions() != 1 || !llvm::hasSingleElement(op.getRegion(0)) ||
      op.getRegion(0).front().empty()) {
    return op.emitOpError("expected one nonempty modifier block");
  }
  auto& block = op.getRegion(0).front();
  const bool adjoint = op.getName().getStringRef() == "quantum.adjoint";
  unsigned controlCount = 0;
  if (!adjoint) {
    auto operands = getProperty<DenseI32ArrayAttr>(op, "operandSegmentSizes");
    auto results = getProperty<DenseI32ArrayAttr>(op, "resultSegmentSizes");
    if (!operands || operands.size() != 4 || !results || results.size() != 3 ||
        llvm::any_of(operands.asArrayRef(), [](int n) { return n < 0; }) ||
        std::accumulate(operands.asArrayRef().begin(),
                        operands.asArrayRef().end(),
                        int64_t{0}) != op.getNumOperands() ||
        operands[0] != operands[1] || operands[0] != results[0] ||
        operands[2] != results[1] || operands[3] != results[2]) {
      return op.emitOpError(
          "invalid control region operand or result segments");
    }
    if (operands[2] != 0) {
      return op.emitOpError(
          "control regions with explicit work qubits are unsupported");
    }
    controlCount = operands[0];
  }
  auto args = op.getOperands().drop_front(2 * controlCount);
  if (args.getTypes() != block.getArgumentTypes() ||
      args.size() + controlCount != op.getNumResults()) {
    return op.emitOpError(
        "modifier operands must match its block arguments and results");
  }
  SmallVector<Value> controls, openControls, wireResults;
  auto polarities = op.getOperands().slice(controlCount, controlCount);
  for (auto [input, polarity] :
       llvm::zip_equal(op.getOperands().take_front(controlCount), polarities)) {
    auto control = values.lookup(input);
    llvm::APInt value;
    if (!isa<qc::QubitType>(control.getType()) ||
        !matchPattern(values.lookup(polarity), m_ConstantInt(&value)) ||
        value.getBitWidth() != 1) {
      return op.emitOpError(
          "expected a qubit and constant i1 for every control");
    }
    controls.push_back(control);
    if (value.isZero()) {
      openControls.push_back(control);
    }
  }
  wireResults = controls;
  for (auto [arg, original] : llvm::zip_equal(block.getArguments(), args)) {
    auto value = values.lookup(original);
    auto type = dyn_cast<OpaqueType>(original.getType());
    if (!type || type.getDialectNamespace().getValue() != "quantum" ||
        (type.getTypeData() != "reg" && type.getTypeData() != "bit")) {
      return op.emitOpError("expected qubit or register block arguments");
    }
    values.map(arg, value);
    wireResults.push_back(value);
  }
  auto* yield = &block.back();
  if (yield->getName().getStringRef() != "quantum.yield" ||
      yield->getNumOperands() != args.size()) {
    return op.emitOpError("expected quantum.yield of all modifier arguments");
  }
  for (auto [i, result] : llvm::enumerate(op.getResults())) {
    if (result.getType() !=
        op.getOperand(i < controlCount ? i : i + controlCount).getType()) {
      return op.emitOpError(
          "modifier result types must match its wire operands");
    }
  }

  // Lower once in source order so that all gate parameters and register
  // extractions are available even when the unitary sequence is reversed.
  Block staged;
  {
    OpBuilder::InsertionGuard insertion(builder);
    builder.setInsertionPointToEnd(&staged);
    for (Operation& item : llvm::drop_end(block)) {
      auto name = item.getName().getStringRef();
      if (!(isCatalystGate(item) || name == "quantum.ctrl" ||
            name == "quantum.adjoint" || name == "quantum.extract" ||
            name == "quantum.insert" || isPureParameterComputation(item))) {
        return item.emitOpError("expected a unitary gate, register access, or "
                                "pure classical operation in modifier region");
      }
      if (failed(lower(item))) {
        return failure();
      }
    }
  }
  for (auto [value, original] : llvm::zip_equal(yield->getOperands(), args)) {
    if (values.lookupOrNull(value) != values.lookup(original)) {
      return yield->emitOpError(
          "modifier must return its original quantum resources in order");
    }
  }

  SmallVector<qc::UnitaryOpInterface> gates;
  for (Operation& item : llvm::make_early_inc_range(staged)) {
    if (auto gate = dyn_cast<qc::UnitaryOpInterface>(&item)) {
      gates.push_back(gate);
    } else {
      item.moveBefore(builder.getInsertionBlock(), builder.getInsertionPoint());
    }
  }
  if (adjoint) {
    std::reverse(gates.begin(), gates.end());
  }
  for (Value open : openControls) {
    qc::XOp::create(builder, op.getLoc(), open);
  }
  for (auto gate : gates) {
    auto qubits = gate.getQubits();
    qc::emitGateWithModifiers(builder, gate.getLoc(), controls, qubits, {},
                              adjoint, [&](ValueRange aliases) {
                                IRMapping wires;
                                wires.map(qubits, aliases);
                                builder.clone(*gate, wires);
                              });
  }
  for (Value open : openControls) {
    qc::XOp::create(builder, op.getLoc(), open);
  }
  values.map(op.getResults(), wireResults);
  return success();
}

} // namespace mqt::catalyst
