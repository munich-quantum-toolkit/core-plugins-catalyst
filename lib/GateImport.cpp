/*
 * Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mqt/catalyst/GateImport.h"

#include "mqt/Dialect/QC/Builder/QCProgramBuilder.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/Dialect/QC/Translation/StandardGate.h"
#include "mqt/catalyst/Properties.h"
#include "mqt/catalyst/StandardGates.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/Operation.h>
#include <mlir/Support/Complex.h>
#include <numeric>
#include <string>

namespace mqt::catalyst {
namespace {
using namespace mlir;

struct GateOperands {
  SmallVector<Value> parameters;
  SmallVector<Value> qubits;
  SmallVector<Value> controls;
  SmallVector<Value> openControls;
  unsigned targetCount = 0;
};

// Catalyst returns the targets first, then the explicit controls. Core updates
// both through references. Named controlled gates include controls in targets.
LogicalResult readOperands(Operation& op, IRMapping& values, bool globalPhase,
                           GateOperands& result) {
  auto sizes = getProperty<DenseI32ArrayAttr>(op, "operandSegmentSizes");
  if (!sizes || sizes.size() != (globalPhase ? 3 : 4)) {
    return op.emitOpError("missing or invalid gate operand segments");
  }
  const auto segments = sizes.asArrayRef();
  if (llvm::any_of(segments, [](auto n) { return n < 0; }) ||
      std::accumulate(segments.begin(), segments.end(), int64_t{0}) !=
          op.getNumOperands()) {
    return op.emitOpError("gate operand segment lengths do not match operands");
  }
  const unsigned parameterCount = segments.front();
  result.targetCount = globalPhase ? 0 : segments[1];
  const unsigned controlCount = segments[segments.size() - 2];
  if (segments.back() != static_cast<int64_t>(controlCount) ||
      op.getNumResults() != result.targetCount + controlCount) {
    return op.emitOpError("inconsistent gate control or result count");
  }
  if (!globalPhase) {
    auto results = getProperty<DenseI32ArrayAttr>(op, "resultSegmentSizes");
    if (!results || results.size() != 2 ||
        results[0] != static_cast<int64_t>(result.targetCount) ||
        results[1] != static_cast<int64_t>(controlCount)) {
      return op.emitOpError("invalid gate result segments");
    }
  }
  for (auto parameter : op.getOperands().take_front(parameterCount)) {
    result.parameters.push_back(values.lookup(parameter));
  }
  for (auto operand :
       op.getOperands().slice(parameterCount, op.getNumResults())) {
    Value ref = values.lookup(operand);
    if (!isa<qc::QubitType>(ref.getType())) {
      return op.emitOpError("expected a qubit operand");
    }
    result.qubits.push_back(ref);
  }
  auto controls = ArrayRef(result.qubits).drop_front(result.targetCount);
  result.controls.append(controls.begin(), controls.end());
  for (auto [ref, predicate] :
       llvm::zip_equal(controls, op.getOperands().take_back(controlCount))) {
    llvm::APInt value;
    if (!matchPattern(values.lookup(predicate), m_ConstantInt(&value)) ||
        value.getBitWidth() != 1) {
      return op.emitOpError("expected a constant i1 for a control polarity");
    }
    if (value.isZero()) {
      result.openControls.push_back(ref);
    }
  }
  return success();
}

void cnot(OpBuilder& builder, Location loc, Value control, Value target) {
  qc::CtrlOp::create(builder, loc, control, target,
                     [&](Value bit) { qc::XOp::create(builder, loc, bit); });
}

void emitPauliRotation(OpBuilder& builder, Location loc, StringRef word,
                       Value angle, ValueRange targets,
                       const GateOperands& operands, bool adjoint) {
  SmallVector<unsigned> active;
  for (auto [index, axis] : llvm::enumerate(word)) {
    if (axis != 'I') {
      active.push_back(index);
    }
  }
  if (active.empty()) {
    // exp(-i angle I/2); the phase remains observable under a control.
    Value factor =
        arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(-0.5));
    Value phase = arith::MulFOp::create(builder, loc, factor, angle);
    qc::emitGateWithModifiers(
        builder, loc, operands.controls, {}, operands.openControls, adjoint,
        [&](ValueRange) { qc::GPhaseOp::create(builder, loc, phase); });
    return;
  }
  for (const auto i : active) {
    if (word[i] == 'Y') {
      qc::SdgOp::create(builder, loc, targets[i]);
    }
    if (word[i] != 'Z') {
      qc::HOp::create(builder, loc, targets[i]);
    }
  }
  Value parity = targets[active.back()];
  for (const auto i : ArrayRef(active).drop_back()) {
    cnot(builder, loc, targets[i], parity);
  }
  qc::emitGateWithModifiers(
      builder, loc, operands.controls, parity, operands.openControls, adjoint,
      [&](ValueRange bits) {
        qc::RZOp::create(builder, loc, bits.front(), angle);
      });
  for (const auto i : llvm::reverse(ArrayRef(active).drop_back())) {
    cnot(builder, loc, targets[i], parity);
  }
  for (const auto i : llvm::reverse(active)) {
    if (word[i] != 'Z') {
      qc::HOp::create(builder, loc, targets[i]);
    }
    if (word[i] == 'Y') {
      qc::SOp::create(builder, loc, targets[i]);
    }
  }
}

DenseElementsAttr denseConstant(Value value) {
  auto* def = value.getDefiningOp();
  if (!def || (def->getName().getStringRef() != "arith.constant" &&
               def->getName().getStringRef() != "stablehlo.constant")) {
    return {};
  }
  auto literal = getProperty<DenseElementsAttr>(*def, "value");
  return literal && literal.getType() == value.getType() ? literal
                                                         : DenseElementsAttr{};
}

DenseElementsAttr unitaryMatrix(Value value) {
  if (auto literal = denseConstant(value)) {
    return literal;
  }
  auto* op = value.getDefiningOp();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!op || op->getName().getStringRef() != "stablehlo.convert" ||
      op->getNumOperands() != 1 || !type || type.getRank() != 2 ||
      type.getElementType() !=
          ComplexType::get(Float64Type::get(value.getContext()))) {
    return {};
  }
  auto literal = denseConstant(op->getOperand(0));
  if (!literal || literal.getType().getShape() != type.getShape()) {
    return {};
  }
  // Catalyst converts real and lower-precision complex input before applying
  // quantum.unitary. Only fold a known literal, with its original precision.
  auto input = literal.getElementType();
  auto complex = dyn_cast<ComplexType>(input);
  auto component =
      dyn_cast<FloatType>(complex ? complex.getElementType() : input);
  auto integer = dyn_cast<IntegerType>(input);
  if (!integer && (!component || component.getWidth() > 64)) {
    return {};
  }
  SmallVector<std::complex<double>> elements;
  const auto count =
      static_cast<size_t>(literal.isSplat() ? 1 : literal.getNumElements());
  elements.reserve(count);
  if (complex) {
    const auto values = literal.getValues<Complex<APFloat>>();
    for (size_t i = 0; i < count; ++i) {
      const auto number = values[i];
      elements.emplace_back(number.real().convertToDouble(),
                            number.imag().convertToDouble());
    }
  } else if (integer) {
    const auto values = literal.getValues<APInt>();
    const bool isSigned = !integer.isUnsigned() && integer.getWidth() != 1;
    for (size_t i = 0; i < count; ++i) {
      elements.emplace_back(values[i].roundToDouble(isSigned), 0.0);
    }
  } else {
    const auto values = literal.getValues<APFloat>();
    for (size_t i = 0; i < count; ++i) {
      elements.emplace_back(values[i].convertToDouble(), 0.0);
    }
  }
  return DenseElementsAttr::get(type, ArrayRef(elements));
}

LogicalResult emitGate(Operation& op, OpBuilder& builder,
                       GateOperands& operands) {
  const StringRef opName = op.getName().getStringRef();
  const auto loc = op.getLoc();
  const bool adjoint = static_cast<bool>(getProperty<UnitAttr>(op, "adjoint"));
  auto& params = operands.parameters;
  ValueRange targets =
      ValueRange(operands.qubits).take_front(operands.targetCount);
  auto withModifiers = [&](ValueRange wires,
                           llvm::function_ref<void(ValueRange)> body) {
    qc::emitGateWithModifiers(builder, loc, operands.controls, wires,
                              operands.openControls, adjoint, body);
  };
  if (opName == "quantum.unitary") {
    if (params.size() != 1 || targets.empty()) {
      return op.emitOpError("expected a matrix and at least one target");
    }
    auto matrix = unitaryMatrix(params.front());
    if (!matrix) {
      return op.emitOpError("requires a constant unitary matrix");
    }
    withModifiers(targets, [&](ValueRange bits) {
      qc::UnitaryOp::create(builder, loc, matrix, bits);
    });
    return success();
  }
  if (llvm::any_of(params,
                   [](Value value) { return !value.getType().isF64(); })) {
    return op.emitOpError("expected f64 gate parameters");
  }
  if (opName == "quantum.multirz" || opName == "quantum.paulirot") {
    if (params.size() != 1 || targets.empty()) {
      return op.emitOpError("expected an angle and at least one target");
    }
    std::string word(targets.size(), 'Z');
    if (opName == "quantum.paulirot") {
      auto axes = getProperty<ArrayAttr>(op, "pauli_product");
      if (!axes || axes.size() != targets.size()) {
        return op.emitOpError(
            "Pauli word length must match the number of targets");
      }
      for (auto [i, attr] : llvm::enumerate(axes)) {
        auto str = dyn_cast<StringAttr>(attr);
        if (!str || str.size() != 1 ||
            !StringRef("IXYZ").contains(str.getValue())) {
          return op.emitOpError("invalid Pauli word");
        }
        word[i] = str.getValue().front();
      }
    }
    emitPauliRotation(builder, loc, word, params[0], targets, operands,
                      adjoint);
    return success();
  }
  auto named = getProperty<StringAttr>(op, "gate_name");
  if (!named && opName != "quantum.gphase") {
    return op.emitOpError("expected a Catalyst gate name");
  }
  StringRef name = named ? named.getValue() : StringRef("GlobalPhase");
  if (name == "Barrier" && params.empty()) {
    return success();
  }
  if (name == "IsingXY") {
    if (targets.size() != 2 || params.size() != 1) {
      return op.emitOpError("invalid gate arity for IsingXY");
    }
    // Both gates mix |01> and |10>. PennyLane uses +i sin(phi/2) for
    // the off-diagonal entries, while XXPlusYY(theta, 0) uses -i sin(theta/2).
    Value theta = builder.createOrFold<arith::NegFOp>(loc, params.front());
    withModifiers(targets, [&](ValueRange bits) {
      qc::XXPlusYYOp::create(builder, loc, bits[0], bits[1], theta, 0.0);
    });
    return success();
  }
  if (name == "Rot" || name == "CRot") {
    const unsigned namedControls = name == "CRot" ? 1 : 0;
    if (targets.size() != 1 + namedControls || params.size() != 3) {
      return op.emitOpError("invalid gate arity for ") << name;
    }
    if (namedControls) {
      operands.controls.push_back(targets.front());
    }
    withModifiers(targets.drop_front(namedControls), [&](ValueRange bits) {
      qc::RZOp::create(builder, loc, bits.front(), params[0]);
      qc::RYOp::create(builder, loc, bits.front(), params[1]);
      qc::RZOp::create(builder, loc, bits.front(), params[2]);
    });
    return success();
  }
  auto gate = llvm::find_if(standardGates, [name](const CatalystGate& row) {
    return row.name == name;
  });
  if (gate == standardGates.end()) {
    return op.emitOpError("unsupported Catalyst gate ") << name;
  }
  const auto& descriptor = qc::getStandardGateDescriptor(gate->gate);
  if (params.size() != descriptor.parameterCount ||
      targets.size() != descriptor.targetCount + gate->controls) {
    return op.emitOpError("invalid gate arity for ") << name;
  }
  if (gate->gate == qc::StandardGate::GPhase) {
    params[0] = arith::NegFOp::create(builder, loc, params[0]);
  }
  auto implicitControls = targets.take_front(gate->controls);
  operands.controls.append(implicitControls.begin(), implicitControls.end());
  LogicalResult emitted = failure();
  withModifiers(targets.drop_front(gate->controls), [&](ValueRange bits) {
    emitted = qc::emitStandardGate(builder, loc, gate->gate, params, bits);
  });
  return emitted;
}
} // namespace

bool isCatalystGate(mlir::Operation& op) {
  auto name = op.getName().getStringRef();
  return name == "quantum.custom" || name == "quantum.gphase" ||
         name == "quantum.unitary" || name == "quantum.multirz" ||
         name == "quantum.paulirot";
}

mlir::LogicalResult lowerCatalystGate(mlir::Operation& op,
                                      mlir::OpBuilder& builder,
                                      mlir::IRMapping& values) {
  GateOperands operands;
  if (mlir::failed(readOperands(op, values,
                                op.getName().getStringRef() == "quantum.gphase",
                                operands)) ||
      mlir::failed(emitGate(op, builder, operands))) {
    return mlir::failure();
  }
  values.map(op.getResults(), operands.qubits);
  return mlir::success();
}
} // namespace mqt::catalyst
