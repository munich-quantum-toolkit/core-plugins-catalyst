/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mqt/catalyst/FromQCO.h"

#include "mqt/catalyst/HelperCalls.h"
#include "mqt/catalyst/StandardGates.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/SCF/Transforms/Patterns.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/Matchers.h>
#include <mlir/IR/OperationSupport.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/Transforms/DialectConversion.h>
#include <mqt/Dialect/QCO/IR/QCOOps.h>
#include <mqt/Dialect/QCO/Utils/Matrix.h>
#include <mqt/Dialect/QTensor/IR/QTensorOps.h>
#include <numbers>

namespace mqt::catalyst {
namespace {

using namespace mlir;

constexpr llvm::StringLiteral observableAttr = "catalyst.bridge_observable";
constexpr llvm::StringLiteral propertiesAttr = "catalyst.bridge_properties";

OpaqueType quantumType(Builder& builder, StringRef name) {
  return OpaqueType::get(builder.getStringAttr("quantum"), name);
}

Operation* emitQuantum(ConversionPatternRewriter& rewriter, Location loc,
                       StringRef name, ValueRange inputs, TypeRange outputs,
                       DictionaryAttr properties = {}) {
  OperationState state(loc, name);
  state.addOperands(inputs);
  state.addTypes(outputs);
  state.propertiesAttr = properties;
  return rewriter.create(state);
}

// Catalyst accepts either an i64 SSA value or a nonnegative i64 property for
// sizes and indices. Prefer the property when the index is statically known.
DictionaryAttr appendIndex(ConversionPatternRewriter& rewriter, Location loc,
                           Value index, StringRef property,
                           SmallVectorImpl<Value>& operands) {
  APSInt constant;
  if (matchPattern(index, m_ConstantInt(&constant)) && !constant.isNegative()) {
    return rewriter.getDictionaryAttr({rewriter.getNamedAttr(
        property, rewriter.getI64IntegerAttr(constant.getSExtValue()))});
  }
  operands.push_back(rewriter.createOrFold<arith::IndexCastOp>(
      loc, rewriter.getI64Type(), index));
  return {};
}

class RegisterAlloc final : public OpConversionPattern<qtensor::AllocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qtensor::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Value, 1> operands;
    auto props = appendIndex(rewriter, op.getLoc(), adaptor.getSize(),
                             "nqubits_attr", operands);
    auto* alloc = emitQuantum(rewriter, op.getLoc(), "quantum.alloc", operands,
                              quantumType(rewriter, "reg"), props);
    rewriter.replaceOp(op, alloc->getResults());
    return success();
  }
};

class RegisterExtract final : public OpConversionPattern<qtensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qtensor::ExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Value, 2> operands{adaptor.getTensor()};
    auto props = appendIndex(rewriter, op.getLoc(), adaptor.getIndex(),
                             "idx_attr", operands);
    auto* extract = emitQuantum(rewriter, op.getLoc(), "quantum.extract",
                                operands, quantumType(rewriter, "bit"), props);
    // Catalyst leaves the register SSA value live across an extraction.
    rewriter.replaceOp(op, {adaptor.getTensor(), extract->getResult(0)});
    return success();
  }
};

class RegisterInsert final : public OpConversionPattern<qtensor::InsertOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qtensor::InsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Value, 3> operands{adaptor.getDest()};
    auto props = appendIndex(rewriter, op.getLoc(), adaptor.getIndex(),
                             "idx_attr", operands);
    operands.push_back(adaptor.getScalar());
    auto* insert = emitQuantum(rewriter, op.getLoc(), "quantum.insert",
                               operands, adaptor.getDest().getType(), props);
    rewriter.replaceOp(op, insert->getResults());
    return success();
  }
};

class RegisterDealloc final : public OpConversionPattern<qtensor::DeallocOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qtensor::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    emitQuantum(rewriter, op.getLoc(), "quantum.dealloc", adaptor.getTensor(),
                {});
    rewriter.eraseOp(op);
    return success();
  }
};

class Measure final : public OpConversionPattern<qco::MeasureOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qco::MeasureOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    const auto bit = quantumType(rewriter, "bit");
    auto* measure =
        emitQuantum(rewriter, op.getLoc(), "quantum.measure",
                    adaptor.getOperands(), {rewriter.getI1Type(), bit});
    rewriter.replaceOp(op, {measure->getResult(1), measure->getResult(0)});
    return success();
  }
};

Operation* emitGateOp(ConversionPatternRewriter& rewriter, Location loc,
                      StringAttr name, ValueRange parameters,
                      ValueRange targets, ValueRange controls, bool adjoint) {
  SmallVector<Value> operands(parameters);
  llvm::append_range(operands, targets);
  llvm::append_range(operands, controls);
  if (!controls.empty()) {
    Value positive =
        arith::ConstantOp::create(rewriter, loc, rewriter.getBoolAttr(true));
    operands.append(controls.size(), positive);
  }
  const auto numTargets = static_cast<int32_t>(targets.size());
  const auto numControls = static_cast<int32_t>(controls.size());
  NamedAttrList properties;
  if (name) {
    properties.set("gate_name", name);
  }
  if (adjoint) {
    properties.set("adjoint", rewriter.getUnitAttr());
  }
  properties.set(
      "operandSegmentSizes",
      rewriter.getDenseI32ArrayAttr({static_cast<int32_t>(parameters.size()),
                                     numTargets, numControls, numControls}));
  properties.set("resultSegmentSizes",
                 rewriter.getDenseI32ArrayAttr({numTargets, numControls}));
  SmallVector<Type> outputs(targets.size() + controls.size(),
                            quantumType(rewriter, "bit"));
  return emitQuantum(rewriter, loc, name ? "quantum.custom" : "quantum.unitary",
                     operands, outputs,
                     properties.getDictionary(rewriter.getContext()));
}

Operation* emitGate(ConversionPatternRewriter& rewriter, Location loc,
                    StringRef name, ValueRange parameters, ValueRange targets,
                    ValueRange controls = {}, bool adjoint = false) {
  // Catalyst's runtime has no U2, U3 or SX entry points. Decompose with
  // PhaseShift rather than RZ so the global phase survives a control.
  if (name == "U2" || name == "U3" || name == "SX") {
    Operation* previous = nullptr;
    auto apply = [&](StringRef gate, ValueRange params, bool inverse = false) {
      if (previous != nullptr) {
        targets = previous->getResults().take_front(1);
        controls = previous->getResults().drop_front(1);
      }
      previous = emitGateOp(rewriter, loc, rewriter.getStringAttr(gate), params,
                            targets, controls, inverse);
    };
    if (name == "SX") {
      apply("Hadamard", {});
      apply("S", {}, adjoint);
      apply("Hadamard", {});
    } else {
      auto angles = parameters.take_back(2);
      Value theta = name == "U2"
                        ? arith::ConstantOp::create(
                              rewriter, loc,
                              rewriter.getF64FloatAttr(std::numbers::pi / 2.0))
                              .getResult()
                        : parameters.front();
      apply("PhaseShift", adjoint ? angles.front() : angles.back(), adjoint);
      apply("RY", theta, adjoint);
      apply("PhaseShift", adjoint ? angles.back() : angles.front(), adjoint);
    }
    return previous;
  }
  return emitGateOp(rewriter, loc, rewriter.getStringAttr(name), parameters,
                    targets, controls, adjoint);
}

// MQT modifier bodies consist of linear unitaries and eager, classical
// operations. Catalyst can express the control and adjoint on each gate. In
// particular, no control region needs to survive the return to PennyLane.
class GateEmitter {
public:
  GateEmitter(ConversionPatternRewriter& rewriter, Operation* root)
      : rewriter(rewriter), root(root) {}

  LogicalResult emit(qco::UnitaryOpInterface op, SmallVector<Value>& wires,
                     SmallVector<Value>& controls, bool adjoint = false) {
    if (auto ctrl = dyn_cast<qco::CtrlOp>(op.getOperation())) {
      const auto outer = controls.size();
      const auto local = ctrl.getNumControls();
      controls.append(wires.begin(), wires.begin() + local);
      SmallVector<Value> targets(wires.begin() + local, wires.end());
      if (failed(emitBody(*ctrl.getBody(), targets, controls, adjoint))) {
        return failure();
      }
      wires.assign(controls.begin() + outer, controls.end());
      llvm::append_range(wires, targets);
      controls.resize(outer);
      return success();
    }
    if (auto inverse = dyn_cast<qco::InvOp>(op.getOperation())) {
      return emitBody(*inverse.getBody(), wires, controls, !adjoint);
    }
    if (isa<qco::BarrierOp>(op.getOperation())) {
      return success();
    }
    SmallVector<Value> params;
    if (failed(rewriter.getRemappedValues(op.getParameters(), params))) {
      return failure();
    }
    auto loc = op.getLoc();
    if (isa<qco::GPhaseOp>(op.getOperation())) {
      if (!controls.empty()) {
        // A phase on the all-ones subspace is a PhaseShift on the last
        // control, conditioned on the rest. PhaseShift uses exp(+i phi).
        auto* shift =
            emitGate(rewriter, loc, "PhaseShift", params, controls.back(),
                     ArrayRef(controls).drop_back(), adjoint);
        auto rest = shift->getResults().drop_front();
        controls.assign(rest.begin(), rest.end());
        controls.push_back(shift->getResult(0));
        return success();
      }
      // MQT uses exp(+i phi). PennyLane GlobalPhase uses exp(-i phi).
      Value angle = params.front();
      if (!adjoint) {
        angle = arith::NegFOp::create(rewriter, loc, angle);
      }
      auto props = rewriter.getDictionaryAttr({rewriter.getNamedAttr(
          "operandSegmentSizes", rewriter.getDenseI32ArrayAttr({1, 0, 0}))});
      emitQuantum(rewriter, loc, "quantum.gphase", angle, {}, props);
      return success();
    }
    Operation* gate = nullptr;
    if (auto unitary = dyn_cast<qco::UnitaryOp>(op.getOperation())) {
      auto matrix =
          arith::ConstantOp::create(rewriter, loc, unitary.getMatrix());
      gate = emitGateOp(rewriter, loc, {}, matrix.getResult(), wires, controls,
                        adjoint);
    } else if (isa<qco::XXPlusYYOp>(op.getOperation()) &&
               matchPattern(params[1], m_AnyZeroFloat())) {
      Value phi = rewriter.createOrFold<arith::NegFOp>(loc, params[0]);
      gate = emitGate(rewriter, loc, "IsingXY", phi, wires, controls, adjoint);
    } else {
      const auto* desc =
          qc::lookupStandardGateByOperationSymbol(op->getName().stripDialect());
      if (!desc) {
        return op.emitOpError(
            "unsupported operation in Catalyst gate conversion");
      }
      auto canonical = desc->gate;
      switch (canonical) {
      case qc::StandardGate::Sdg:
        canonical = qc::StandardGate::S;
        adjoint = !adjoint;
        break;
      case qc::StandardGate::Tdg:
        canonical = qc::StandardGate::T;
        adjoint = !adjoint;
        break;
      case qc::StandardGate::SXdg:
        canonical = qc::StandardGate::SX;
        adjoint = !adjoint;
        break;
      default:
        break;
      }
      auto row = llvm::find_if(standardGates, [canonical](const auto& entry) {
        return entry.gate == canonical && entry.controls == 0;
      });
      if (row != standardGates.end() && row->gate != qc::StandardGate::ECR) {
        gate = emitGate(rewriter, loc, row->name, params, wires, controls,
                        adjoint);
      } else {
        // Core and PennyLane order dense matrices with the first target as
        // the most significant wire. Only registered standard gates take this
        // fallback, with at most three targets in Core's gate catalogue.
        qco::DynamicMatrix matrix;
        if (!op.hasCompileTimeKnownUnitaryMatrix() ||
            !op.getUnitaryMatrixDynamic(matrix)) {
          return op.emitOpError("unsupported standard gate for Catalyst");
        }
        auto type =
            RankedTensorType::get({matrix.rows(), matrix.cols()},
                                  ComplexType::get(rewriter.getF64Type()));
        auto entries = matrix.entries();
        auto values =
            DenseElementsAttr::get(type, llvm::ArrayRef<std::complex<double>>(
                                             entries.data(), entries.size()));
        auto constant = arith::ConstantOp::create(rewriter, loc, values);
        gate = emitGateOp(rewriter, loc, {}, constant.getResult(), wires,
                          controls, adjoint);
      }
    }
    // Catalyst returns targets first, while QCO threads controls first.
    auto results = gate->getResults();
    auto n = wires.size();
    wires.assign(results.begin(), results.begin() + n);
    controls.assign(results.begin() + n, results.end());
    return success();
  }

private:
  LogicalResult emitBody(Block& body, SmallVector<Value>& targets,
                         SmallVector<Value>& controls, bool adjoint) {
    // Supporting computations may depend on each other and must retain their
    // dominance order even when their gates execute in reverse.
    SmallVector<qco::UnitaryOpInterface> gates;
    for (auto& op : llvm::make_early_inc_range(body.without_terminator())) {
      if (auto unitary = dyn_cast<qco::UnitaryOpInterface>(op)) {
        gates.push_back(unitary);
      } else {
        rewriter.moveOpBefore(&op, root);
      }
    }
    ValueRange begin = body.getArguments();
    ValueRange end = body.getTerminator()->getOperands();
    if (adjoint) {
      std::reverse(gates.begin(), gates.end());
      std::swap(begin, end);
    }
    IRMapping values;
    values.map(begin, targets);
    for (auto gate : gates) {
      ValueRange inputs = gate.getInputQubits();
      ValueRange outputs = gate.getOutputQubits();
      if (adjoint) {
        std::swap(inputs, outputs);
      }
      SmallVector<Value> wires;
      for (Value input : inputs) {
        auto wire = values.lookupOrNull(input);
        if (!wire) {
          return gate.emitOpError(
              "modifier references a wire outside its body");
        }
        wires.push_back(wire);
      }
      if (failed(emit(gate, wires, controls, adjoint))) {
        return failure();
      }
      values.map(outputs, wires);
    }
    targets.clear();
    for (Value output : end) {
      auto wire = values.lookupOrNull(output);
      if (!wire) {
        return body.getTerminator()->emitOpError(
            "modifier yields an unknown wire");
      }
      targets.push_back(wire);
    }
    return success();
  }

  ConversionPatternRewriter& rewriter;
  Operation* root;
};

class Gate final
    : public OpInterfaceConversionPattern<qco::UnitaryOpInterface> {
  using Base::Base;
  LogicalResult
  matchAndRewrite(qco::UnitaryOpInterface op, ArrayRef<Value>,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Value> wires, controls;
    if (failed(rewriter.getRemappedValues(op.getInputQubits(), wires)) ||
        failed(GateEmitter(rewriter, op).emit(op, wires, controls))) {
      return failure();
    }
    rewriter.replaceOp(op, wires);
    return success();
  }
};

/// SCF branches capture the incoming quantum values from the parent scope.
/// QCO explicitly passes them into each branch as block arguments.
void inlineBranch(Region& source, Region& destination, ValueRange wires,
                  ConversionPatternRewriter& rewriter) {
  if (!destination.empty()) {
    rewriter.eraseBlock(&destination.front());
  }
  rewriter.inlineRegionBefore(source, destination, destination.end());
  Block& block = destination.front();
  TypeConverter::SignatureConversion signature(block.getNumArguments());
  for (auto [argument, wire] : llvm::zip_equal(block.getArguments(), wires)) {
    signature.remapInput(argument.getArgNumber(), wire);
  }
  rewriter.applySignatureConversion(&block, signature);
}

class Branch final : public OpConversionPattern<qco::IfOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qco::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> outputs;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), outputs))) {
      return failure();
    }
    auto branch = scf::IfOp::create(rewriter, op.getLoc(), outputs,
                                    adaptor.getCondition(), true);
    inlineBranch(op.getThenRegion(), branch.getThenRegion(),
                 adaptor.getQubits(), rewriter);
    inlineBranch(op.getElseRegion(), branch.getElseRegion(),
                 adaptor.getQubits(), rewriter);
    rewriter.replaceOp(op, branch.getResults());
    return success();
  }
};

class Switch final : public OpConversionPattern<qco::IndexSwitchOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qco::IndexSwitchOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    SmallVector<Type> outputs;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), outputs))) {
      return failure();
    }
    auto branch = scf::IndexSwitchOp::create(
        rewriter, op.getLoc(), outputs, adaptor.getArg(), adaptor.getCases(),
        op.getNumCases());
    for (auto [source, dest] :
         llvm::zip_equal(op->getRegions(), branch->getRegions())) {
      inlineBranch(source, dest, adaptor.getTargets(), rewriter);
    }
    rewriter.replaceOp(op, branch.getResults());
    return success();
  }
};

class Yield final : public OpConversionPattern<qco::YieldOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(qco::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    if (isa<scf::IfOp, scf::IndexSwitchOp>(op->getParentOp())) {
      rewriter.replaceOpWithNewOp<scf::YieldOp>(op, adaptor.getTargets());
      return success();
    }
    return failure();
  }
};

class Observable final : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter& rewriter) const override {
    auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getCalleeAttr());
    if (!decl || !decl->hasAttr(observableAttr)) {
      return failure();
    }
    auto name = decl->getAttrOfType<StringAttr>(observableAttr);
    auto props = decl->getAttrOfType<DictionaryAttr>(propertiesAttr);
    auto args = adaptor.getOperands();
    if (!name || !props || !decl.isPrivate() || !decl.isExternal() ||
        (name.getValue() != "quantum.compbasis" &&
         name.getValue() != "quantum.namedobs" &&
         name.getValue() != "quantum.hermitian") ||
        op.getNumResults() == 0 ||
        op.getResult(0).getType() != quantumType(rewriter, "obs")) {
      return op.emitOpError("invalid Catalyst observable declaration");
    }
    // A Hermitian observable also has a classical matrix operand. Core
    // appends only the borrowed quantum inputs to the classical result.
    SmallVector<Value> outputs;
    SmallVector<Type> expected{op.getResult(0).getType()};
    for (auto [input, converted] : llvm::zip_equal(op.getOperands(), args)) {
      if (!getTypeConverter()->isLegal(input.getType())) {
        expected.push_back(input.getType());
        outputs.push_back(converted);
      }
    }
    if (!llvm::equal(expected, op.getResultTypes())) {
      return op.emitOpError(
          "observable wire results do not match its quantum operands");
    }
    auto* obs = emitQuantum(rewriter, op.getLoc(), name.getValue(), args,
                            op.getResult(0).getType(), props);
    if (auto attrs =
            op->getAttrOfType<DictionaryAttr>("catalyst.bridge_attributes")) {
      obs->setDiscardableAttrs(attrs);
    }
    outputs.insert(outputs.begin(), obs->getResult(0));
    rewriter.replaceOp(op, outputs);
    return success();
  }
};

} // namespace

LogicalResult lowerQCOToCatalyst(ModuleOp module) {
  auto* context = module.getContext();
  Builder builder(context);
  const auto bit = quantumType(builder, "bit");
  const auto reg = quantumType(builder, "reg");
  TypeConverter types;
  types.addConversion([&](Type type) -> Type {
    if (isa<qco::QubitType>(type)) {
      return bit;
    }
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (tensor && tensor.getRank() == 1 &&
        isa<qco::QubitType>(tensor.getElementType())) {
      return reg;
    }
    // Other containers of quantum values have no Catalyst ABI representation.
    auto nested = type.walk([](Type element) {
      auto ns = element.getDialect().getNamespace();
      return ns == "qc" || ns == "qco" || ns == "qtensor"
                 ? WalkResult::interrupt()
                 : WalkResult::advance();
    });
    if (nested.wasInterrupted()) {
      return {};
    }
    return type;
  });

  RewritePatternSet patterns(context);
  populateCatalystHelperCallPatterns(patterns, types);
  patterns.add<RegisterAlloc, RegisterExtract, RegisterInsert, RegisterDealloc,
               Measure, Branch, Switch, Yield, Gate>(types, context);
  patterns.add<Observable>(types, context, PatternBenefit(3));

  ConversionTarget target(*context);
  scf::populateSCFStructuralTypeConversionsAndLegality(types, patterns, target);
  target.addIllegalDialect("qco", "qtensor", "qc");
  target.addIllegalOp<UnrealizedConversionCastOp>();
  target.markUnknownOpDynamicallyLegal([&types](Operation* op) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      auto decl = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (decl && decl->hasAttr(observableAttr)) {
        return false;
      }
    }
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      if (function->hasAttr(observableAttr)) {
        return function.isExternal() && function.isPrivate();
      }
      if (!types.isSignatureLegal(function.getFunctionType())) {
        return false;
      }
    }
    return types.isLegal(op) &&
           llvm::all_of(op->getRegions(), [&types](Region& region) {
             return types.isLegal(&region);
           });
  });
  if (failed(applyFullConversion(module, target, std::move(patterns))) ||
      failed(restoreCatalystHelperResults(module))) {
    return failure();
  }
  for (auto function :
       llvm::make_early_inc_range(module.getOps<func::FuncOp>())) {
    if (function->hasAttr(observableAttr)) {
      function.erase();
    } else {
      function->removeAttr("mqt.entry_point");
    }
  }
  // Static indices and matrices switch between SSA values and properties at
  // the boundary. Drop the consumed constants when transforms are composed.
  module.walk([](arith::ConstantOp op) {
    if (op->use_empty()) {
      op.erase();
    }
  });
  return success();
}

} // namespace mqt::catalyst
