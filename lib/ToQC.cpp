/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mqt/catalyst/ToQC.h"

#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QC/IR/QCOps.h"
#include "mqt/catalyst/GateImport.h"
#include "mqt/catalyst/HelperCalls.h"
#include "mqt/catalyst/ModifierRegion.h"
#include "mqt/catalyst/Properties.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/ADT/StringSwitch.h>
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/Func/IR/FuncOps.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/SCF/IR/SCF.h>
#include <mlir/Dialect/Utils/StaticValueUtils.h>
#include <mlir/IR/AttrTypeSubElements.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/IRMapping.h>
#include <mlir/IR/OwningOpRef.h>
#include <mlir/IR/SymbolTable.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Interfaces/ValueBoundsOpInterface.h>
#include <mlir/Transforms/RegionUtils.h>
#include <tuple>
#include <utility>

namespace mqt::catalyst {
namespace {
using namespace mlir;

constexpr llvm::StringLiteral observableMarker = "catalyst.bridge_observable";
constexpr llvm::StringLiteral propertiesMarker = "catalyst.bridge_properties";
using ObservableFunctions =
    llvm::DenseMap<std::tuple<StringAttr, FunctionType, DictionaryAttr>,
                   func::FuncOp>;

bool isTerminal(StringRef name) {
  return llvm::StringSwitch<bool>(name)
      .Cases({"quantum.state", "quantum.probs", "quantum.sample",
              "quantum.counts", "quantum.expval", "quantum.var"},
             true)
      .Default(false);
}

bool isObservable(StringRef name) {
  return llvm::StringSwitch<bool>(name)
      .Cases({"quantum.compbasis", "quantum.namedobs", "quantum.hermitian",
              "quantum.tensor", "quantum.hamiltonian", "quantum.mcmobs"},
             true)
      .Default(false);
}

bool isWire(Type type) {
  auto opaque = dyn_cast<OpaqueType>(type);
  return opaque && opaque.getDialectNamespace().getValue() == "quantum" &&
         (opaque.getTypeData() == "bit" || opaque.getTypeData() == "reg");
}

bool isQuantumType(Type type, StringRef name) {
  auto opaque = dyn_cast<OpaqueType>(type);
  return opaque && opaque.getDialectNamespace().getValue() == "quantum" &&
         opaque.getTypeData() == name;
}

class LowerQNode {
public:
  LowerQNode(ModuleOp target, func::FuncOp function, bool pureCircuit,
             HelperCalls& helpers, ObservableFunctions& observables)
      : target(target), function(function), pureCircuit(pureCircuit),
        builder(function.getContext()), helpers(helpers),
        observables(observables) {}

  LogicalResult run(func::FuncOp source) {
    if (!llvm::hasSingleElement(source.getBody())) {
      return source.emitOpError("expected a single QNode entry block");
    }
    auto* entry = function.addEntryBlock();
    values.map(source.getArguments(), entry->getArguments());
    builder.setInsertionPointToEnd(entry);
    for (Operation& op : source.front()) {
      if (failed(lower(op))) {
        return failure();
      }
    }
    if (!liveRegisters.empty()) {
      return source.emitOpError("a quantum register is still live at return");
    }
    return success();
  }

private:
  ModuleOp target;
  func::FuncOp function;
  bool pureCircuit;
  OpBuilder builder;
  HelperCalls& helpers;
  ObservableFunctions& observables;
  IRMapping values;
  llvm::DenseSet<Value> omitted;
  llvm::DenseSet<Value> liveRegisters;
  bool releasedRegister = false;

  LogicalResult lower(Operation& op) {
    auto name = op.getName().getStringRef();
    auto loc = op.getLoc();
    if (releasedRegister) {
      for (Value operand : op.getOperands()) {
        if (!isWire(operand.getType())) {
          continue;
        }
        Value reg = values.lookup(operand);
        if (auto load = reg.getDefiningOp<memref::LoadOp>()) {
          reg = load.getMemref();
        }
        if (reg.getDefiningOp<memref::AllocOp>() &&
            !liveRegisters.contains(reg)) {
          return op.emitOpError("uses a released quantum register");
        }
      }
    }
    if (auto call = dyn_cast<func::CallOp>(op)) {
      SmallVector<Value> operands, outputs;
      for (Value operand : call.getOperands()) {
        if (omitted.contains(operand)) {
          return call.emitOpError("terminal readout feeds a helper call");
        }
        operands.push_back(values.lookup(operand));
      }
      if (failed(helpers.call(call, operands, builder, outputs,
                              [&](func::FuncOp source, func::FuncOp dest) {
                                return LowerQNode(target, dest, pureCircuit,
                                                  helpers, observables)
                                    .run(source);
                              }))) {
        return failure();
      }
      for (auto [old, value] : llvm::zip_equal(call.getResults(), outputs)) {
        if (value) {
          values.map(old, value);
        } else {
          omitted.insert(old);
        }
      }
      return success();
    }
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      SmallVector<Value> result;
      for (Value operand : ret.getOperands()) {
        result.push_back(omitted.contains(operand) ? Value{}
                                                   : values.lookup(operand));
      }
      return helpers.finish(function, ret, result, builder);
    }
    if (op.getName().getDialectNamespace() == "qref") {
      return op.emitOpError("expected Catalyst Quantum IR after QRef lowering");
    }
    bool usesOmitted = llvm::any_of(
        op.getOperands(), [&](Value val) { return omitted.contains(val); });
    if (pureCircuit && (isTerminal(name) || isObservable(name) ||
                        (usesOmitted && isPureParameterComputation(op)))) {
      omitted.insert(op.getResults().begin(), op.getResults().end());
      return success();
    }
    if (usesOmitted) {
      return op.emitOpError(
          "omitted terminal readout feeds a circuit operation");
    }
    if (name == "quantum.device" || name == "quantum.device_release") {
      if (op.getNumResults() != 0) {
        return op.emitOpError("a device operation cannot produce a result");
      }
      if (!pureCircuit) {
        builder.clone(op, values);
      }
      return success();
    }
    if (name == "quantum.alloc") {
      if (builder.getInsertionBlock() != &function.front()) {
        return op.emitOpError(
            "quantum allocation must occur in the entry block");
      }
      auto size = getProperty<IntegerAttr>(op, "nqubits_attr");
      if (op.getNumResults() != 1 || op.getNumOperands() != (size ? 0U : 1U) ||
          !isQuantumType(op.getResult(0).getType(), "reg") ||
          (size && (!size.getType().isInteger(64) || size.getInt() < 0))) {
        return op.emitOpError(
            "expected a nonnegative constant size or an i64 operand");
      }
      SmallVector<Value, 1> dynamicSizes;
      if (!size) {
        Value dynamic = values.lookup(op.getOperand(0));
        if (!dynamic.getType().isInteger(64)) {
          return op.emitOpError("expected an i64 register size");
        }
        dynamicSizes.push_back(arith::IndexCastOp::create(
            builder, loc, builder.getIndexType(), dynamic));
      }
      auto qubit = qc::QubitType::get(builder.getContext());
      auto type =
          MemRefType::get({size ? size.getInt() : ShapedType::kDynamic}, qubit);
      Value reg = memref::AllocOp::create(builder, loc, type, dynamicSizes);
      liveRegisters.insert(reg);
      values.map(op.getResult(0), reg);
      return success();
    }
    if (name == "quantum.dealloc") {
      if (op.getNumOperands() != 1 || op.getNumResults() != 0 ||
          !isQuantumType(op.getOperand(0).getType(), "reg")) {
        return op.emitOpError("deallocation requires exactly one register");
      }
      Value reg = values.lookup(op.getOperand(0));
      if (builder.getInsertionBlock() != &function.front() ||
          !liveRegisters.erase(reg)) {
        return op.emitOpError(
            "cannot release a borrowed register or release one conditionally");
      }
      releasedRegister = true;
      memref::DeallocOp::create(builder, loc, reg);
      return success();
    }
    if (name == "quantum.extract" || name == "quantum.insert") {
      return registerAccess(op, name == "quantum.insert");
    }
    if (name == "quantum.ctrl" || name == "quantum.adjoint") {
      return lowerModifierRegion(op, builder, values,
                                 [&](Operation& item) { return lower(item); });
    }
    if (isCatalystGate(op)) {
      return lowerCatalystGate(op, builder, values);
    }
    if (name == "quantum.measure") {
      if (getProperty<Attribute>(op, "postselect") ||
          op.getNumOperands() != 1 || op.getNumResults() != 2 ||
          !op.getResult(0).getType().isInteger(1) ||
          !isQuantumType(op.getResult(1).getType(), "bit")) {
        return op.emitOpError(
            "expected a single mid-circuit measurement without postselection");
      }
      Value qubit = values.lookup(op.getOperand(0));
      if (!isa<qc::QubitType>(qubit.getType())) {
        return op.emitOpError("mid-circuit measurement requires a qubit");
      }
      values.map(op.getResult(0), qc::MeasureOp::create(builder, loc, qubit));
      values.map(op.getResult(1), qubit);
      return success();
    }
    if (isa<scf::IfOp, scf::IndexSwitchOp, scf::ForOp, scf::WhileOp>(op)) {
      return structured(op);
    }
    if (isObservable(name)) {
      if (llvm::any_of(op.getOperandTypes(), isWire)) {
        return observable(op);
      }
      builder.clone(op, values);
      return success();
    }
    if (isTerminal(name) || (op.getName().getDialectNamespace() != "quantum" &&
                             llvm::none_of(op.getOperandTypes(), isWire) &&
                             llvm::none_of(op.getResultTypes(), isWire))) {
      if (op.getNumRegions() && failed(checkClassicalRegions(op))) {
        return failure();
      }
      builder.clone(op, values);
      return success();
    }
    return op.emitOpError("unsupported operation in captured QNode");
  }

  // Opaque classical dialects can carry nested computations (e.g. a
  // stablehlo.reduce). Cloning is sound only when neither captures nor the
  // region itself require quantum value translation.
  LogicalResult checkClassicalRegions(Operation& op) {
    llvm::SetVector<Value> captures;
    getUsedValuesDefinedAbove(op.getRegions(), captures);
    for (Value value : captures) {
      auto mapped = values.lookupOrNull(value);
      if (!mapped || mapped.getType() != value.getType() ||
          omitted.contains(value)) {
        return op.emitOpError("cannot preserve a foreign region with a "
                              "translated or omitted capture");
      }
    }
    const auto quantumDialect = [](StringRef name) {
      return name == "quantum" || name == "qref" || name == "qc" ||
             name == "qco" || name == "qtensor";
    };
    AttrTypeWalker walker;
    walker.addWalk([&](Type type) {
      const auto name =
          isa<OpaqueType>(type)
              ? cast<OpaqueType>(type).getDialectNamespace().getValue()
              : type.getDialect().getNamespace();
      return quantumDialect(name) ? WalkResult::interrupt()
                                  : WalkResult::advance();
    });
    const auto rejected = [&](Type type) {
      return walker.walk(type).wasInterrupted();
    };
    const auto containsQuantum = op.walk([&](Operation* nested) {
      if (quantumDialect(nested->getName().getDialectNamespace()) ||
          nested->getName().getStringRef() == "catalyst.launch_kernel" ||
          isa<func::CallOp, func::CallIndirectOp>(nested) ||
          llvm::any_of(nested->getOperandTypes(), rejected) ||
          llvm::any_of(nested->getResultTypes(), rejected)) {
        return WalkResult::interrupt();
      }
      for (Region& region : nested->getRegions()) {
        for (Block& block : region) {
          if (llvm::any_of(block.getArgumentTypes(), rejected)) {
            return WalkResult::interrupt();
          }
        }
      }
      return WalkResult::advance();
    });
    if (containsQuantum.wasInterrupted()) {
      return op.emitOpError("cannot preserve a foreign region containing "
                            "quantum operations, types, or calls");
    }
    return success();
  }

  // QC references retain their identity when a branch or iteration updates a
  // qubit. Remove quantum SSA arguments and yields only after proving which
  // reference each result denotes. MQT Core threads those references in QCO.
  LogicalResult structured(Operation& op) {
    auto operands = op.getOperands();
    SmallVector<Value> classicalOperands;
    SmallVector<Value> inputWires;
    for (Value value : operands) {
      auto mapped = values.lookup(value);
      (isWire(value.getType()) ? inputWires : classicalOperands)
          .push_back(mapped);
    }
    SmallVector<Type> classicalTypes;
    for (Type type : op.getResultTypes()) {
      if (!isWire(type)) {
        classicalTypes.push_back(type);
      }
    }
    OperationState state(op.getLoc(), op.getName());
    state.addOperands(classicalOperands);
    state.addTypes(classicalTypes);
    state.addAttributes(op.getDiscardableAttrDictionary().getValue());
    state.propertiesAttr = op.getPropertiesAsAttribute();
    for (unsigned r = 0; r < op.getNumRegions(); ++r) {
      state.addRegion();
    }
    Operation* replacement = builder.create(state);
    OpBuilder::InsertionGuard guard(builder);
    SmallVector<Value> resultWires;
    const bool isFor = isa<scf::ForOp>(op);
    const bool isWhile = isa<scf::WhileOp>(op);
    if (isFor) {
      // A zero-trip loop returns its incoming quantum values.
      resultWires = inputWires;
    }
    bool resultWiresKnown = isFor;
    for (auto [regionIndex, region] : llvm::enumerate(op.getRegions())) {
      if (region.empty()) {
        continue;
      }
      if (!llvm::hasSingleElement(region)) {
        return op.emitOpError("expected single-block SCF regions");
      }
      auto& originalBlock = region.front();
      auto* block = builder.createBlock(&replacement->getRegion(regionIndex));
      auto& argumentWires =
          isWhile && regionIndex == 1 ? resultWires : inputWires;
      unsigned wireIndex = 0;
      for (BlockArgument arg : originalBlock.getArguments()) {
        if (isWire(arg.getType())) {
          if (wireIndex == argumentWires.size()) {
            return op.emitOpError("cannot identify the quantum block argument");
          }
          values.map(arg, argumentWires[wireIndex++]);
        } else {
          values.map(arg, block->addArgument(arg.getType(), arg.getLoc()));
        }
      }
      for (Operation& item : originalBlock.without_terminator()) {
        if (failed(lower(item))) {
          return failure();
        }
      }
      Operation* terminator = originalBlock.getTerminator();
      SmallVector<Value> outputWires;
      OperationState ending(terminator->getLoc(), terminator->getName());
      for (Value value : terminator->getOperands()) {
        if (omitted.contains(value)) {
          return terminator->emitOpError(
              "terminal readout cannot cross this control-flow boundary");
        }
        auto mapped = values.lookup(value);
        if (!isWire(value.getType())) {
          ending.addOperands(mapped);
          continue;
        }
        // A branch-local reference cannot be named after the enclosing op.
        if (replacement->isAncestor(mapped.getParentBlock()->getParentOp())) {
          return terminator->emitOpError(
              "cannot return a branch-local quantum reference");
        }
        outputWires.push_back(mapped);
      }
      if (isWhile && regionIndex == 1) {
        if (inputWires != outputWires) {
          return terminator->emitOpError(
              "loop changes the order of its quantum resources");
        }
      } else if (resultWiresKnown && resultWires != outputWires) {
        return terminator->emitOpError(
            "control-flow paths return different quantum resources");
      } else {
        resultWires = std::move(outputWires);
        resultWiresKnown = true;
      }
      builder.create(ending);
    }
    unsigned wire = 0;
    unsigned classical = 0;
    for (Value result : op.getResults()) {
      if (isWire(result.getType())) {
        if (wire == resultWires.size()) {
          return op.emitOpError("missing quantum control-flow result");
        }
        values.map(result, resultWires[wire++]);
      } else {
        values.map(result, replacement->getResult(classical++));
      }
    }
    return success();
  }

  LogicalResult registerAccess(Operation& op, bool insert) {
    auto stat = getProperty<IntegerAttr>(op, "idx_attr");
    auto count = (insert ? 2U : 1U) + (stat ? 0U : 1U);
    if (op.getNumOperands() != count || op.getNumResults() != 1 ||
        !isQuantumType(op.getOperand(0).getType(), "reg") ||
        !isQuantumType(op.getResult(0).getType(), insert ? "reg" : "bit") ||
        (insert && !isQuantumType(op.getOperand(count - 1).getType(), "bit"))) {
      return op.emitOpError("invalid register access operands");
    }
    Value reg = values.lookup(op.getOperand(0));
    auto regType = dyn_cast<MemRefType>(reg.getType());
    if (!regType || regType.getRank() != 1 ||
        !isa<qc::QubitType>(regType.getElementType())) {
      return op.emitOpError("expected a one-dimensional quantum register");
    }
    auto loc = op.getLoc();
    OpFoldResult index;
    if (stat) {
      if (!stat.getType().isInteger(64) || stat.getInt() < 0 ||
          (!regType.isDynamicDim(0) &&
           stat.getInt() >= regType.getDimSize(0))) {
        return op.emitOpError("register index is out of bounds");
      }
      index = builder.getIndexAttr(stat.getInt());
    } else {
      Value dynamic = values.lookup(op.getOperand(1));
      if (!dynamic.getType().isIndex() && !dynamic.getType().isInteger(64)) {
        return op.emitOpError("expected an i64 register index");
      }
      index = dynamic;
    }
    const auto indexValue = [&]() -> Value {
      if (auto v = dyn_cast<Value>(index)) {
        return v.getType().isIndex()
                   ? v
                   : arith::IndexCastOp::create(builder, loc,
                                                builder.getIndexType(), v)
                         .getResult();
      }
      return arith::ConstantIndexOp::create(builder, loc, stat.getInt());
    };
    if (!insert) {
      values.map(
          op.getResult(0),
          memref::LoadOp::create(builder, loc, reg, ValueRange{indexValue()}));
      return success();
    }
    // QC references already carry the updated state. Catalyst insertion can
    // become an identity only if the qubit returns to its original slot.
    auto bit = values.lookup(op.getOperand(count - 1));
    auto load = bit.getDefiningOp<memref::LoadOp>();
    if (!load || load.getMemref() != reg) {
      return op.emitOpError("must restore a qubit to its original register");
    }
    Value source = load.getIndices().front();
    auto cast = source.getDefiningOp<arith::IndexCastOp>();
    if (!isEqualConstantIntOrValue(cast ? cast.getIn() : source, index) &&
        !ValueBoundsConstraintSet::compare(source, ValueBoundsConstraintSet::EQ,
                                           indexValue())) {
      return op.emitOpError(
          "cannot prove restoration to the original register slot");
    }
    values.map(op.getResult(0), reg);
    return success();
  }

  LogicalResult observable(Operation& op) {
    if (op.getNumResults() != 1) {
      return op.emitOpError("invalid observable result count");
    }
    SmallVector<Value> operands;
    for (Value operand : op.getOperands()) {
      operands.push_back(values.lookup(operand));
    }
    auto type = builder.getFunctionType(ValueRange(operands).getTypes(),
                                        op.getResultTypes());
    auto name = builder.getStringAttr(op.getName().getStringRef());
    auto attrs = getProperties(op);
    if (!attrs) {
      attrs = builder.getDictionaryAttr({});
    }
    auto& declaration = observables[{name, type, attrs}];
    if (!declaration) {
      declaration = func::FuncOp::create(op.getLoc(), "__mqt_observable", type);
      declaration.setPrivate();
      declaration->setAttr(observableMarker, name);
      declaration->setAttr(propertiesMarker, attrs);
      SymbolTable(target).insert(declaration);
    }
    auto call =
        func::CallOp::create(builder, op.getLoc(), declaration, operands);
    if (auto attrs = op.getDiscardableAttrDictionary(); !attrs.empty()) {
      call->setAttr("catalyst.bridge_attributes", attrs);
    }
    values.map(op.getResult(0), call.getResult(0));
    return success();
  }
};
} // namespace

mlir::LogicalResult lowerCatalystToQC(mlir::ModuleOp module, bool pureCircuit) {
  using namespace mlir;
  func::FuncOp source;
  auto visit = module.walk([&](func::FuncOp function) {
    if (hasHelperMetadata(function) || function->hasAttr(observableMarker) ||
        function->hasAttr(propertiesMarker) ||
        function->hasAttr("mqt.entry_point")) {
      function.emitOpError("input uses reserved MQT bridge attributes");
      return WalkResult::interrupt();
    }
    if (function->hasAttr("quantum.node")) {
      if (source) {
        function.emitOpError("expected exactly one captured QNode");
        return WalkResult::interrupt();
      }
      source = function;
    }
    return WalkResult::advance();
  });
  if (visit.wasInterrupted()) {
    return failure();
  }
  if (!source) {
    return module.emitOpError("expected a function marked quantum.node");
  }
  if (!pureCircuit && source->getParentOp() != module) {
    return source.emitOpError(
        "the compiler transform requires the isolated Catalyst QNode module");
  }
  OwningOpRef<ModuleOp> target(ModuleOp::create(module.getLoc()));
  HelperCalls helpers(*target, pureCircuit);
  ObservableFunctions observables;
  if (!pureCircuit) {
    for (Operation& op : module.getBody()->getOperations()) {
      if (&op != source.getOperation()) {
        auto* clone = op.clone();
        target->getBody()->push_back(clone);
        if (auto fn = dyn_cast<func::FuncOp>(op)) {
          helpers.reserve(fn, cast<func::FuncOp>(clone));
        }
      }
    }
  }
  auto function = func::FuncOp::create(source.getLoc(), source.getSymName(),
                                       source.getFunctionType());
  if (!pureCircuit) {
    function->setAttrs(source->getAttrs());
  }
  function.setPublic();
  function->setAttr("mqt.entry_point", UnitAttr::get(module.getContext()));
  target->getBody()->push_back(function);
  if (failed(LowerQNode(*target, function, pureCircuit, helpers, observables)
                 .run(source))) {
    return failure();
  }
  helpers.finalizeSymbols();
  if (pureCircuit) {
    // Folding a literal matrix into qc.unitary can leave a dead StableHLO
    // conversion that a downstream Core evaluator cannot execute.
    target->walk([](Block* block) {
      for (Operation& op : llvm::make_early_inc_range(llvm::reverse(*block))) {
        const auto dialect = op.getName().getDialectNamespace();
        if ((dialect == "stablehlo" || dialect == "arith") &&
            op.getNumResults() && op.use_empty() &&
            isPureParameterComputation(op)) {
          op.erase();
        }
      }
    });
  }
  if (failed(verify(*target))) {
    return failure();
  }
  module.getBodyRegion().takeBody(target->getBodyRegion());
  return success();
}

} // namespace mqt::catalyst
