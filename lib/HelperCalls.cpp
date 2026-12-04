/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mqt/catalyst/HelperCalls.h"

#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"

#include "llvm/ADT/STLExtras.h"

namespace mqt::catalyst {
using namespace mlir;
namespace {
constexpr llvm::StringLiteral resultOrder = "catalyst.bridge_result_order";
constexpr llvm::StringLiteral resultAttrs = "catalyst.bridge_result_attrs";
constexpr llvm::StringLiteral visibility = "catalyst.bridge_visibility";

struct FunctionUses {
  SmallVector<func::CallOp> calls;
  bool indirect = false;
};

// MLIR's getSymbolUses stops at unregistered, region-bearing operations such
// as stablehlo.reduce. Inspect actual references and resolve them in scope.
DenseMap<Operation*, FunctionUses> collectFunctionUses(ModuleOp module) {
  DenseMap<Operation*, FunctionUses> uses;
  SymbolTableCollection symbols;
  module.walk([&](Operation* op) {
    auto indirect = [&](Attribute attr) {
      if (attr) {
        attr.walk([&](SymbolRefAttr ref) {
          if (auto fn =
                  symbols.lookupNearestSymbolFrom<func::FuncOp>(op, ref)) {
            uses[fn].indirect = true;
          }
        });
      }
    };
    if (auto call = dyn_cast<func::CallOp>(op)) {
      if (auto fn = symbols.lookupNearestSymbolFrom<func::FuncOp>(
              call, call.getCalleeAttr())) {
        uses[fn].calls.push_back(call);
      }
      indirect(call->getDiscardableAttrDictionary());
      indirect(call.getArgAttrsAttr());
      indirect(call.getResAttrsAttr());
      return;
    }
    indirect(op->getAttrDictionary());
    if (!op->isRegistered()) {
      indirect(op->getPropertiesAsAttribute());
    }
  });
  return uses;
}

void makePrivate(func::FuncOp function, bool remember) {
  if (remember && !function.isPrivate()) {
    auto attr = function->getAttr(SymbolTable::getVisibilityAttrName());
    function->setAttr(visibility,
                      attr ? attr : UnitAttr::get(function.getContext()));
  }
  function.setPrivate();
}

bool isQCWire(Type type) {
  if (auto reg = dyn_cast<MemRefType>(type)) {
    type = reg.getElementType();
  }
  return isa<qc::QubitType>(type);
}

bool isCatalystWire(Type type) {
  auto opaque = dyn_cast<OpaqueType>(type);
  return opaque && opaque.getDialectNamespace().getValue() == "quantum" &&
         (opaque.getTypeData() == "bit" || opaque.getTypeData() == "reg");
}

ArrayAttr selectAttrs(Builder& builder, ArrayAttr attrs,
                      ArrayRef<unsigned> indices) {
  if (!attrs) {
    return {};
  }
  SmallVector<Attribute> selected;
  for (auto index : indices) {
    selected.push_back(attrs[index]);
  }
  return builder.getArrayAttr(selected);
}
} // namespace

bool hasHelperMetadata(Operation* op) {
  return op->hasAttr(resultOrder) || op->hasAttr(resultAttrs) ||
         op->hasAttr(visibility);
}

void HelperCalls::reserve(func::FuncOp source, func::FuncOp clone) {
  reserved.try_emplace(source, clone);
  makePrivate(clone, !pure);
}

LogicalResult HelperCalls::call(
    func::CallOp source, ValueRange operands, OpBuilder& builder,
    SmallVectorImpl<Value>& results,
    llvm::function_ref<LogicalResult(func::FuncOp, func::FuncOp)> lower) {
  auto original = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      source, source.getCalleeAttr());
  if (!original || original->hasAttr("quantum.node") ||
      active.contains(original)) {
    return source.emitOpError(
        "expected a direct call to a nonrecursive helper");
  }
  if (hasHelperMetadata(source)) {
    return source.emitOpError("uses reserved MQT bridge metadata");
  }
  SmallVector<Type> inputs(operands.getTypes());
  func::FuncOp helper;
  for (auto variant : lowered[original]) {
    if (variant.getArgumentTypes() == ArrayRef<Type>(inputs)) {
      helper = variant;
      break;
    }
  }
  if (!helper) {
    helper = cast<func::FuncOp>(original->cloneWithoutRegions());
    helper.setType(builder.getFunctionType(inputs, original.getResultTypes()));
    helper.setPrivate();
    SymbolTable(target).insert(helper);
    if (original.isExternal()) {
      if (llvm::any_of(inputs, isQCWire) ||
          llvm::any_of(original.getResultTypes(), isCatalystWire)) {
        return source.emitOpError("cannot determine wire correspondence for an "
                                  "external quantum helper");
      }
      for (unsigned i = 0; i < original.getNumResults(); ++i) {
        resultOrders[helper].push_back(static_cast<int32_t>(i));
      }
    } else {
      active.insert(original);
      if (failed(lower(original, helper))) {
        return failure();
      }
      active.erase(original);
    }
    lowered[original].push_back(helper);
  }

  auto call = func::CallOp::create(builder, source.getLoc(), helper, operands);
  call->setDiscardableAttrs(source->getDiscardableAttrDictionary());
  call.setArgAttrsAttr(source.getArgAttrsAttr());
  SmallVector<Value> wires;
  for (Value input : operands) {
    if (isQCWire(input.getType())) {
      wires.push_back(input);
    }
  }
  SmallVector<unsigned> classical;
  for (auto [index, slot] : llvm::enumerate(resultOrders[helper])) {
    if (slot < 0) {
      results.push_back({});
    } else if (static_cast<unsigned>(slot) < call.getNumResults()) {
      results.push_back(call.getResult(slot));
      classical.push_back(index);
    } else {
      results.push_back(wires[slot - call.getNumResults()]);
    }
  }
  if (auto attrs = source.getResAttrsAttr()) {
    if (!pure && !wires.empty()) {
      call->setAttr(resultAttrs, attrs);
    }
    call.setResAttrsAttr(selectAttrs(builder, attrs, classical));
  }
  return success();
}

void HelperCalls::finalizeSymbols() {
  // Untouched siblings may call a translated helper through its Catalyst ABI.
  // Keep their definition and its dependencies. An unreferenced original can
  // hand its public name and visibility to the first translated specialization.
  if (reserved.empty() || lowered.empty()) {
    return;
  }
  bool removed = false;
  do {
    removed = false;
    auto uses = collectFunctionUses(target);
    for (const auto& [source, variants] : lowered) {
      auto it = reserved.find(source);
      if (it == reserved.end() || uses.contains(it->second)) {
        continue;
      }
      auto original = it->second;
      auto first = variants.front();
      auto name = original.getSymNameAttr();
      for (auto call : uses[first].calls) {
        call.setCalleeAttr(FlatSymbolRefAttr::get(name));
      }
      if (auto attr = original->getAttr(visibility)) {
        first->setAttr(visibility, attr);
      }
      original.erase();
      reserved.erase(it);
      first.setSymName(name);
      removed = true;
    }
  } while (removed);
}

LogicalResult HelperCalls::finish(func::FuncOp function, func::ReturnOp ret,
                                  ArrayRef<Value> results, OpBuilder& builder) {
  SmallVector<Value> classical, wires;
  SmallVector<unsigned> classIndices;
  for (auto arg : function.getArguments()) {
    if (isQCWire(arg.getType())) {
      wires.push_back(arg);
    }
  }
  SmallVector<int32_t> order;
  const auto ordinary = llvm::count_if(
      results, [](Value value) { return value && !isQCWire(value.getType()); });
  SmallVector<bool> returned(wires.size(), false);
  for (auto [index, value] : llvm::enumerate(results)) {
    if (!value) {
      order.push_back(-1);
    } else if (isQCWire(value.getType())) {
      auto pos = llvm::find(wires, value);
      if (pos == wires.end() || returned[pos - wires.begin()]) {
        return ret.emitOpError(
            "expected each helper wire result to continue a distinct argument");
      }
      auto input = pos - wires.begin();
      returned[input] = true;
      order.push_back(static_cast<int32_t>(ordinary + input));
    } else {
      order.push_back(static_cast<int32_t>(classical.size()));
      classIndices.push_back(index);
      classical.push_back(value);
    }
  }
  if (llvm::is_contained(returned, false)) {
    return ret.emitOpError(
        "expected a result for each borrowed quantum argument");
  }
  if (auto attrs = function.getResAttrsAttr()) {
    if (!pure && !wires.empty()) {
      function->setAttr(resultAttrs, attrs);
    }
    function.setResAttrsAttr(selectAttrs(builder, attrs, classIndices));
  }
  function.setType(builder.getFunctionType(function.getArgumentTypes(),
                                           ValueRange(classical).getTypes()));
  func::ReturnOp::create(builder, ret.getLoc(), classical);
  if (!function->hasAttr("mqt.entry_point")) {
    if (!pure && llvm::any_of(llvm::enumerate(order), [](auto item) {
          return item.value() != static_cast<int32_t>(item.index());
        })) {
      function->setAttr(resultOrder, builder.getDenseI32ArrayAttr(order));
    }
    resultOrders[function] = std::move(order);
  }
  return success();
}

void populateCatalystHelperCallPatterns(RewritePatternSet& patterns,
                                        const TypeConverter& types) {
  populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                 types);
  populateCallOpTypeConversionPattern(patterns, types);
  populateReturnOpTypeConversionPattern(patterns, types);
}

LogicalResult restoreCatalystHelperResults(ModuleOp module) {
  DenseMap<Operation*, FunctionUses> uses;
  if (llvm::any_of(module.getOps<func::FuncOp>(),
                   [](func::FuncOp fn) { return fn->hasAttr(resultOrder); })) {
    uses = collectFunctionUses(module);
  }
  for (auto function : module.getOps<func::FuncOp>()) {
    if (auto attr = function->removeAttr(visibility)) {
      if (isa<UnitAttr>(attr)) {
        function->removeAttr(SymbolTable::getVisibilityAttrName());
      } else if (isa<StringAttr>(attr)) {
        function->setAttr(SymbolTable::getVisibilityAttrName(), attr);
      } else {
        return function.emitOpError("invalid Catalyst helper visibility");
      }
    }
    auto order = function->getAttrOfType<DenseI32ArrayAttr>(resultOrder);
    if (!order) {
      continue;
    }
    SmallVector<bool> seen(function.getNumResults(), false);
    SmallVector<Type> types;
    for (auto index : order.asArrayRef()) {
      if (index < 0 || static_cast<unsigned>(index) >= seen.size() ||
          seen[index]) {
        return function.emitOpError(
            "invalid Catalyst helper result permutation");
      }
      seen[index] = true;
      types.push_back(function.getResultTypes()[index]);
    }
    if (order.size() != static_cast<int64_t>(seen.size())) {
      return function.emitOpError(
          "incomplete Catalyst helper result permutation");
    }
    if (uses[function].indirect) {
      return function.emitOpError("expected only direct Catalyst helper calls");
    }
    for (auto call : uses[function].calls) {
      OpBuilder builder(call);
      auto replacement =
          func::CallOp::create(builder, call.getLoc(), call.getCalleeAttr(),
                               types, call.getOperands());
      replacement->setAttrs(call->getAttrs());
      for (auto [index, previous] : llvm::enumerate(order.asArrayRef())) {
        call.getResult(previous).replaceAllUsesWith(
            replacement.getResult(index));
      }
      call.erase();
    }
    function.setType(FunctionType::get(module.getContext(),
                                       function.getArgumentTypes(), types));
    for (Block& block : function.getBody()) {
      auto ret = dyn_cast<func::ReturnOp>(block.getTerminator());
      if (ret) {
        SmallVector<Value> values;
        for (auto index : order.asArrayRef()) {
          values.push_back(ret.getOperand(index));
        }
        ret->setOperands(values);
      }
    }
    function->removeAttr(resultOrder);
  }
  module.walk([](Operation* op) {
    if (auto attrs = dyn_cast_or_null<ArrayAttr>(op->removeAttr(resultAttrs))) {
      if (auto fn = dyn_cast<func::FuncOp>(op)) {
        fn.setResAttrsAttr(attrs);
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        call.setResAttrsAttr(attrs);
      }
    }
  });
  return success();
}
} // namespace mqt::catalyst
