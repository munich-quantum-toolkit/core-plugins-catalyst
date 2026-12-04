/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
class RewritePatternSet;
class TypeConverter;
} // namespace mlir

namespace mqt::catalyst {

/// Translate reachable subroutines in the scope of one QNode.
class HelperCalls {
public:
  HelperCalls(mlir::ModuleOp target, bool pure) : target(target), pure(pure) {}

  void reserve(mlir::func::FuncOp source, mlir::func::FuncOp clone);
  void finalizeSymbols();
  mlir::LogicalResult
  call(mlir::func::CallOp source, mlir::ValueRange operands,
       mlir::OpBuilder& builder, llvm::SmallVectorImpl<mlir::Value>& results,
       llvm::function_ref<mlir::LogicalResult(mlir::func::FuncOp,
                                              mlir::func::FuncOp)>
           lower);
  mlir::LogicalResult finish(mlir::func::FuncOp function,
                             mlir::func::ReturnOp ret,
                             llvm::ArrayRef<mlir::Value> results,
                             mlir::OpBuilder& builder);

private:
  mlir::ModuleOp target;
  bool pure;
  llvm::DenseMap<mlir::Operation*, mlir::func::FuncOp> reserved;
  llvm::DenseMap<mlir::Operation*, llvm::SmallVector<mlir::func::FuncOp>>
      lowered;
  llvm::DenseMap<mlir::Operation*, llvm::SmallVector<int32_t>> resultOrders;
  llvm::DenseSet<mlir::Operation*> active;
};

bool hasHelperMetadata(mlir::Operation* op);
void populateCatalystHelperCallPatterns(mlir::RewritePatternSet& patterns,
                                        const mlir::TypeConverter& types);
mlir::LogicalResult restoreCatalystHelperResults(mlir::ModuleOp module);

} // namespace mqt::catalyst
