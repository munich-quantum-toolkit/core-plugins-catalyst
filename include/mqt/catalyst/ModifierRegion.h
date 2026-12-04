/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <llvm/ADT/STLFunctionalExtras.h>
#include <mlir/Support/LogicalResult.h>

namespace mlir {
class IRMapping;
class OpBuilder;
class Operation;
} // namespace mlir

namespace mqt::catalyst {

/// Recognize computations that can be hoisted out of a unitary region or
/// discarded with their omitted terminal readout.
bool isPureParameterComputation(mlir::Operation& op);

/// Distribute a Catalyst control or adjoint over the unitary body.
mlir::LogicalResult lowerModifierRegion(
    mlir::Operation& op, mlir::OpBuilder& builder, mlir::IRMapping& values,
    llvm::function_ref<mlir::LogicalResult(mlir::Operation&)> lower);

} // namespace mqt::catalyst
