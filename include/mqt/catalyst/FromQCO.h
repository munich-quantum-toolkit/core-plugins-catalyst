/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <mlir/IR/BuiltinOps.h>
#include <mlir/Support/LogicalResult.h>

namespace mqt::catalyst {

/// Restore Catalyst Quantum operations in a QNode module after a Core pipeline.
mlir::LogicalResult lowerQCOToCatalyst(mlir::ModuleOp module);

} // namespace mqt::catalyst
