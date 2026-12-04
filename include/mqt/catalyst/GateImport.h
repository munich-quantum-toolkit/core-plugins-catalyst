/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <mlir/Support/LogicalResult.h>

namespace mlir {
class IRMapping;
class OpBuilder;
class Operation;
} // namespace mlir

namespace mqt::catalyst {
bool isCatalystGate(mlir::Operation& op);

/// Emit QC operations and map Catalyst's updated qubits to their QC references.
mlir::LogicalResult lowerCatalystGate(mlir::Operation& op,
                                      mlir::OpBuilder& builder,
                                      mlir::IRMapping& values);
} // namespace mqt::catalyst
