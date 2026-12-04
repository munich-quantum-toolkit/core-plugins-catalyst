/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <mlir/Support/LogicalResult.h>

namespace mlir {
class ModuleOp;
}

namespace mqt::catalyst {

/// Lower the captured QNode to QC. Pure circuit import removes terminal
/// execution requests. A failure leaves the input module intact.
mlir::LogicalResult lowerCatalystToQC(mlir::ModuleOp module, bool pureCircuit);

} // namespace mqt::catalyst
