/*
 * Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#pragma once

#include "mqt/Dialect/QC/Translation/StandardGate.h"

#include <array>
#include <cstddef>
#include <llvm/ADT/StringRef.h>

namespace mqt::catalyst {

// Catalyst gate names, including the controls implicit in named gates.
struct CatalystGate {
  llvm::StringLiteral name;
  mlir::qc::StandardGate gate;
  std::size_t controls = 0;
};
inline constexpr std::array standardGates{
    CatalystGate{.name = "Identity", .gate = mlir::qc::StandardGate::Id},
    CatalystGate{.name = "PauliX", .gate = mlir::qc::StandardGate::X},
    CatalystGate{.name = "PauliY", .gate = mlir::qc::StandardGate::Y},
    CatalystGate{.name = "PauliZ", .gate = mlir::qc::StandardGate::Z},
    CatalystGate{.name = "Hadamard", .gate = mlir::qc::StandardGate::H},
    CatalystGate{.name = "S", .gate = mlir::qc::StandardGate::S},
    CatalystGate{.name = "T", .gate = mlir::qc::StandardGate::T},
    CatalystGate{.name = "SX", .gate = mlir::qc::StandardGate::SX},
    CatalystGate{.name = "RX", .gate = mlir::qc::StandardGate::RX},
    CatalystGate{.name = "RY", .gate = mlir::qc::StandardGate::RY},
    CatalystGate{.name = "RZ", .gate = mlir::qc::StandardGate::RZ},
    CatalystGate{.name = "PhaseShift", .gate = mlir::qc::StandardGate::P},
    CatalystGate{.name = "GlobalPhase", .gate = mlir::qc::StandardGate::GPhase},
    CatalystGate{.name = "U1", .gate = mlir::qc::StandardGate::P},
    CatalystGate{.name = "U2", .gate = mlir::qc::StandardGate::U2},
    CatalystGate{.name = "U3", .gate = mlir::qc::StandardGate::U},
    CatalystGate{.name = "SWAP", .gate = mlir::qc::StandardGate::SWAP},
    CatalystGate{.name = "ISWAP", .gate = mlir::qc::StandardGate::iSWAP},
    CatalystGate{.name = "ECR", .gate = mlir::qc::StandardGate::ECR},
    CatalystGate{.name = "IsingXX", .gate = mlir::qc::StandardGate::RXX},
    CatalystGate{.name = "IsingYY", .gate = mlir::qc::StandardGate::RYY},
    CatalystGate{.name = "IsingZZ", .gate = mlir::qc::StandardGate::RZZ},
    CatalystGate{
        .name = "CNOT", .gate = mlir::qc::StandardGate::X, .controls = 1},
    CatalystGate{
        .name = "CY", .gate = mlir::qc::StandardGate::Y, .controls = 1},
    CatalystGate{
        .name = "CZ", .gate = mlir::qc::StandardGate::Z, .controls = 1},
    CatalystGate{
        .name = "Toffoli", .gate = mlir::qc::StandardGate::X, .controls = 2},
    CatalystGate{
        .name = "CSWAP", .gate = mlir::qc::StandardGate::SWAP, .controls = 1},
    CatalystGate{.name = "ControlledPhaseShift",
                 .gate = mlir::qc::StandardGate::P,
                 .controls = 1},
    CatalystGate{
        .name = "CRX", .gate = mlir::qc::StandardGate::RX, .controls = 1},
    CatalystGate{
        .name = "CRY", .gate = mlir::qc::StandardGate::RY, .controls = 1},
    CatalystGate{
        .name = "CRZ", .gate = mlir::qc::StandardGate::RZ, .controls = 1},
};

} // namespace mqt::catalyst
