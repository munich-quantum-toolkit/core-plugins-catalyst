# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

include(FetchContent)

# The consumer installs the Python wheel. Only the translator build needs Core's C++ targets.
set(MQT_CORE_REV
    "15146784014705a9f311beb36024e2776680a2cf"
    CACHE STRING "Core source revision")
FetchContent_Declare(
  mqt-core
  GIT_REPOSITORY https://github.com/munich-quantum-toolkit/core.git
  GIT_TAG ${MQT_CORE_REV}
  EXCLUDE_FROM_ALL)

block()
# scikit-build's project version refers to this distribution, not its embedded dependency.
set(SKBUILD OFF)
set(CMAKE_FIND_PACKAGE_TARGETS_GLOBAL ON)
FetchContent_MakeAvailable(mqt-core)
endblock()

# Core selects or provisions the SDK. Import that installation into the translator's directory to
# get the matching build flags and include paths.
FetchContent_GetProperties(mqt-core SOURCE_DIR core_source_dir)
get_directory_property(MLIR_DIR DIRECTORY "${core_source_dir}" DEFINITION MLIR_DIR)
get_directory_property(LLVM_DIR DIRECTORY "${core_source_dir}" DEFINITION LLVM_DIR)
find_package(MLIR REQUIRED CONFIG)
