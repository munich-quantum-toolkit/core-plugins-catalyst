# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# Match the LLVM submodule revision used by PennyLane Catalyst 0.15.0.
set(_catalyst_llvm_revision "8f264586d7521b0e305ca7bb78825aa3382ffef7")

# Prefer an SDK explicitly selected by the caller.
foreach(package IN ITEMS MLIR LLVM)
  if(NOT ${package}_DIR AND NOT "$ENV{${package}_DIR}" STREQUAL "")
    set(${package}_DIR "$ENV{${package}_DIR}")
  endif()
endforeach()
if(LLVM_DIR
   AND NOT MLIR_DIR
   AND EXISTS "${LLVM_DIR}/../mlir/MLIRConfig.cmake")
  set(MLIR_DIR "${LLVM_DIR}/../mlir")
endif()
if(MLIR_DIR OR LLVM_DIR)
  return()
endif()

# The embedded MQT Core must be the first to load MLIR and create its CMake targets.
find_file(
  _catalyst_mlir_config
  NAMES MLIRConfig.cmake mlir-config.cmake
  HINTS ${MLIR_ROOT} ENV MLIR_ROOT
  PATH_SUFFIXES lib/cmake/mlir "lib/${CMAKE_LIBRARY_ARCHITECTURE}/cmake/mlir" lib64/cmake/mlir
                share/mlir/cmake NO_CACHE)
if(_catalyst_mlir_config)
  get_filename_component(MLIR_DIR "${_catalyst_mlir_config}" DIRECTORY)
  return()
endif()

set(_catalyst_mlir_prefix "${PROJECT_BINARY_DIR}/_deps/llvm-${_catalyst_llvm_revision}")
if(NOT EXISTS "${_catalyst_mlir_prefix}/.complete")
  if(CMAKE_CROSSCOMPILING OR FETCHCONTENT_FULLY_DISCONNECTED)
    message(
      FATAL_ERROR
        "Automatic LLVM/MLIR setup requires a native build with downloads enabled. Set MLIR_DIR.")
  endif()

  include(FetchContent)
  # Pin setup-mlir v1.6.0 together with its version manifest.
  FetchContent_Declare(
    setup_mlir
    URL https://github.com/munich-quantum-software/setup-mlir/archive/1f96f72c996c013f34264af39c131d2bf9487d19.tar.gz
    URL_HASH SHA256=42217de951f6aac9800bb8708cb77035e432227b0d01b8557c7f0190411b2f89)
  FetchContent_MakeAvailable(setup_mlir)

  if(WIN32)
    set(_catalyst_mlir_command
        pwsh -NoProfile -ExecutionPolicy Bypass -File
        "${setup_mlir_SOURCE_DIR}/installation/setup-mlir.ps1" -llvm_version
        "${_catalyst_llvm_revision}" -install_prefix "${_catalyst_mlir_prefix}")
  else()
    set(_catalyst_mlir_command bash "${setup_mlir_SOURCE_DIR}/installation/setup-mlir.sh" -v
                               "${_catalyst_llvm_revision}" -p "${_catalyst_mlir_prefix}" -a ON)
  endif()

  message(STATUS "Installing LLVM/MLIR ${_catalyst_llvm_revision} in ${_catalyst_mlir_prefix}")
  execute_process(COMMAND ${_catalyst_mlir_command} COMMAND_ERROR_IS_FATAL ANY)
  file(WRITE "${_catalyst_mlir_prefix}/.complete" "")
endif()

# Keep the downloaded SDK paths out of the CMake cache so a new pin selects a new prefix.
set(LLVM_DIR "${_catalyst_mlir_prefix}/lib/cmake/llvm")
set(MLIR_DIR "${_catalyst_mlir_prefix}/lib/cmake/mlir")
