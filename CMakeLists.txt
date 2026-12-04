# Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

cmake_minimum_required(VERSION 3.29...4.5)
project(mqt-core-plugins-catalyst LANGUAGES C CXX)

option(BUILD_TESTING "Enable the translator's lit tests" OFF)
include(cmake/ExternalDependencies.cmake)
add_executable(mqt-catalyst-opt lib/FromQCO.cpp lib/GateImport.cpp lib/HelperCalls.cpp
                                lib/ModifierRegion.cpp lib/ToQC.cpp tools/mqt-catalyst-opt.cpp)
target_compile_features(mqt-catalyst-opt PRIVATE cxx_std_20)
set_target_properties(mqt-catalyst-opt PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(mqt-catalyst-opt PRIVATE include)
target_include_directories(mqt-catalyst-opt SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS}
                                                           ${LLVM_INCLUDE_DIRS})
target_link_libraries(
  mqt-catalyst-opt
  PRIVATE MLIRQCToQCO
          MLIRQCProgramBuilder
          MLIRQCTranslationSupport
          MLIRQCDialect
          MLIRQCODialect
          MLIRQTensorDialect
          MLIRCBitDialect
          MLIRMQTDialect
          MLIRArithDialect
          MLIRFuncDialect
          MLIRLLVMDialect
          MLIRMathDialect
          MLIRMemRefDialect
          MLIRSCFDialect
          MLIRTensorDialect
          MLIRIR
          MLIRPass
          MLIRTransforms
          MLIRTransformUtils
          MLIRValueBoundsOpInterface
          MLIRDialectUtils
          MLIRFuncTransforms
          MLIRSCFTransforms
          MLIROptLib)
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)
llvm_update_compile_flags(mqt-catalyst-opt)

install(TARGETS mqt-catalyst-opt RUNTIME DESTINATION bin COMPONENT catalyst-bridge)

if(BUILD_TESTING)
  enable_testing()
  find_program(LIT_EXECUTABLE NAMES lit llvm-lit REQUIRED)
  add_test(NAME catalyst-conversion COMMAND "${LIT_EXECUTABLE}" -sv
                                            "${CMAKE_CURRENT_SOURCE_DIR}/test/Conversion")
  set_tests_properties(
    catalyst-conversion
    PROPERTIES
      ENVIRONMENT
      "MQT_CATALYST_LIT_DIR=${CMAKE_CURRENT_BINARY_DIR}/test"
      ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:$<TARGET_FILE_DIR:mqt-catalyst-opt>;PATH=path_list_prepend:${LLVM_TOOLS_BINARY_DIR}"
  )
endif()
