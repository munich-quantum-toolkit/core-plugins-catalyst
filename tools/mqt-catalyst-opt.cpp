/*
 * Copyright (c) 2025 - 2026 Chair for Design Automation, TUM
 * Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mqt/Conversion/QCToQCO/QCToQCO.h"
#include "mqt/Dialect/CBit/IR/CBitDialect.h"
#include "mqt/Dialect/MQT/IR/MQTDialect.h"
#include "mqt/Dialect/QC/IR/QCDialect.h"
#include "mqt/Dialect/QCO/IR/QCODialect.h"
#include "mqt/Dialect/QTensor/IR/QTensorDialect.h"
#include "mqt/catalyst/FromQCO.h"
#include "mqt/catalyst/ToQC.h"

#include "llvm/Support/CommandLine.h"

#include <memory>

namespace {
void registerDialects(mlir::DialectRegistry& registry) {
  registry.insert<mlir::arith::ArithDialect, mlir::cbit::CBitDialect,
                  mlir::func::FuncDialect, mlir::LLVM::LLVMDialect,
                  mlir::math::MathDialect, mlir::memref::MemRefDialect,
                  mlir::mqt::MQTDialect, mlir::qc::QCDialect,
                  mlir::qco::QCODialect, mlir::qtensor::QTensorDialect,
                  mlir::scf::SCFDialect, mlir::tensor::TensorDialect>();
}

struct ImportOptions : mlir::PassPipelineOptions<ImportOptions> {
  Option<bool> pureCircuit{*this, "pure-circuit",
                           llvm::cl::desc("Omit terminal execution requests"),
                           llvm::cl::init(false)};
};

struct ImportPass final
    : mlir::PassWrapper<ImportPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ImportPass)

  explicit ImportPass(bool pure) : pureCircuit(pure) {}
  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registerDialects(registry);
  }
  void runOnOperation() override {
    if (mlir::failed(
            mqt::catalyst::lowerCatalystToQC(getOperation(), pureCircuit))) {
      signalPassFailure();
    }
  }

private:
  bool pureCircuit;
};

struct ExportPass final
    : mlir::PassWrapper<ExportPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExportPass)

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    registerDialects(registry);
  }
  void runOnOperation() override {
    if (mlir::failed(mqt::catalyst::lowerQCOToCatalyst(getOperation()))) {
      signalPassFailure();
    }
  }
};
} // namespace

int main(int argc, char** argv) {
  mlir::DialectRegistry registry;
  registerDialects(registry);
  mlir::PassPipelineRegistration<ImportOptions>(
      "catalyst-to-qco", "Import a Catalyst quantum kernel through QC",
      [](mlir::OpPassManager& pm, const ImportOptions& options) {
        pm.addPass(std::make_unique<ImportPass>(options.pureCircuit));
        pm.addPass(mlir::createQCToQCO());
      });
  mlir::PassPipelineRegistration<>("qco-to-catalyst",
                                   "Return an optimized QCO kernel to Catalyst",
                                   [](mlir::OpPassManager& pm) {
                                     pm.addPass(std::make_unique<ExportPass>());
                                   });
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "MQT Catalyst translator", registry));
}
