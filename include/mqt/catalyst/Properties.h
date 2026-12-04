/*
 * Copyright (c) 2026 Chair for Design Automation, TUM
 * Copyright (c) 2026 Munich Quantum Software Company GmbH
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/Operation.h>

namespace mqt::catalyst {

// An unregistered Catalyst operation can carry its ODS fields in the
// generic properties dictionary or, in older assembly, as attributes.
inline mlir::DictionaryAttr getProperties(mlir::Operation& op) {
  return mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      op.getPropertiesAsAttribute());
}

template <class T> T getProperty(mlir::Operation& op, llvm::StringRef name) {
  if (auto props = getProperties(op)) {
    if (auto value = props.getAs<T>(name)) {
      return value;
    }
  }
  return op.getAttrOfType<T>(name);
}

} // namespace mqt::catalyst
