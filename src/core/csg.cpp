// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/csg.hpp"

// Inline CSG primitives live in include/cynsdf/core/csg.hpp so both CPU sessions
// and tests can inline them with zero overhead. This translation unit guarantees
// header cleanliness and provides a link anchor for cynsdf::core.
namespace cynsdf::detail {
void csgTranslationUnitAnchor() noexcept {}
} // namespace cynsdf::detail
