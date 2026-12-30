// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rndr/Types.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>

namespace moonray {
namespace rndr {

inline native::FastPreviewMode nativePreviewMode(FastRenderMode mode)
{
    switch (mode) {
    case FastRenderMode::NORMALS: return native::PREVIEW_NORMALS;
    case FastRenderMode::NORMALS_SHADING: return native::PREVIEW_SHADING_NORMALS;
    case FastRenderMode::FACING_RATIO: return native::PREVIEW_FACING_RATIO;
    case FastRenderMode::FACING_RATIO_INVERSE: return native::PREVIEW_INVERSE_FACING_RATIO;
    case FastRenderMode::UVS: return native::PREVIEW_UVS;
    case FastRenderMode::NUM_MODES: break;
    }
    return native::PREVIEW_INVALID;
}

} // namespace rndr
} // namespace moonray
