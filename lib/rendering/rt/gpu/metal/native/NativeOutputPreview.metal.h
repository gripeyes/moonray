// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeSurface.h"

namespace moonray {
namespace native {

constant bool kOutputPreview = kExtraFeatures & EXTRA_OUTPUT_PREVIEW;

inline float3 fastPreviewColor(const device Frame& frame, thread const Hit& hit, float3 direction)
{
    switch (frame.maxDepthOrPreviewMode) {
    case PREVIEW_NORMALS: return .5f * hit.ng + .5f;
    case PREVIEW_SHADING_NORMALS: return .5f * hit.n + .5f;
    case PREVIEW_FACING_RATIO: return abs(dot(-direction, hit.n));
    case PREVIEW_INVERSE_FACING_RATIO: return 1.f - abs(dot(-direction, hit.n));
    case PREVIEW_UVS: return float3(hit.st, 0.f);
    default: return 0.f;
    }
}

} // namespace native
} // namespace moonray
