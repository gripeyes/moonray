// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kUsdMappedIor = (kExtraFeatures & EXTRA_USD_MAPPED_IOR) != 0;

struct SurfaceIndices
{
    float primary, glass, coat;
};

inline SurfaceIndices usdSurfaceIndices(const device Frame& frame, const device Tile* tiles,
                                const device Material& material, thread const GraphContext& ctx)
{
    // USD Preview uses the same authored IOR for reflection, transmission and clearcoat.
    if (kUsdMappedIor && material.usdIor.texture != -1) {
        const float index = max(average(evaluate(frame, tiles, material.usdIor, ctx)), kLightEpsilon);
        return {index, index, index};
    }
    return {material.ior, material.glassIor, material.coatIor};
}
