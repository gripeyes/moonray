// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kUsdMappedParameters = (kExtraFeatures & EXTRA_USD_MAPPED_PARAMETERS) != 0;

struct SurfaceIndices
{
    float primary, glass, coat;
};

inline SurfaceIndices usdSurfaceIndices(const device Frame& frame, const device Tile* tiles,
                                const device Material& material, thread const GraphContext& ctx)
{
    // USD Preview uses the same authored IOR for reflection, transmission and clearcoat.
    if (kUsdMappedParameters && material.usdIor.texture != -1) {
        const float index = max(average(evaluate(frame, tiles, material.usdIor, ctx)), kLightEpsilon);
        return {index, index, index};
    }
    return {material.ior, material.glassIor, material.coatIor};
}

inline bool usdUsesCutout(const device Frame& frame, const device Tile* tiles,
                          const device Material& material, thread const GraphContext& ctx)
{
    return kUsdMappedParameters && material.usdMappedOpacityThreshold &&
           saturate(average(evaluate(frame, tiles, material.usdOpacityThreshold, ctx))) > 0.f;
}

inline float usdMappedPresence(const device Frame& frame, const device Tile* tiles,
                               const device Material& material, thread const GraphContext& ctx)
{
    const float rawOpacity = average(evaluate(frame, tiles, material.presence, ctx));
    const float threshold = average(evaluate(frame, tiles, material.usdOpacityThreshold, ctx));
    return rawOpacity >= threshold ? 1.f : 0.f;
}
