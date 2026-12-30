// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3 filterLight(const device Frame& frame, const device Tile* tiles, uint first,
                          float3 p, thread const LightSample& sample, uint diffuse, uint specular,
                          const device Light& light, float time, Random rng)
{
    if (kExtraFeatures & EXTRA_DEEP_LIGHT_FILTERS) {
        return filterLightWithStack<kWideFilterRegisters>(frame, tiles, first, p, sample,
                                                         diffuse, specular, light, time, rng);
    }
    return filterLightWithStack<kFilterRegisters>(frame, tiles, first, p, sample,
                                                 diffuse, specular, light, time, rng);
}
