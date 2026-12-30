// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3 vdbTemperature(const device float* channels, float3 p)
{
    float3 temperature;
    for (uint c = 0; c < 3; ++c) {
        temperature[c] = sparseSample(channels + as_type<uint>(channels[c]), p, 0u);
    }
    return temperature;
}
