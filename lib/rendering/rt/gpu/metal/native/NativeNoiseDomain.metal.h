// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float2 noiseDomainControls(const device float* settings, const device MapInstruction& op,
                                  thread const float3* results)
{
    if ((kExtraFeatures & EXTRA_NOISE_DOMAIN) && (op.flags & MAP_NOISE_DOMAIN)) {
        const float2 domain = results[op.noiseDomainInput].xy;
        return float2(domain.x, abs(domain.y) > kMapEpsilon ? domain.y : 0.f);
    }
    return float2(settings[NOISE_FREQUENCY], settings[NOISE_DISTORTION]);
}
