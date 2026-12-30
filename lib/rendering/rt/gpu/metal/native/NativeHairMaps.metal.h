// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float hairMapBias(float x, float bias)
{
    if (bias == 0.5f || x <= 0.f || x >= 1.f) return x;
    if (bias <= 0.f) return 0.f;
    return pow(x, log(bias) * (1.f / log(0.5f)));
}

inline float hairMapGain(float x, float gain)
{
    if (gain == 0.5f) return x;
    return x < 0.5f ? 0.5f * hairMapBias(2.f * x, 1.f - gain) :
                     1.f - 0.5f * hairMapBias(2.f - 2.f * x, 1.f - gain);
}

inline float3 evaluateHairMap(const device MapInstruction& op, float s,
                              const thread float3* results)
{
    if (op.operation == MAP_HAIR_COLUMN) {
        const float scatter = results[op.amountInput].x;
        return abs(scatter + 1.f) < FLOAT_EPSILON ? float3(0.f) : float3(scatter, s, 0.f);
    }
    const float weight = hairMapGain(hairMapBias(s, 1.f - results[op.lowerInput].x),
                                     results[op.upperInput].x);
    return (results[op.colorA] * (1.f - weight) + results[op.colorB] * weight) *
           results[op.amountInput];
}
