// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float noiseRemap(float value, float3 controls, float2 edges, uint flags)
{
    value = noiseGain(noiseBias(value, controls.y), controls.z);
    if (flags & MAP_NOISE_INVERT) value = 1.f - value;
    if (flags & MAP_NOISE_SMOOTH) {
        const float t = saturate((value - edges.x) / max(kMapEpsilon, edges.y - edges.x));
        value = t * t * (3.f - 2.f * t);
    }
    return value * controls.x;
}

inline float3 evaluateRemappedNoise(const device Frame& frame, const device MapInstruction& op,
                                    thread const GraphContext& ctx, thread const float3* results)
{
    const device float* settings = frame.curves + op.input.texture;
    const device float* table = settings + NOISE_FIRST_TABLE;
    const float3 p = noisePosition(settings, table, op, ctx, results);
    const float3 controls = results[op.upperInput];
    const float2 edges = op.noiseEdgesInput >= 0 ? results[op.noiseEdgesInput].xy : float2(0.f);
    const float r = noiseRemap(noiseRawChannel(settings, table, p), controls, edges, op.flags);
    if (op.flags & MAP_NOISE_RGB) {
        constexpr int tableFloats = kNoiseTableSize * kNoiseEntry;
        return float3(r,
            noiseRemap(noiseRawChannel(settings, table + tableFloats, p), controls, edges, op.flags),
            noiseRemap(noiseRawChannel(settings, table + 2 * tableFloats, p), controls, edges, op.flags));
    }
    const float3 a = results[op.colorA];
    return (results[op.colorB] - a) * r + a;
}
