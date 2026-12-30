// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by NativeSurface.h inside moonray::native.
inline float3 noiseTableVector(const device float* table)
{
    return float3(table[0], table[1], table[2]);
}

inline int noisePerm(const device float* table, int i)
{
    return int(table[kNoiseEntry * (i & (kNoiseTableSize - 1))]);
}

inline float noiseLerp(float a, float b, float t)
{
    return (b - a) * t + a;
}

// Classic MoonRay Perlin lattice with the uploaded CPU permutation and gradients.
inline float noiseLattice(const device float* table, float3 p)
{
    const float3 base = floor(p);
    const int3 cell = int3(base) & (kNoiseTableSize - 1);
    const float3 f = p - base;
    const float3 w = f * f * (3.f - 2.f * f);
    float planes[2];
    for (int z = 0; z < 2; ++z) {
        const int iz = noisePerm(table, cell.z + z);
        float rows[2];
        for (int y = 0; y < 2; ++y) {
            const int iy = noisePerm(table, cell.y + y + iz);
            const int i0 = noisePerm(table, cell.x + iy);
            const int i1 = noisePerm(table, cell.x + 1 + iy);
            const float3 delta = f - float3(0.f, float(y), float(z));
            const float v0 = dot(noiseTableVector(table + kNoiseEntry * i0 + 1), delta);
            const float v1 = dot(noiseTableVector(table + kNoiseEntry * i1 + 1), delta - float3(1.f, 0.f, 0.f));
            rows[y] = noiseLerp(v0, v1, w.x);
        }
        planes[z] = noiseLerp(rows[0], rows[1], w.y);
    }
    return noiseLerp(planes[0], planes[1], w.z);
}

inline float noiseBias(float value, float bias)
{
    if (bias == .5f || value <= 0.f || value >= 1.f) return value;
    if (bias <= 0.f) return 0.f;
    return pow(value, log(bias) * (1.f / log(.5f)));
}

inline float noiseGain(float value, float gain)
{
    if (gain == .5f) return value;
    if (value < .5f) return .5f * noiseBias(2.f * value, 1.f - gain);
    return 1.f - .5f * noiseBias(2.f - 2.f * value, 1.f - gain);
}

inline float noiseRawChannel(float level, const device float* table, float3 p, float2 fractal)
{
    const int octaves = int(ceil(max(0.f, level)));
    float scale = 1.f;
    float noise = 0.f;
    for (int i = 0; i < octaves; ++i) {
        if (i + 1 == octaves) scale *= 1.f - (float(octaves) - level);
        noise += noiseLattice(table, p) * scale;
        p *= fractal.x;
        scale *= fractal.y;
    }

    return (noise + 1.f) * .5f;
}

inline float noiseChannel(const device float* settings, const device float* table,
                          const device MapInstruction& op, float3 p)
{
    const float2 fractal = float2(settings[NOISE_LACUNARITY], settings[NOISE_PERSISTENCE]);
    const float raw = noiseRawChannel(settings[NOISE_LEVEL], table, p, fractal);
    float value = noiseGain(noiseBias(raw, settings[NOISE_BIAS]), settings[NOISE_GAIN]);
    if (op.flags & MAP_NOISE_INVERT) value = 1.f - value;
    if (op.flags & MAP_NOISE_SMOOTH) {
        const float t = saturate((value - op.thresholdMin) / (op.thresholdMax - op.thresholdMin));
        value = t * t * (3.f - 2.f * t);
    }
    return value * op.amount;
}

#include "NativeNoiseDomain.metal.h"

inline float3 noisePosition(const device float* settings, const device float* table,
                            const device MapInstruction& op, thread const GraphContext& ctx,
                            thread const float3* results)
{
    float3 p = ctx.position;
    if (op.lowerInput == NOISE_TEXTURE) p = float3(ctx.st, 0.f);
    if (op.lowerInput == NOISE_INPUT ||
        ((kExtraFeatures & EXTRA_NOISE_REFERENCE) && op.lowerInput == NOISE_REFERENCE))
        p = results[op.amountInput];
    const float2 domain = noiseDomainControls(settings, op, results);
    if ((kExtraFeatures & EXTRA_NOISE_DOMAIN) &&
        (op.lowerInput == NOISE_TRANSFORMED || op.lowerInput == NOISE_TRANSFORMED_REFERENCE)) {
        p = results[op.amountInput];
    } else {
        p *= domain.x;
        p = p.x * noiseTableVector(settings + NOISE_BASIS_X) +
            p.y * noiseTableVector(settings + NOISE_BASIS_Y) +
            p.z * noiseTableVector(settings + NOISE_BASIS_Z) +
            noiseTableVector(settings + NOISE_TRANSLATE);
    }
    if (domain.y != 0.f) p += noiseLattice(table, p) * domain.y;

    return p;
}

inline float3 evaluateMapNoise(const device Frame& frame, const device MapInstruction& op,
                               thread const GraphContext& ctx, thread const float3* results)
{
    const device float* settings = frame.curves + op.input.texture;
    const device float* table = settings + NOISE_FIRST_TABLE;
    const float3 p = noisePosition(settings, table, op, ctx, results);
    const float r = noiseChannel(settings, table, op, p);
    if (op.flags & MAP_NOISE_RGB) {
        constexpr int tableFloats = kNoiseTableSize * kNoiseEntry;
        return float3(r, noiseChannel(settings, table + tableFloats, op, p),
                         noiseChannel(settings, table + 2 * tableFloats, op, p));
    }
    const float3 a = results[op.colorA];
    return (results[op.colorB] - a) * r + a;
}
