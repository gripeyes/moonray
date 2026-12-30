// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included inside moonray::native after map evaluation and Glitter planning.
#include "NativeGlitterColorTables.h"

inline float3 glitterAverageBase(thread const float3* colors, float2 size, float2 frequency)
{
    if (abs(frequency.x) < kGlitterEpsilon) return colors[1];
    if (abs(frequency.y) < kGlitterEpsilon) return colors[0];
    const float2 coverage = size * size * frequency;
    if (coverage.x + coverage.y <= 0.f) return 0.f;
    float t = coverage.y / (coverage.x + coverage.y);
    if (t <= 0.f) return colors[0];
    if (t >= 1.f) return colors[1];
    const float3 a = glitterRgbToHsv(colors[0]), b = glitterRgbToHsv(colors[1]);
    float low = a.x, high = b.x;
    if (low > high) {
        low = b.x;
        high = a.x;
        t = 1.f - t;
    }
    const float hue = high - low > .5f ? fmod(mix(low + 1.f, high, t), 1.f) : mix(low, high, t);
    return glitterHsvToRgb(float3(hue, mix(a.y, b.y, t), a.z));
}

inline float glitterColorFactor(constant const float (*table)[100], float hue, float variation)
{
    const int2 lo = int2(hue, variation);
    const int2 hi = min(lo + 1, int2(15, 99));
    const float2 amount = float2(hue, variation) - float2(lo);
    return mix(mix(table[lo.x][lo.y], table[lo.x][hi.y], amount.y),
               mix(table[hi.x][lo.y], table[hi.x][hi.y], amount.y), amount.x);
}

inline float3 glitterAverageColor(float3 base, float3 variation, float coverage)
{
    if (all(abs(variation) < kGlitterEpsilon)) return base;
    float3 hsv = glitterRgbToHsv(base);
    const float turn = fmod(hsv.x, .3333f) / .3333f;
    const float hue = 30.f * min(turn, 1.f - turn);
    const float shift = 99.f * saturate(variation.x);
    const float saturation = hsv.y * glitterColorFactor(kGlitterHueSaturation, hue, shift);
    const float value = hsv.z * glitterColorFactor(kGlitterHueValue, hue, shift);
    return glitterHsvToRgb(float3(hsv.x, saturation, mix(hsv.z * coverage, value, hsv.y)));
}

inline float3 glitterPattern(const device Frame& frame, const device Tile* tiles,
                             const device GlitterData& data, const thread GlitterFlake& flake,
                             const device float* randoms)
{
    const float r = randoms[(7u * flake.id) & (kGlitterStyleTableSize - 1)];
    const int texture = r <= data.textureCdf[0] ? data.texture[0] :
                        r <= data.textureCdf[1] ? data.texture[1] : -1;
    if (texture < 0) return 1.f;
    const float2 uv = glitterTextureUV(flake.uv, flake.id, data.orientationRandomness, randoms);
    return sampleTexture(frame, tiles, texture, uv, float2(0.f));
}

inline GlitterLobes planGlitterAtSurface(const device Frame& frame, const device Tile* tiles,
                                         const device GlitterData& data, thread const GraphContext& ctx,
                                         float3 smooth, bool hifi,
                                         thread GlitterFlake* flakes, thread GlitterMicroflake& micro,
                                         thread bool& additive)
{
    additive = false;
    const float mask = saturate(average(evaluate(frame, tiles, data.mask, ctx)));
    if (mask < kGlitterEpsilon) return GlitterLobes{};
    const float density = average(evaluate(frame, tiles, data.density, ctx));
    GlitterFootprint footprint;
    if (!makeGlitterSurfaceFootprint(frame, data, ctx, smooth, density, footprint)) return GlitterLobes{};

    float2 frequency, size;
    float3 colors[2], variation;
    for (uint i = 0; i < 2; ++i) {
        frequency[i] = average(evaluate(frame, tiles, data.frequency[i], ctx));
        size[i] = abs(frequency[i]) < kGlitterEpsilon ? 0.f : average(evaluate(frame, tiles, data.size[i], ctx));
        colors[i] = abs(frequency[i]) < kGlitterEpsilon ? 0.f : evaluate(frame, tiles, data.color[i], ctx);
    }
    for (uint i = 0; i < 3; ++i) variation[i] = average(evaluate(frame, tiles, data.hsv[i], ctx));

    const float coverage = glitterCoverage(size, frequency, density);
    if ((!hifi && data.approximateSecondary) || footprint.microfacetBlend >= 1.f - kGlitterEpsilon) {
        GlitterLobes result{};
        result.denseColor = glitterAverageColor(glitterAverageBase(colors, size, frequency), variation, coverage);
        result.denseWeight = mask * coverage;
        return result;
    }
    additive = hifi && data.layeringMode == 1;
    const GlitterWorleyTables table = glitterTables(frame.curves + data.tables);
    const float jitter = average(evaluate(frame, tiles, data.jitter, ctx));
    const uint count = gatherGlitter(table, footprint, data.seed, jitter, .5f * density * size, frequency, flakes);
    if (!count) return GlitterLobes{};

    float3 patterns[kGlitterMacroCount];
    const uint macroCount = min(count, kGlitterMacroCount);
    for (uint i = 0; i < macroCount; ++i) patterns[i] = glitterPattern(frame, tiles, data, flakes[i], table.styleRandoms);
    const GlitterLobes result = planGlitterLobes(flakes, count, colors, float2(data.roughness[0], data.roughness[1]),
                                                patterns, variation, table.styleRandoms, mask, coverage,
                                                footprint.microfacetBlend);
    if (result.microCount && result.microWeight > 0.f) {
        micro.normals = table.normals;
        micro.randoms = table.styleRandoms;
        micro.variation = variation;
        micro.flakes = flakes + result.microOffset;
        micro.count = result.microCount;
        micro.macroCount = macroCount;
        micro.width = max(.001f, square(data.flakeRandomness));
        micro.cosGamma = min(.999f, 1.f - square(data.roughness[0]));
        for (uint i = 0; i < macroCount; ++i) micro.macroColors[i] = colors[flakes[i].style];
    }
    return result;
}
