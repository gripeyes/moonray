// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included inside moonray::native. CPU Glitter::createLobes builds up to
// four discrete reflectors followed by stochastic and dense reflectors.
constant constexpr uint kGlitterMacroCount = 4;

struct GlitterMacroLobe
{
    float3 color;
    float roughness;
    float weight;
    uint id;
};

struct GlitterLobes
{
    GlitterMacroLobe macro[kGlitterMacroCount];
    uint macroCount;
    uint microOffset;
    uint microCount;
    float microWeight;
    float3 denseColor;
    float denseWeight;
};

inline float glitterCoverage(float2 flakeSize, float2 frequency, float density)
{
    const float size = min(dot(flakeSize, frequency) * density, 1.1277f);
    const float squared = size * size;
    return saturate(size < .4f ? -.0382308f * size + 1.230008f * squared :
                    .030076f - .6612578f * size + 3.313868f * squared - 1.7856762f * size * squared);
}

inline float2 glitterTextureUV(float2 uv, uint id, float orientation,
                               const device float* randoms)
{
    const float u = randoms[(29u * id) & (kGlitterStyleTableSize - 1)];
    const float angle = (u - .5f) * (2.f * kPi) * orientation;
    const float sine = sin(angle), cosine = cos(angle);
    return .5f * (float2(uv.x * cosine - uv.y * sine, uv.x * sine + uv.y * cosine) + 1.f);
}

inline float3 glitterRgbToHsv(float3 rgb)
{
    const float value = max(rgb.x, max(rgb.y, rgb.z));
    const float chroma = value - min(rgb.x, min(rgb.y, rgb.z));
    if (abs(value) < kGlitterEpsilon) return float3(0.f, 0.f, value);
    float hue = 0.f;
    if (abs(chroma) >= kGlitterEpsilon) {
        const float h = value == rgb.x ? (rgb.y - rgb.z) / chroma :
                        value == rgb.y ? 2.f + (rgb.z - rgb.x) / chroma :
                                         4.f + (rgb.x - rgb.y) / chroma;
        hue = fract(h / 6.f);
    }
    return float3(hue, chroma / value, value);
}

inline float3 glitterHsvToRgb(float3 hsv)
{
    const float3 hue = fract(hsv.x + float3(0.f, 2.f / 3.f, 1.f / 3.f));
    return hsv.z * mix(float3(1.f), saturate(abs(6.f * hue - 3.f) - 1.f), hsv.y);
}

inline float3 glitterVaryColor(float3 color, float3 variation, uint id, const device float* randoms)
{
    if (all(abs(variation) < kGlitterEpsilon)) return color;
    constexpr uint tableModulo = kGlitterStyleTableSize - 1;
    const float3 randomValue(randoms[id % tableModulo] - .5f,
                             2.f * randoms[(id + 1) % tableModulo] - 1.f,
                             2.f * randoms[(id + 2) % tableModulo] - 1.f);
    const float3 hsv = glitterRgbToHsv(color) + variation * randomValue;
    return glitterHsvToRgb(float3(fract(hsv.x), saturate(hsv.yz)));
}

inline GlitterLobes planGlitterLobes(thread const GlitterFlake* flakes, uint count,
                                     thread const float3* styleColors, float2 roughness,
                                     thread const float3* macroTextures, float3 variation,
                                     const device float* randoms, float mask, float coverage,
                                     float microfacetBlend)
{
    GlitterLobes result{};
    const uint macroCount = min(count, kGlitterMacroCount);
    if (!kGlitter || !macroCount) return result;

    float visibility = 0.f;
    float weights[kGlitterMacroCount];
    uint full = macroCount;
    for (uint i = 0; i < macroCount; ++i) {
        weights[i] = flakes[i].weight * dot(macroTextures[i], float3(.299f, .587f, .114f));
        visibility += weights[i];
        if (full == macroCount && weights[i] >= 1.f - kGlitterEpsilon) full = i;
    }

    float3 macroColor = 0.f;
    if (visibility > .1f) {
        const uint single = macroCount == 1 ? 0u : full;
        if (single < macroCount) {
            const GlitterFlake flake = flakes[single];
            const float3 color = glitterVaryColor(styleColors[flake.style] * macroTextures[single],
                                                  variation, flake.id, randoms);
            if (any(abs(color) >= kGlitterEpsilon)) {
                const float weight = macroCount == 1 ? weights[0] : 1.f;
                result.macro[0] = {color, roughness[flake.style], mask * weight, flake.id};
                result.macroCount = 1;
                return result;
            }
        }

        const float scale = (count > macroCount ? coverage : 1.f) /
                            (visibility >= 1.f - kGlitterEpsilon ? visibility : 1.f);
        for (uint i = 0; i < macroCount; ++i) {
            const GlitterFlake flake = flakes[i];
            const float3 color = glitterVaryColor(styleColors[flake.style] * macroTextures[i],
                                                  variation, flake.id, randoms);
            if (all(abs(color) < kGlitterEpsilon)) continue;
            result.macro[result.macroCount++] = {color, roughness[flake.style], mask * scale * weights[i], flake.id};
            macroColor += color;
        }
    }

    if (visibility >= 1.f - kGlitterEpsilon || count == macroCount) return result;
    if (visibility >= .9f) {
        if (visibility < .99f && any(abs(macroColor) >= kGlitterEpsilon)) {
            result.denseColor = macroColor / float(macroCount);
            result.denseWeight = mask * coverage * (1.f - visibility);
        }
        return result;
    }

    result.microOffset = macroCount;
    result.microCount = count - macroCount;
    const float remainder = 1.f - visibility;
    result.microWeight = mask * coverage * saturate((1.f - microfacetBlend) * remainder);
    if (result.microWeight > 0.f) {
        for (uint i = macroCount; i < count; ++i) {
            const float3 base = styleColors[flakes[i % macroCount].style];
            result.denseColor += glitterVaryColor(base, variation, flakes[i].id, randoms);
        }
        result.denseColor /= float(result.microCount);
    }
    if (any(abs(result.denseColor) >= kGlitterEpsilon)) {
        result.denseWeight = mask * coverage * saturate(microfacetBlend * remainder);
    }
    return result;
}
