// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Surface scattering of the native Metal renderer: the lobes MoonRay's
// BsdfBuilder makes for Dwa Base and the USD preview surface.

#pragma once

#include "../../../../shading/bsdf/CoatEscape.h"
#include "../../../../shading/bsdf/NormalFacets.h"
#include "../../../../shading/bsdf/PigmentCoat.h"
#include "../../../../shading/bsdf/DirectionalRoughness.h"
#include "../../../../shading/bsdf/Eon.h"
#include "../../../../shading/bsdf/GgxLayer.h"
#include "../../../../shading/bsdf/LayeredTransport.h"
#include "../../../../shading/bsdf/LtcSheen.h"
#include "../../../../shading/bsdf/VmfDiffuse.h"

namespace moonray {
namespace native {

constant uint kFeatures [[function_constant(0)]];
// Extra specialization groups: media 0-4, hair 5-9, materials 10-15,
// maps 16-20, emitters 21-25, outputs 26-29. High two bits are host-only.
constant uint kExtraFeatures [[function_constant(1)]];
constant bool kSpatialGraph = kFeatures & FEATURE_SPATIAL_GRAPH;
constant bool kAdjust = kFeatures & FEATURE_ADJUST;
constant bool kCorrection = kFeatures & FEATURE_COLOR_CORRECTION;
constant bool kMapPrograms = kFeatures & FEATURE_MAP_PROGRAMS;
constant bool kMapNoise = kFeatures & FEATURE_MAP_NOISE;
constant bool kIridescence = kFeatures & FEATURE_IRIDESCENCE;
constant bool kMapRamp = kFeatures & FEATURE_MAP_RAMP;
constant bool kGlitter = (kExtraFeatures & EXTRA_GLITTER) != 0;
constant bool kToon = (kExtraFeatures & EXTRA_TOON) != 0;

// ---- images

struct Tile
{
    texture2d<float> image;
};

inline float4 sampleTile(const device Tile* tiles, int index, float2 st, float mip, bool wrap)
{
    constexpr sampler repeating(coord::normalized, address::repeat, filter::linear, mip_filter::linear);
    constexpr sampler edge(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    return wrap ? tiles[index].image.sample(repeating, st, level(mip))
                : tiles[index].image.sample(edge, st, level(mip));
}

// Mirroring folds at the outside texel edge, duplicating the end texel.
// Keep black and periodic addressing in the sampler for bilinear seam taps.
inline float4 sampleUsdTile(const device Tile* tiles, int index, float2 st, float mip, uint flags)
{
    uint2 mode = (uint2(flags) >> uint2(TEXTURE_S_SHIFT, TEXTURE_T_SHIFT)) & 3u;
    if (any(mode == 3u)) {
        const bool2 mirrored = mode == 3u;
        st = select(st, 1.f - abs(2.f * fract(.5f * st) - 1.f), mirrored);
        mode = select(mode, uint2(1u), mirrored);
    }
    switch (3u * mode.x + mode.y) {
    case 0: {
        constexpr sampler tap(coord::normalized, s_address::clamp_to_zero, t_address::clamp_to_zero, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 1: {
        constexpr sampler tap(coord::normalized, s_address::clamp_to_zero, t_address::clamp_to_edge, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 2: {
        constexpr sampler tap(coord::normalized, s_address::clamp_to_zero, t_address::repeat, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 3: {
        constexpr sampler tap(coord::normalized, s_address::clamp_to_edge, t_address::clamp_to_zero, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 5: {
        constexpr sampler tap(coord::normalized, s_address::clamp_to_edge, t_address::repeat, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 6: {
        constexpr sampler tap(coord::normalized, s_address::repeat, t_address::clamp_to_zero, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    case 7: {
        constexpr sampler tap(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear, mip_filter::linear);
        return tiles[index].image.sample(tap, st, level(mip));
    }
    default: return sampleTile(tiles, index, st, mip, mode.x == 2u);
    }
}

inline float3 sampleTexture(const device Frame& frame, const device Tile* tiles,
                            int index, float2 st, float2 footprint)
{
    const device Texture& map = frame.textures[index];
    int tile = map.firstTile;
    if (map.tileCount) {
        const int2 cell = int2(floor(st));
        const int udim = cell.x + 10 * cell.y;
        if (cell.x < 0 || cell.x > 9 || udim < 0 || udim >= map.tileCount) return float3(map.fallback);
        tile += udim;
        st -= float2(cell);
        if (is_null_texture(tiles[tile].image)) return float3(map.fallback);
    }
    st -= float2(map.centerX, map.centerY);
    st = float2(st.x * map.rotationCos - st.y * map.rotationSin,
                st.x * map.rotationSin + st.y * map.rotationCos);
    st += float2(map.centerX, map.centerY);
    st = st * float2(map.scaleX, map.scaleY) + float2(map.offsetX, map.offsetY);
    st.y = 1.f - st.y;

    const float2 texels = footprint * abs(float2(map.scaleX, map.scaleY)) * float2(map.width, map.height);
    const float mip = max(0.f, log2(max(max(texels.x, texels.y), 1e-8f)) + map.mipBias);
    const float4 value = (map.flags & TEXTURE_USD_WRAP) ? sampleUsdTile(tiles, tile, st, mip, map.flags)
        : sampleTile(tiles, tile, st, mip, !map.tileCount && (map.flags & TEXTURE_WRAP));
    float3 color = map.flags & TEXTURE_ALPHA_ONLY ? float3(value.w) : value.xyz;
    if (map.flags & TEXTURE_ONE_CHANNEL) color = value[(map.flags >> TEXTURE_CHANNEL_SHIFT) & 3u];
    if (map.flags & TEXTURE_SATURATION) {
        const float y = dot(color, float3(.212671f, .715160f, .072169f));
        color = y + float3(map.saturation) * (color - y);
    }
    if (map.flags & TEXTURE_CONTRAST) {
        // ImageMap uses Nuke contrast at 18% grey, unlike ColorCorrectMap.
        const float3 positive = select(float3(1.f), color, color > 0.f);
        color = .18f * pow(positive / .18f, float3(map.contrast)) * select(color, float3(1.f), color > 0.f);
    }
    if (map.flags & TEXTURE_COLOR) {
        const float3 exponent = float3(map.exponent);
        color = select(pow(max(color, 0.f), exponent), color, (exponent == 1.f) | (color <= 0.f));
        color = color * float3(map.gain) + float3(map.offset);
    }
    return color;
}

// The scalar Moonshine shaders use scene_rdl2::math::sEpsilon.
constant float kMapEpsilon = 1.1920928955078125e-7f;

inline float3 mapHueShift(float3 rgb, float shift)
{
    if (abs(shift) <= kMapEpsilon) return rgb;
    const float top = max(rgb.r, max(rgb.g, rgb.b));
    const float chroma = top - min(rgb.r, min(rgb.g, rgb.b));
    if (abs(top) <= kMapEpsilon || abs(chroma / top) <= kMapEpsilon) return float3(top);

    float hue = 0.f;
    if (chroma > kMapEpsilon) {
        if (top == rgb.r) hue = (rgb.g - rgb.b) / chroma;
        else if (top == rgb.g) hue = 2.f + (rgb.b - rgb.r) / chroma;
        else hue = 4.f + (rgb.r - rgb.g) / chroma;
    }
    hue = fract(hue / 6.f + fmod(shift, 1.f));
    const float3 rgbUnit = clamp(abs(fract(hue + float3(0.f, 2.f / 3.f, 1.f / 3.f)) * 6.f - 3.f) - 1.f,
                                 0.f, 1.f);
    return top - chroma + chroma * rgbUnit;
}

inline float3 mapTmiScale(float3 b)
{
    const float intensity = exp2(b.b);
    const float red = (6.f * intensity + 2.f * b.g - 3.f * b.r) / 6.f;
    const float green = (3.f * intensity - 2.f * b.g) / 3.f;
    return float3(red, green, red + b.r);
}

inline float3 mapContrast(float3 value, float3 contrast)
{
    const float3 c = clamp(contrast, -1.f, 1.f);
    const float3 slope = 1.f / (1.f - select(max(c, 0.f), float3(.999f), c >= 1.f - kMapEpsilon));
    const float3 positive = slope * (value - .5f) + .5f;
    const float3 negative = (.5f - value) * -c + value;
    return select(select(positive, negative, c < 0.f), value, abs(c) <= kMapEpsilon);
}

inline float3 mapPower(float3 value, float3 exponent)
{
    const float3 magnitude = pow(abs(value), exponent);
    const bool3 negative = value < 0.f;
    const bool3 odd = fmod(abs(exponent), 2.f) == 1.f;
    const float3 result = select(magnitude, -magnitude, negative & odd);
    const float nanValue = as_type<float>(0x7fc00000u);
    return select(result, float3(nanValue), negative & (exponent != floor(exponent)));
}

inline float irisHue(float3 c);
inline float3 hueSpectrum(float h);

inline float3 blendComponents(float3 c, bool hsl)
{
    const float top = maxOf(c), low = -maxOf(-c);
    const float v = hsl ? .5f * (top + low) : top;
    const float scale = hsl ? 1.f - abs(2.f * v - 1.f) : top;
    return float3(irisHue(c), abs(scale) > kMapEpsilon ? (top - low) / scale : 0.f, v);
}

inline float3 evaluateMapOperation(const device MapInstruction& op, thread const float3* results)
{
    const float3 a = results[op.colorA];
    const float3 b = results[op.colorB];
    switch (op.operation) {
    case MAP_MULTI_CHANNEL: {
        // Moonshine categorizes by squared rejection from seven RGB axes.
        // Ties use the first axis within the ISPC equality tolerance.
        const float3 c = saturate(a);
        const float white = (c.x + c.y + c.z) / 3.f;
        const float3 pair = (c.yzx + c.zxy) * .5f;
        const float3 primary = c.yzx * c.yzx + c.zxy * c.zxy;
        const float3 u = c.yzx - pair, v = c.zxy - pair;
        const float3 secondary = c * c + u * u + v * v;
        const float3 delta = c - white;
        const float d[7] = {primary.x, primary.y, primary.z, secondary.x, secondary.y, secondary.z, dot(delta, delta)};
        float first = 1.f, second = 1.f;
        for (int i = 0; i < 7; ++i) {
            second = min(second, max(first, d[i]));
            first = min(first, d[i]);
        }
        if (first + second <= 1.e-6f) return float3(0.f);
        for (int i = 0; i < 7; ++i) {
            if (abs(first - d[i]) > 1.e-6f) continue;
            if (i != op.lowerInput) break;
            const float projected = i < 3 ? c[i] : i < 6 ? pair[i - 3] : white;
            const float weight = second / (first + second);
            const float result = weight * projected;
            if (1.f - result <= saturate(b.x)) return float3(result);
            break;
        }
        return float3(0.f);
    }
    case MAP_MX_CONSTANT:
    case MAP_PASS: return a;
    case MAP_MX_CONTRAST: return (a - b) * max(0.f, results[op.amountInput]) + b;
    case MAP_MX_LUMA: return float3(dot(a, b));
    case MAP_MX_SATURATE: return mix(float3(dot(a, b)), a, results[op.amountInput].x);
    case MAP_MX_SMOOTHSTEP: {
        const float3 hi = results[op.amountInput];
        const float3 t = saturate((a - b) / select(hi - b, float3(1.f), hi == b));
        return select(t * t * (3.f - 2.f * t), float3(0.f), hi == b);
    }
    case MAP_MX_REMAP: {
        const float3 inHigh = results[op.amountInput];
        const float3 outLow = results[op.lowerInput];
        const float3 outHigh = results[op.upperInput];
        const float3 gamma = results[op.gammaInput];
        const bool3 degenerate = inHigh == b;
        float3 t = (a - b) / select(inHigh - b, float3(1.f), degenerate);
        const bool3 applyGamma = (t > 0.f) & (gamma != 1.f) & !degenerate;
        const float3 powered = pow(select(float3(1.f), t, applyGamma),
                                   1.f / select(float3(1.f), gamma, applyGamma));
        t = select(t, powered, applyGamma);
        if (op.flags & MAP_MIX_CLAMP) t = saturate(t);
        return select(outLow + t * (outHigh - outLow), outLow, degenerate);
    }
    case MAP_MX_IFEQUAL: case MAP_MX_IFGREATER: case MAP_MX_IFGREATEREQ: {
        const float left = results[op.lowerInput].x;
        const float right = results[op.upperInput].x;
        const bool takeFirst = op.operation == MAP_MX_IFEQUAL ? left == right :
                               op.operation == MAP_MX_IFGREATER ? left > right : left >= right;
        return takeFirst ? a : b;
    }
    case MAP_MX_MIX: case MAP_MX_PLUS: case MAP_MX_MINUS: case MAP_MX_DIFFERENCE:
    case MAP_MX_OVERLAY: case MAP_MX_SCREEN: case MAP_MX_BURN: case MAP_MX_DODGE: {
        // a is background. MaterialX clamps negative colors after mixing,
        // but preserves signed vector components.
        float3 v = b;
        switch (op.operation) {
        case MAP_MX_PLUS: v = a + b; break;
        case MAP_MX_MINUS: v = a - b; break;
        case MAP_MX_DIFFERENCE: v = abs(a - b); break;
        case MAP_MX_OVERLAY: v = select(1.f - 2.f * (1.f - a) * (1.f - b), 2.f * a * b, a < .5f); break;
        case MAP_MX_SCREEN: v = 1.f - (1.f - a) * (1.f - b); break;
        case MAP_MX_BURN: v = select(1.f - (1.f - a) / b, float3(0.f), b < kMapEpsilon); break;
        case MAP_MX_DODGE: v = select(a / (1.f - b), float3(0.f), abs(1.f - b) < kMapEpsilon); break;
        default: break;
        }
        v = mix(a, v, results[op.amountInput]);
        return op.lowerInput ? max(0.f, v) : v;
    }
    case MAP_PACK: return float3(a.x, b.x, results[op.amountInput].x);
    case MAP_DWA_MIX: {
        float x = max(0.f, average(results[op.amountInput]) * op.amount);
        if (op.thresholdMax >= 0.f) {
            if (op.thresholdMax == 1.f) x = floor(x);
            else if (op.thresholdMax == 2.f) x = floor(x + .5f);
            else if (op.thresholdMax == 3.f) x -= sin(2.f * kPi * x) / (2.f * kPi);
            if (abs(round(x) - x) < .001f) x = round(x);
        }
        // Completed intervals yield their right endpoint. Later intervals
        // leave this result alone. Only one interval mixes parameters.
        const float t = saturate(x - op.thresholdMin);
        if (t <= 0.f) return a;
        if (t >= 1.f) return b;
        if (op.lowerInput >= 0) {
            if (maxOf(abs(results[op.lowerInput])) <= kMapEpsilon) return b;
            if (maxOf(abs(results[op.upperInput])) <= kMapEpsilon) return a;
        }
        if (!(op.flags & (MAP_DWA_HSV | MAP_DWA_HSL))) return mix(a, b, t);
        const bool hsl = op.flags & MAP_DWA_HSL;
        const float3 v = mix(blendComponents(a, hsl), blendComponents(b, hsl), t);
        const float chroma = v.y * (hsl ? 1.f - abs(2.f * v.z - 1.f) : v.z);
        return (v.z - (hsl ? .5f : 1.f) * chroma) + chroma * hueSpectrum(v.x);
    }
    case MAP_MIX: {
        const float amount = op.amountInput >= 0 ? results[op.amountInput].x : op.amount;
        if (abs(amount) <= kMapEpsilon) return a;
        const float3 mixed = abs(amount - 1.f) <= kMapEpsilon ? b : (b - a) * amount + a;
        return op.flags & MAP_MIX_CLAMP ? max(min(mixed, op.thresholdMax), op.thresholdMin) : mixed;
    }
    case MAP_MX_CLAMP: {
        const float3 hi = results[op.amountInput];
        return select(select(a, hi, a > hi), b, a < b);
    }
    case MAP_GAIN_OFFSET: return a * b + results[op.amountInput];
    case MAP_SATURATION: {
        const float luma = dot(a, float3(.212671f, .715160f, .072169f));
        return (a - luma) * b + luma;
    }
    case MAP_GAMMA: return select(a, pow(max(a, 0.f), 1.f / max(b, kMapEpsilon)), a > 0.f);
    case MAP_CONTRAST: return mapContrast(a, b);
    case MAP_HUE: return mapHueShift(a, b.x);
    case MAP_TMI: return a * mapTmiScale(b);
    case MAP_ADD: return a + b;
    case MAP_SUBTRACT: return a - b;
    case MAP_MULTIPLY: return a * b;
    case MAP_DIVIDE: return a / b;
    case MAP_POWER: return mapPower(a, b);
    case MAP_OP_DIVIDE: return a / max(b, 1e-6f);
    case MAP_OP_POWER: return pow(max(a, kMapEpsilon), b);
    case MAP_MINIMUM: return min(a, b);
    case MAP_MAXIMUM: return max(a, b);
    case MAP_ABS: return abs(a);
    case MAP_FLOOR: return floor(a);
    case MAP_CEIL: return ceil(a);
    case MAP_MODULO: return fmod(a, b);
    case MAP_CROSS: return cross(a, b);
    case MAP_DOT: return float3(dot(a, b));
    case MAP_NORMALIZE: return dot(a, a) <= 1e-12f ? float3(0.f) : normalize(a);
    case MAP_OVERLAY: return saturate(select(1.f - 2.f * (1.f - a) * (1.f - b), 2.f * a * b, b < .5f));
    case MAP_SCREEN: return saturate(1.f - (1.f - a) * (1.f - b));
    case MAP_OP_MODULO: return fmod(a, max(b, 1e-5f));
    case MAP_LENGTH: return float3(length(a));
    case MAP_MX_SIGN: return sign(a);
    case MAP_MX_TAN: return tan(a);
    case MAP_MX_ASIN: return asin(a);
    case MAP_MX_ACOS: return acos(a);
    case MAP_MX_SQRT: return sqrt(a);
    case MAP_MX_LN: return log(a);
    case MAP_MX_EXP: return exp(a);
    case MAP_MX_ATAN2: return atan2(a, b);
    case MAP_MX_SAFEPOWER: return select(pow(abs(a), b), -pow(abs(a), b), a < 0.f);
    case MAP_MX_DISTANCE: return float3(distance(a, b));
    case MAP_MX_REFLECT: return reflect(a, b);
    case MAP_SINE: return sin(a);
    case MAP_COSINE: return cos(a);
    case MAP_ROUND: return round(a);
    case MAP_ACOS: return acos(clamp(a, -1.f + 1e-6f, 1.f - 1e-6f));
    case MAP_LT: return select(float3(0.f), float3(1.f), a < b);
    case MAP_LE: return select(float3(0.f), float3(1.f), a <= b);
    case MAP_GT: return select(float3(0.f), float3(1.f), a > b);
    case MAP_GE: return select(float3(0.f), float3(1.f), a >= b);
    case MAP_EQ: return select(float3(0.f), float3(1.f), abs(a - b) <= op.amount);
    case MAP_NE: return select(float3(0.f), float3(1.f), abs(a - b) > op.amount);
    case MAP_AND: return select(float3(0.f), float3(1.f), (a != 0.f) & (b != 0.f));
    case MAP_OR: return select(float3(0.f), float3(1.f), (a != 0.f) | (b != 0.f));
    case MAP_NOT: return select(float3(0.f), float3(1.f), a == 0.f);
    case MAP_XOR: return float3(int3(a) ^ int3(b));
    case MAP_SHL: return float3(int3(a) << (int3(b) & 31));
    case MAP_SHR: return float3(int3(a) >> (int3(b) & 31));
    case MAP_BIT_AND: return float3(int3(a) & int3(b));
    case MAP_BIT_OR: return float3(int3(a) | int3(b));
    case MAP_VECTOR_EQ: return float3(length(a - b) <= op.amount ? 1.f : 0.f);
    case MAP_VECTOR_NE: return float3(length(a - b) > op.amount ? 1.f : 0.f);
    case MAP_FRACTION: return fract(a);
    default: return float3(0.f);
    }
}

struct Hit
{
    float3 position, ng, n, dpds, dpdt, wo, motion;
    float3 dnds, dndt;
    float2 st, footprint;
    float2 signedDx = 0.f, signedDy = 0.f;
    float2 stEdge1 = 0.f, stEdge2 = 0.f;
    bool polygon = false;
    float distance;
    float time;
    float edgeDistance2;
    float shadowEpsilon;
    float curveEpsilon;
    float curveScatterTag;
    bool curveHit;
    uint overrides[MLI_MAX_LEVELS_COUNT];
    uint overrideCount;
    uint mesh;
    uint corner;
    float3 weights;
    int assignment;
    bool entering;
    float side;
};

// Rows are stored innermost first. Resolve from the parent toward the
// prototype, matching the CPU's child-to-parent assignment order.
inline const device float* instanceValue(const device Frame& frame, thread const Hit& hit,
                                        uint offset, uint channels)
{
    for (uint i = hit.overrideCount; i; --i) {
        const device float* row = frame.attributes + hit.overrides[i - 1] + 2 * offset;
        if (row[0] != 0.f) return row + channels;
    }
    return nullptr;
}

inline float3 readPrimvar(const device Frame& frame, thread const Hit& hit, uint offset, uint channels)
{
    float3 result = 0.f;
    const device float* value = instanceValue(frame, hit, offset, channels);
    if (value) {
        for (uint c = 0; c < channels; ++c) result[c] = value[c];
    } else if ((kExtraFeatures & EXTRA_CURVES) && hit.curveHit) {
        result.x = hit.curveScatterTag;
    } else {
        const device Mesh& mesh = frame.meshes[hit.mesh];
        const uint stride = mesh.attributeStride;
        const device float* attribute = frame.attributes + mesh.firstAttribute + offset +
                                        (hit.corner - mesh.firstCorner) * stride;
        for (uint c = 0; c < channels; ++c) {
            float3 at(attribute[c], attribute[c + stride], attribute[c + 2 * stride]);
            if (mesh.attributeStep) {
                const device float* end = attribute + mesh.attributeStep;
                const float3 close(end[c], end[c + stride], end[c + 2 * stride]);
                // Equal values include the missing-attribute infinity sentinel.
                at = select(mix(at, close, hit.time), at, at == close);
            }
            result[c] = at.x == at.y && at.y == at.z ? at.x : dot(at, hit.weights);
        }
    }
    return result;
}

// Render-space state at the current evaluation point. During a walk P
// changes at every proposed collision, while st and its footprint stay fixed.
struct GraphContext {
    float2 st, footprint;
    float3 position, normal, geometric, dpds, dpdt, wo;
    thread const Hit* hit;
    float2 signedDx, signedDy;
};

#include "NativeHairMaps.metal.h"
#include "NativeHairWrappers.metal.h"
#include "NativeToonMap.h"
#include "NativeMapNoise.h"
#include "NativeNoiseRemap.metal.h"
#include "NativeNoiseReference.metal.h"
#include "NativeNoiseTransform.metal.h"
#include "NativeMapTriplanar.h"
#include "NativeRampColor.metal.h"
#include "NativeMaterialXChannel.metal.h"
#include "NativeInstanceMap.metal.h"
#include "NativeChannelMaps.metal.h"

inline float3 rampColor(const device float* point)
{
    return float3(point[RAMP_RED], point[RAMP_GREEN], point[RAMP_BLUE]);
}

inline float3 rampSlope(const device float* point)
{
    return float3(point[RAMP_SLOPE_RED], point[RAMP_SLOPE_GREEN], point[RAMP_SLOPE_BLUE]);
}

inline float3 evaluateRampSpan(const device float* first, int count, float t)
{
    int lo = 0, hi = count - 1;
    if (t < first[RAMP_POSITION]) return rampColor(first);
    if (t > first[hi * RAMP_POINT_SIZE + RAMP_POSITION]) return rampColor(first + hi * RAMP_POINT_SIZE);
    // At the last position itself RampControl still uses the last span.
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (first[mid * RAMP_POINT_SIZE + RAMP_POSITION] > t) hi = mid;
        else lo = mid;
    }

    const device float* left = first + lo * RAMP_POINT_SIZE;
    const device float* right = first + hi * RAMP_POINT_SIZE;
    const float3 a = rampColor(left), b = rampColor(right);
    const float width = right[RAMP_POSITION] - left[RAMP_POSITION];
    if (abs(width) <= kMapEpsilon) return a;
    t = (t - left[RAMP_POSITION]) / width;

    switch (int(left[RAMP_INTERPOLATION])) {
    case RAMP_STEP:
        return a;
    case RAMP_EXPONENTIAL_UP:
        t *= t;
        break;
    case RAMP_EXPONENTIAL_DOWN:
        t = 1.f - (1.f - t) * (1.f - t);
        break;
    case RAMP_SMOOTH:
        t = sin(t * (.5f * kPi));
        break;
    case RAMP_CATMULL_ROM: {
        const float3 before = rampColor(first + max(lo - 1, 0) * RAMP_POINT_SIZE);
        const float3 after = rampColor(first + min(hi + 1, count - 1) * RAMP_POINT_SIZE);
        const float t2 = t * t, t3 = t2 * t;
        return .5f * ((-t + 2.f * t2 - t3) * before + (2.f - 5.f * t2 + 3.f * t3) * a +
                      (t + 4.f * t2 - 3.f * t3) * b + (-t2 + t3) * after);
    }
    case RAMP_MONOTONE_CUBIC: {
        const float t2 = t * t, t3 = t2 * t;
        return (2.f * t3 - 3.f * t2 + 1.f) * a + width * (t3 - 2.f * t2 + t) * rampSlope(left) +
               (-2.f * t3 + 3.f * t2) * b + width * (t3 - t2) * rampSlope(right);
    }
    case RAMP_LINEAR:
        break;
    }
    return a + t * (b - a);
}

inline float3 evaluateMapRamp(const device Frame& frame, const device MapInstruction& op,
                              thread const GraphContext& ctx, thread const float3* results)
{
    const device float* settings = frame.curves + op.input.texture;
    const device float* first = settings + RAMP_FIRST_POINT;
    if (op.colorA == RAMP_INPUT) {
        const float t = op.amountInput < 0 ? op.amount : op.amount * average(results[op.amountInput]);
        return evaluateRampSpan(first, op.colorB, t);
    }
    float2 uv = op.lowerInput == RAMP_EXPLICIT ? results[op.amountInput].xy :
                op.lowerInput == RAMP_RENDER ? ctx.position.xy : ctx.st;
    uv *= float2(settings[RAMP_REPEAT_X], settings[RAMP_REPEAT_Y]);
    // The V wave uses U after the U wave.
    if (settings[RAMP_WAVE_X] > 0.f) uv.x += sin(2.f * kPi * uv.y) * settings[RAMP_WAVE_X];
    if (settings[RAMP_WAVE_Y] > 0.f) uv.y += sin(2.f * kPi * uv.x) * settings[RAMP_WAVE_Y];
    if (settings[RAMP_CLAMP]) uv = saturate(uv);
    else uv = select(uv, uv - floor(uv), (uv < 0.f) | (uv > 1.f));

    const float2 centered = uv - .5f;
    float t = uv.y;
    switch (op.colorA) {
    case RAMP_U: t = uv.x; break;
    case RAMP_DIAGONAL: t = .5f * (uv.x + uv.y); break;
    case RAMP_RADIAL:
        t = all(centered == 0.f) ? .5f : .5f * (1.f + atan2(centered.x, centered.y) / kPi);
        break;
    case RAMP_CIRCULAR: {
        const float radius2 = centered.x * centered.x + centered.y * centered.y;
        t = radius2 > kMapEpsilon ? sqrt(2.f * radius2) : 0.f;
        break;
    }
    case RAMP_BOX: t = 2.f * max(abs(centered.x), abs(centered.y)); break;
    case RAMP_U_TIMES_V:
        return evaluateRampSpan(first, op.colorB, 2.f * abs(centered.y)) *
               evaluateRampSpan(first, op.colorB, 2.f * abs(centered.x));
    case RAMP_FOUR_CORNER:
        return ((1.f - uv.x) * (1.f - uv.y)) * rampColor(first) +
               (uv.x * (1.f - uv.y)) * rampColor(first + RAMP_POINT_SIZE) +
               ((1.f - uv.x) * uv.y) * rampColor(first + 2 * RAMP_POINT_SIZE) +
               (uv.x * uv.y) * rampColor(first + 3 * RAMP_POINT_SIZE);
    }
    return evaluateRampSpan(first, op.colorB, t);
}

inline float3 evaluateMap(const device Frame& frame, const device Tile* tiles,
                          int first, thread const GraphContext& ctx)
{
    float3 results[kMapRegisters];
    for (uint i = 0; i < kMapInstructions; ++i) {
        const device MapInstruction& op = frame.mapInstructions[first + i];
        float3 value(op.input.value);
        if ((kFeatures & FEATURE_AUTOBUMP) && op.operation == MAP_NORMAL_DISPLACEMENT) {
            value *= ctx.normal * ((results[op.colorA].x - op.amount) * results[op.colorB].x);
        } else if ((kFeatures & FEATURE_AUTOBUMP) && op.operation == MAP_VECTOR_DISPLACEMENT) {
            const float3 v = results[op.colorA] * op.amount;
            if (op.lowerInput == 2) {
                const device float* t = frame.curves + frame.assignments[ctx.hit->assignment].fiberTransform;
                value *= v.x * float3(t[0], t[1], t[2]) + v.y * float3(t[3], t[4], t[5]) +
                         v.z * float3(t[6], t[7], t[8]);
            } else {
                const float3 y = normalize(cross(ctx.normal, ctx.dpds));
                const float3 x = cross(y, ctx.normal);
                value *= x * v.x + y * (op.lowerInput ? v.y : v.z) + ctx.normal * (op.lowerInput ? v.z : v.y);
            }
        } else if ((kFeatures & FEATURE_AUTOBUMP) && op.operation == MAP_SWITCH_DISPLACEMENT) {
            const float choice = results[op.amountInput].x;
            const uint slot = choice >= 0.f && choice < 4294967296.f ? uint(choice) % 64u : 64u;
            value *= results[slot == uint(op.lowerInput) ? op.colorA : op.colorB];
        } else if ((kFeatures & FEATURE_AUTOBUMP) && op.operation == MAP_COMBINE_DISPLACEMENT) {
            const float3 a = results[op.colorA], b = results[op.colorB];
            if (op.lowerInput == 0) value *= a + b;
            else if (op.lowerInput == 1) value *= length_squared(a) > length_squared(b) ? a : b;
            else value *= length_squared(a) < length_squared(b) ? a : b;
        } else if ((kExtraFeatures & EXTRA_HAIR_MAPS) &&
                   (op.operation == MAP_HAIR_LENGTH || op.operation == MAP_HAIR_COLUMN)) {
            value *= evaluateHairMap(op, ctx.st.x, results);
        } else if ((kExtraFeatures & EXTRA_HAIR_CORRECTION) && op.operation == MAP_HAIR_GRADE) {
            const float3 corrected = evaluateHairCorrection(op, results);
            value *= op.flags & MAP_UNIT_CLAMP ? saturate(corrected) : corrected;
        } else if ((kExtraFeatures & (EXTRA_HAIR_LAYER | EXTRA_HAIR_CORRECTION)) && op.operation == MAP_HAIR_CLAMP) {
            value *= op.flags & MAP_UNIT_CLAMP ? saturate(results[op.colorA]) : max(0.f, results[op.colorA]);
        } else if ((kExtraFeatures & EXTRA_HAIR_LAYER) &&
                   (op.operation == MAP_HAIR_LAYER_RADIUS || op.operation == MAP_HAIR_LAYER_WEIGHT)) {
            value *= evaluateHairLayerProfile(op, results);
        } else if (op.operation == MAP_PRIMVAR) {
            const float3 attr = ctx.hit ? readPrimvar(frame, *ctx.hit, op.colorA, op.colorB) : float3(NAN);
            value *= !isfinite(attr.x) ? results[op.amountInput] : op.colorB == 1 ? float3(attr.x) : attr;
        } else if (op.operation == MAP_STATE) {
            switch (op.amountInput) {
            case 1: value *= ctx.position; break;
            case 2: value *= float3(ctx.st, 0.f); break;
            case 3: value *= ctx.normal; break;
            case 4: value *= ctx.geometric; break;
            case 5: value *= ctx.dpds; break;
            case 6: value *= ctx.dpdt; break;
            case 7: value *= ctx.hit ? ctx.hit->dnds : float3(0.f); break;
            case 8: value *= ctx.hit ? ctx.hit->dndt : float3(0.f); break;
            case 20: value *= ctx.wo; break;
            }
        } else if (op.operation == MAP_TRIPLANAR) {
            value *= evaluateTriplanar(frame, tiles, op, ctx, results);
        } else if (op.operation == MAP_PROJECTED_IMAGE) {
            // ImageMap uses point derivatives for explicit coordinates.
            const float3 uvw = results[op.amountInput];
            value *= uvw.z < 0.f ? float3(0.f) : sampleTexture(frame, tiles, op.input.texture, uvw.xy, float2(0.f));
        } else if (op.operation >= MAP_MX_RAMPLR && op.operation <= MAP_MX_CHECKER) {
            const float2 uv = op.amountInput < 0 ? ctx.st : results[op.amountInput].xy;
            const float3 a = results[op.colorA], b = results[op.colorB];
            if (op.operation == MAP_MX_CHECKER) {
                const float2 q = uv * results[op.lowerInput].xy - results[op.upperInput].xy;
                const int2 cell = int2(floor(q));
                value *= ((cell.x ^ cell.y) & 1) ? a : b;
            } else if (op.operation == MAP_MX_RAMP4) {
                value *= mix(mix(a, b, uv.x), mix(results[op.lowerInput], results[op.upperInput], uv.x), uv.y);
            } else if (op.operation == MAP_MX_SPLITLR || op.operation == MAP_MX_SPLITTB) {
                const float t = op.operation == MAP_MX_SPLITLR ? uv.x : uv.y;
                value *= t < results[op.lowerInput].x ? a : b;
            } else {
                value *= mix(a, b, op.operation == MAP_MX_RAMPLR ? uv.x : uv.y);
            }
        } else if (op.operation == MAP_CHECKER) {
            const float2 uv = op.amountInput < 0 ? ctx.st : results[op.amountInput].xy;
            const float2 cell = fract(uv * float2(op.thresholdMin, op.thresholdMax) * .5f);
            value *= results[(cell.x < .5f) == (cell.y < .5f) ? op.colorA : op.colorB];
        } else if (kMapNoise && (kExtraFeatures & EXTRA_NOISE_DOMAIN) && op.operation == MAP_NOISE_TRANSFORM) {
            value *= evaluateNoiseTransform(op, ctx, results);
        } else if (kMapNoise && op.operation == MAP_NOISE) {
            const bool reference = op.lowerInput == NOISE_REFERENCE || op.lowerInput == NOISE_TRANSFORMED_REFERENCE;
            if ((kExtraFeatures & EXTRA_NOISE_REFERENCE) && reference && noiseReferenceMissing(results[op.amountInput])) {
                value *= noiseReferenceFallback(frame, op);
            } else {
                value *= (kExtraFeatures & EXTRA_NOISE_REMAP) && op.upperInput >= 0
                        ? evaluateRemappedNoise(frame, op, ctx, results) : evaluateMapNoise(frame, op, ctx, results);
            }
        } else if (kGlitter && op.operation == MAP_TOON_FEATURE) {
            value *= toonMapFeature(op, ctx, results);
        } else if (kGlitter && op.operation == MAP_TOON_COLOR) {
            const float feature = results[op.amountInput].x;
            value *= results[feature == 1.f ? op.colorA : feature == 2.f ? op.colorB : op.lowerInput];
        } else if (kMapRamp && op.operation == MAP_RAMP) {
            float3 color = evaluateMapRamp(frame, op, ctx, results);
            if ((kExtraFeatures & EXTRA_RAMP_COLOR) && op.upperInput)
                color = decodeRampColor(color, op.upperInput);
            value *= color;
        } else if ((kExtraFeatures & EXTRA_MX_CHANNEL) && op.operation == MAP_CHANNEL_COLOR) {
            value *= evaluateChannelColor(op, results);
        } else if ((kExtraFeatures & EXTRA_MX_CHANNEL) && op.operation == MAP_MONO_COLOR) {
            value *= evaluateMonoColor(results[op.colorA], op.lowerInput);
        } else if ((kExtraFeatures & EXTRA_MX_CHANNEL) && op.operation == MAP_INSTANCE_OBJECT) {
            value *= evaluateInstanceObjectMap(frame, ctx.hit, op, results[op.amountInput]);
        } else if ((kExtraFeatures & EXTRA_MX_CHANNEL) &&
                   op.operation >= MAP_MX_COMBINE3 && op.operation <= MAP_MX_RGB_TO_HSV) {
            value *= evaluateMaterialXChannel(op, results);
        } else if (op.operation == MAP_BLEND) {
            const float lo = op.lowerInput < 0 ? op.thresholdMin : results[op.lowerInput].x;
            const float hi = op.upperInput < 0 ? op.thresholdMax : results[op.upperInput].x;
            float amount = op.amount;
            if (op.amountInput >= 0) amount *= average(results[op.amountInput]);
            const float3 a = results[op.colorA];
            const float3 b = results[op.colorB];
            if (amount <= lo) {
                value *= a;
            } else if (amount >= hi) {
                value *= b;
            } else {
                const float divisor = hi - lo;
                float t = divisor > 0.f ? (amount - lo) / divisor : 0.f;
                if (op.flags & MAP_CUBIC) t = t * t * (3.f - 2.f * t);
                value *= a + (b - a) * t;
            }
        } else if (op.operation != MAP_LEAF) {
            float3 result = evaluateMapOperation(op, results);
            if (op.flags & MAP_UNIT_CLAMP) result = clamp(result, 0.f, 1.f);
            value *= result;
        } else if (op.input.texture >= 0) {
            value *= sampleTexture(frame, tiles, op.input.texture, ctx.st, ctx.footprint);
        }
        if (op.flags & MAP_VECTOR2) value.z = 0.f;
        if (op.flags & MAP_AVERAGE) value = float3(average(value));
        if (op.flags & MAP_END) return value;
        results[op.flags >> kMapDestinationShift] = value;
    }
    return float3(0.f);
}

inline float3 evaluate(const device Frame& frame, const device Tile* tiles,
                       const device Slot& slot, thread const GraphContext& ctx)
{
    const float3 value(slot.value);
    if (kMapPrograms && slot.texture < -1) {
        return value * evaluateMap(frame, tiles, -2 - slot.texture, ctx);
    }
    return slot.texture < 0 ? value : value * sampleTexture(frame, tiles, slot.texture, ctx.st, ctx.footprint);
}

#include "NativeNormalDials.h"

// ---- Fresnel

inline float3 conductorFresnel(float c, float3 eta, float3 k)
{
    const float c2 = c * c;
    const float3 factor = eta * eta + k * k;
    const float3 t = factor * c2;
    const float3 e = 2.f * eta * c;
    return .5f * ((t - e + 1.f) / (t + e + 1.f) + (factor - e + c2) / (factor + e + c2));
}

#include "NativeGlitter.h"
#include "NativeGlitterFootprint.h"
#include "NativeGlitterLobes.h"
#include "NativeGlitterBsdf.h"

// ratio is incident / transmitted
inline float dielectricFresnel(float c, float ratio)
{
    c = clamp(c, -1.f, 1.f);
    const float sin2 = ratio * ratio * (1.f - c * c);
    if (sin2 >= 1.f) return 1.f;
    const float ct = sqrt(1.f - sin2);
    c = abs(c);
    const float parallel = (c - ratio * ct) / (c + ratio * ct);
    const float perpendicular = (ratio * c - ct) / (ratio * c + ct);
    return .5f * (parallel * parallel + perpendicular * perpendicular);
}

inline float dielectricAverage(float neta)
{
    if (neta > 1.f) return (neta - 1.f) / (4.08567f + 1.00071f * neta);
    if (neta < 1.f) return (1.f / neta - 1.f) / (4.08567f + 1.00071f / neta);
    return 0.f;
}

// What light hits from the denser side loses
inline float dielectricAverageInside(float neta)
{
    if (neta == 1.f) return 0.f;
    const float n = min(neta, 1.f / neta);
    return .997118f + n * (.1014f - n * (.965241f + .130607f * n));
}

// Reflection at a measured or filmed interface, as in evalFilmResponse.
inline float3 filmRow(const device float* table, int offset)
{
    const device float* v = table + offset;
    return float3(v[0], v[1], v[2]);
}

inline float3 filmRow(const device float* table, int offset, float blend)
{
    const float3 a = filmRow(table, offset);
    return blend > 0.f ? mix(a, filmRow(table + kFilmKnotSize, offset), blend) : a;
}

inline float3 filmFresnel(const device float* table, float blend, float c)
{
    const float mu = saturate(abs(c));
    const float position = mu < .03125f ? sqrt(2048.f * mu) : 8.f + (mu - .03125f) * (1792.f / 31.f);
    const int low = min(int(position), 63);
    const float part = low < 8 ? (2048.f * mu - low * low) / (2 * low + 1) : position - low;
    return mix(filmRow(table, 3 * low, blend), filmRow(table, 3 * low + 3, blend), part);
}

inline const device float* filmSlice(const device float* atlas, bool mapped, float nm, thread float& blend)
{
    blend = 0.f;
    if (!mapped) return atlas;
    const int bin = min(int(nm / kFilmStepNm), kFilmBins - 1);
    int lo = int(atlas[bin]), hi = int(atlas[bin + 1]);
    while (hi - lo > kFilmKnotSize) {
        const int mid = lo + ((hi - lo) / (2 * kFilmKnotSize)) * kFilmKnotSize;
        if (nm < atlas[mid]) hi = mid;
        else lo = mid;
    }
    blend = saturate((nm - atlas[lo]) / (atlas[hi] - atlas[lo]));
    return atlas + lo + 1;
}

inline float3 conductorAverage(float3 r, float3 e)
{
    const float3 r2 = r * r, e2 = e * e;
    return .087237f + .0230685f * e - .0864902f * e2 + .0774594f * e2 * e + .782654f * r -
           .136432f * r2 + .278708f * r2 * r + .19744f * e * r + .0360605f * e2 * r - .2586f * e * r2;
}

// ---- energy lost between microfacets, by ReflectionAlbedo and TransmissionAlbedo

inline float reflectionAlbedo(const device float* table, float c, float roughness)
{
    const float r = roughness * 32.f;
    const int low = int(r);
    const int high = min(low + 1, 32);
    const float column = saturate(c) * 32.f;
    const int last = 33 * 33 - 1;
    return mix(table[min(int(ceil(low * 33 + column)), last)],
               table[min(int(ceil(high * 33 + column)), last)], r - low);
}

inline float reflectionOneMinusAverage(const device float* table, float roughness)
{
    const float r = roughness * 32.f;
    const int low = int(r);
    return mix(table[33 * 33 + low], table[33 * 33 + min(low + 1, 32)], r - low);
}

inline float glassRange(float neta) { return (neta - 1.05f) / 2.f; }

inline float glassRow(float neta, float roughness)
{
    return int(clamp(glassRange(neta), 0.f, 1.f) * 32.f) * 33 + roughness * 32.f;
}

// neta is transmitted / incident
inline float glassAlbedo(const device Frame& frame, float neta, float c, float roughness)
{
    const device float* table = frame.tables + (neta < 1.f ? TABLE_GLASS_LEAVE : TABLE_GLASS_ENTER);
    const float row = glassRow(neta < 1.f ? 1.f / neta : neta, roughness);
    const int low = int(row);
    const int high = min(low + 1, 33 * 33 - 1);
    const int column = int(ceil(saturate(c) * 32.f));
    return mix(table[low * 33 + column], table[high * 33 + column], row - low);
}

inline float glassOneMinusAverage(const device Frame& frame, float neta, float roughness)
{
    const device float* table = frame.tables +
        (neta < 1.f ? TABLE_GLASS_LEAVE_AVERAGE : TABLE_GLASS_ENTER_AVERAGE);
    const float row = glassRow(neta < 1.f ? 1.f / neta : neta, roughness);
    const int low = int(row);
    return mix(table[low], table[min(low + 1, 33 * 33 - 1)], row - low);
}

// How the lost energy is split between both sides
inline float glassFactor(const device Frame& frame, float neta, float roughness)
{
    const float n = neta < 1.f ? 1.f / neta : neta;
    const float divisor = glassOneMinusAverage(frame, n, roughness);
    if (divisor == 0.f) return 1.f;
    const float y = glassOneMinusAverage(frame, 1.f / n, roughness) / divisor * n * n;
    const float t = y * (1.f - dielectricAverageInside(n)) / (1.f - dielectricAverage(n));
    return max(0.f, t / (1.f + t));
}

inline float glassReflected(const device Frame& frame, float neta, float roughness, float co, float ci)
{
    const float divisor = glassOneMinusAverage(frame, neta, roughness);
    if (divisor == 0.f) return 0.f;
    const float factor = glassFactor(frame, neta, roughness);
    const float ratio = neta > 1.f ? 1.f - (1.f - dielectricAverage(neta)) * factor
                                   : 1.f - (1.f - dielectricAverageInside(neta)) * (1.f - factor);
    return max(0.f, ratio * ci * kInvPi / divisor * (1.f - glassAlbedo(frame, neta, co, roughness)) *
                    (1.f - glassAlbedo(frame, neta, ci, roughness)));
}

inline float glassTransmitted(const device Frame& frame, float neta, float roughness, float co, float ci)
{
    const float divisor = glassOneMinusAverage(frame, 1.f / neta, roughness);
    if (divisor == 0.f) return 0.f;
    const float factor = glassFactor(frame, neta, roughness);
    const float ratio = neta > 1.f ? (1.f - dielectricAverage(neta)) * factor
                                   : (1.f - dielectricAverageInside(neta)) * (1.f - factor) * neta * neta;
    return max(0.f, ratio * ci * kInvPi / divisor * (1.f - glassAlbedo(frame, neta, co, roughness)) *
                    (1.f - glassAlbedo(frame, 1.f / neta, ci, roughness)));
}

inline float velvetAlbedo(const device Frame& frame, float c, float roughness)
{
    const int column = int(saturate(c) * 100.f - 1.f);
    const float row = roughness * 20.f - 1.f;
    const device float* table = frame.tables + TABLE_VELVET;
    const float part = roughness - int(roughness);
    return mix(table[clamp(int(floor(row)) * 100 + column, 0, 1999)],
               table[clamp(int(ceil(row)) * 100 + column, 0, 1999)], part);
}

// ---- lobes

constant bool kLayered = kFeatures & FEATURE_LAYERS;
constant bool kGlass = kFeatures & FEATURE_GLASS;
constant bool kCoatReturns = kFeatures & FEATURE_COAT_RETURNS;
constant bool kCoat = kFeatures & FEATURE_COAT;
constant bool kFacets = kFeatures & FEATURE_FACETS;
constant uint kFacetShift = 8;
// Two conductor and two dielectric base reflections precede the coat slot.
constant uint kCoatFacet = 4;
constant bool kPigment = kFeatures & FEATURE_PIGMENT;
constant bool kFlakes = kFeatures & FEATURE_FLAKES;
constant bool kFuzz = kFeatures & FEATURE_FUZZ;
constant bool kLegacyWalk = kFeatures & FEATURE_LEGACY_WALK;
constant bool kWalk = kFeatures & FEATURE_WALK;
constant bool kTranslucent = kFeatures & FEATURE_TRANSLUCENCY;
constant bool kSurfaceExtras = kFeatures & FEATURE_SURFACE_EXTRAS;
constant bool kBrushed = kLayered || kSurfaceExtras;
constant bool kLightExtras = kFeatures & FEATURE_LIGHT_EXTRAS;
constant bool kLightPaths = kFeatures & FEATURE_LIGHT_PATHS;
constant bool kLobeLightSets = kFeatures & FEATURE_LOBE_LIGHT_SETS;
constant bool kMaterialSides = kFeatures & FEATURE_MATERIAL_SIDES;

enum LobeKind : uint
{
    LOBE_CONDUCTOR, LOBE_DIELECTRIC, LOBE_VELVET, LOBE_SHEEN,
    LOBE_GLASS, LOBE_CLEAR,             // rough and straight transmission
    LOBE_FLAKES, LOBE_THREADS, LOBE_FABRIC, LOBE_RETURN, LOBE_POLISHED_MIRROR, LOBE_HAIR_R,
    LOBE_LAMBERT, LOBE_TOON_DIFFUSE, LOBE_OREN, LOBE_PIGMENT, LOBE_EON, LOBE_POROUS, LOBE_TRANSLUCENT,
    LOBE_LAYERS,                        // what comes out of the physical layers
    LOBE_HAIR_DIFFUSE
};

enum LobeFlags : uint
{
    LOBE_IRIDESCENT = 1 << 5,
    LOBE_BECKMANN   = 1 << 0,
    LOBE_COUPLED    = 1 << 1,           // shares its energy with a glass lobe
    LOBE_COATED     = 1 << 2,
    LOBE_BRUSHED    = 1 << 3,           // Beckmann with two widths
    LOBE_DIRECTIONAL = 1 << 4,         // two widths from filtered slope covariance
    LOBE_HAIR_ORDER_SHIFT = 16
};

inline float2 brushingDirection(float2 v)
{
    return dot(v, v) > 1e-20f ? normalize(v) : float2(1.f, 0.f);
}

struct Lobe
{
    float3 normal;
    uint kind;
    float3 color;       // eta of metal, albedo of diffuse, tint of glass
    float roughness;
    float3 k;           // of metal. Color of the grains of porous diffuse
    float alpha;
    float3 average;     // of the Fresnel. Black turns compensation off
    float ratio;        // of the dielectric, incident / transmitted
    float3 weight;      // of the single bounce lobe
    float3 under;       // what the lobes above let through
    float pick;         // chance of being sampled
    float oneMinusAverage;
    uint flags;
    float reflected;    // glass: weight of its Fresnel reflection
    float reflectedRatio;
    float spread;       // glass: how far that Fresnel is blurred
    float3 tangent;     // brushed
    float alphaV;       // across the tangent. Until addSpecular() the anisotropy
    const device float* film;   // measured or filmed reflection, or null
    float filmBlend;           // interpolation to the next thickness slice
    uint lightSet;
    uint toonIndex;

    bool diffuse() const thread { return kind >= LOBE_LAMBERT; }
    bool transmits() const thread
    {
        return (kGlass && (kind == LOBE_GLASS || kind == LOBE_CLEAR)) ||
               (kTranslucent && kind == LOBE_TRANSLUCENT) || hairOrder() == HAIR_ORDER_TT;
    }
    bool hairDiffuse() const thread { return (kExtraFeatures & EXTRA_HAIR_DIFFUSE) && kind == LOBE_HAIR_DIFFUSE; }
    bool hairSpecular() const thread { return (kExtraFeatures & EXTRA_HAIR_DIFFUSE) && kind == LOBE_HAIR_R; }
    HairOrder hairOrder() const thread { return hairSpecular() ? HairOrder((flags >> LOBE_HAIR_ORDER_SHIFT) & 7u) : HAIR_ORDER_MIXTURE; }
    bool spherical() const thread { return hairDiffuse() || hairSpecular(); }
    bool matchesSide(bool below) const thread { return spherical() || transmits() == below; }
    uint event() const thread
    {
        return (transmits() ? LIGHT_PATH_BELOW : 0) +
               (diffuse() ? LIGHT_PATH_DIFFUSE : kind != LOBE_FLAKES && kind != LOBE_THREADS && roughness < kLightEpsilon ? LIGHT_PATH_MIRROR : LIGHT_PATH_GLOSSY);
    }
    // The ray mask of what it sends out
    uint mask() const thread { return (diffuse() ? 1u << 2 : 1u << 4) << uint(transmits()); }
};

// Three interfaces and a layer return, fuzz, two metal, two dielectric,
// two glass, diffuse and translucent. A coat excludes glass.
constant uint kMaxLobes = 13;

// The coat, for what lies below it
struct Coat
{
    float3 normal;
    float ratio;        // air / coat. 1 does not bend
    float3 color;       // of the light that passes a unit
    float thickness;
    float weight;
    float3 through;     // of the view direction
    bool returns;
    float exit;         // Fresnel reflection of the view direction from inside
    float cosine;       // of the bent view direction
    float3 wo;          // bent
};

// The light that goes below the surface
struct Scatter
{
    float3 weight, color, distance;
    float pick;
};


// DWA artistic iridescence modulates reflection without changing the proposal.
struct Iridescence
{
    float3 primary, secondary;
    float amount, thickness, exponent, normal, grazing;
    uint flip, count, offset, hsv;
};

inline float irisHue(float3 c)
{
    const float top = maxOf(c), chroma = top + maxOf(-c);
    if (chroma < 1e-6f) return 0.f;
    const float h = top == c.r ? (c.g - c.b) / chroma :
                    top == c.g ? 2.f + (c.b - c.r) / chroma : 4.f + (c.r - c.g) / chroma;
    return fract(h / 6.f);
}

inline float3 hueSpectrum(float h)
{
    return saturate(abs(fract(h + float3(0.f, 2.f/3.f, 1.f/3.f)) * 6.f - 3.f) - 1.f);
}

inline float3 irisTint(const device Frame& frame, thread const Iridescence& iris, float c)
{
    const float t = fract(pow(abs(1.f - c), iris.exponent) * iris.thickness);
    float3 color;
    if (iris.count) {
        const device float* points = frame.curves + iris.offset;
        color = iris.count == 1 ? rampColor(points) : evaluateRampSpan(points, iris.count, t);
        if (iris.hsv) color = color.z * mix(float3(1.f), hueSpectrum(color.x), color.y);
    } else {
        float a = irisHue(iris.primary), b = irisHue(iris.secondary);
        if (all(abs(iris.primary - iris.secondary) < 1e-6f)) {
            color = iris.flip ? iris.primary : hueSpectrum(a + t);
        } else {
            if (b < a && !iris.flip) b += 1.f;
            else if (a < b && iris.flip) a += 1.f;
            const float back = 1.f / (abs(b - a) / .166667f + 1.f);
            const float span = 1.f - back;
            color = t < span ? hueSpectrum(mix(a, b, t / span)) :
                    mix(hueSpectrum(b), hueSpectrum(a), (t - span) / back);
        }
    }
    return mix(float3(1.f), color, iris.amount * saturate(mix(iris.grazing, iris.normal, c)));
}

#include "NativeHairScatteringData.metal.h"

struct Surface
{
    HairScattering hairScattering;
    Iridescence iris;
    float3 position, ng, n, wo;
    float3 coatN, fuzzN;    // may have maps of their own
    float3 tangent;         // of s, not normalized
    float normalLength;     // of the filtered normal map, below 1 where bumps were lost
    float inputNormalDial;  // evaluated once for bump mapping and normal AA
    float3 emission;
    uint shadowFix;
    uint count;
    Coat coat;
    Scatter scatter;
    shading::NormalFacets facets[2];   // base and independent coat normals
    float2 facetSeen;
    float4 facetPicks[kCoatFacet + 1];
    float facetRest[kCoatFacet + 1];
    Lobe lobes[kMaxLobes];
    float layers[LT_FLOATS];    // see LayeredTransport.h, around the normal
};

// Points away from o. False when all light is reflected
inline bool refracted(float3 n, float3 o, float ratio, thread float3& i, thread float& co, thread float& ci)
{
    co = dot(n, o);
    if (co < 0.f) n = -n;
    co = abs(co);
    ci = 1.f - ratio * ratio * (1.f - co * co);
    if (ci < 0.f) return false;
    ci = sqrt(ci);
    i = (ratio * co - ci) * n - ratio * o;
    return true;
}

inline float3 coatAbsorption(thread const Coat& coat, float a, float b)
{
    if (coat.thickness == 0.f) return 1.f;
    const float distance = coat.thickness * ((a != 0.f ? 1.f / abs(a) : 0.f) + (b != 0.f ? 1.f / abs(b) : 0.f));
    return mix(float3(1.f), pow(coat.color, distance), coat.weight);
}

inline float shadowTerminator(uint mode, float3 ng, float3 n, float3 wi)
{
    switch (mode) {
    case 1: {
        const float d = mix(.14944f, .01999f, saturate(dot(n, ng)));
        const float t = saturate(dot(ng, wi) / d);
        return t * t * (3.f - 2.f * t);
    }
    case 2:
    case 4: {
        const float other = mode == 2 ? length(cross(ng, n)) : dot(ng, n);
        const float g = saturate(min(1.f, dot(ng, wi) / (max(kLightEpsilon, dot(n, wi)) * max(kLightEpsilon, other))));
        return g * (1.f + g * (1.f - g));
    }
    case 3: {
        const float d = min(abs(dot(ng, n)), 1.f);
        const float alpha2 = saturate(.125f * (1.f - d * d) / (d * d));
        const float c = max(abs(dot(ng, wi)), kLightEpsilon);
        return 2.f / (1.f + sqrt(1.f + alpha2 * (1.f - c * c) / (c * c)));
    }
    default: return 1.f;
    }
}

#include "NativeToon.h"

// Bends a normal so that the mirror direction stays above the surface
inline float3 adaptNormal(float3 n, float3 ng, float3 wo)
{
    const float3 r = 2.f * dot(n, wo) * n - wo;
    const float d = dot(r, ng);
    if (d >= .001f) return n;
    return normalize(wo + normalize(r + (.001f - d) * ng));
}

inline float3 lobeFresnel(thread const Lobe& lobe, float c)
{
    if (kSurfaceExtras && lobe.film) return filmFresnel(lobe.film, lobe.filmBlend, c);
    if (kCoatReturns && lobe.kind == LOBE_RETURN) return 1.f;
    return lobe.kind == LOBE_CONDUCTOR ? conductorFresnel(c, lobe.color, lobe.k)
                                       : float3(dielectricFresnel(c, lobe.ratio));
}

inline float blurredFresnel(float c, float ratio, float weight, float roughness)
{
    const float spread = saturate(1.f - pow(1.f - roughness * roughness, 3.f));
    return mix(1.f - weight * dielectricFresnel(c, ratio), 1.f - weight * dielectricFresnel(1.f, ratio), spread);
}

inline float3 filmTransmission(thread const Lobe& lobe, float c, float weight, float spread)
{
    return 1.f - weight * mix(filmFresnel(lobe.film, lobe.filmBlend, c),
                              filmFresnel(lobe.film, lobe.filmBlend, 1.f), spread);
}

inline float3 glassFresnelTransmission(thread const Lobe& lobe, float c)
{
    if (kSurfaceExtras && lobe.film) return filmTransmission(lobe, c, lobe.reflected, lobe.spread);
    return mix(1.f - lobe.reflected * dielectricFresnel(c, lobe.reflectedRatio),
               1.f - lobe.reflected * dielectricFresnel(1.f, lobe.reflectedRatio), lobe.spread);
}

inline float beckmann(float c2, float alpha2)
{
    return exp((c2 - 1.f) / c2 / alpha2) / (kPi * alpha2 * c2 * c2);
}

inline float beckmannSmith(float c, float alpha)
{
    const float a = c / (alpha * sqrt(max(1.f - c * c, 1e-12f)));
    return a < 1.6f ? (3.535f * a + 2.181f * a * a) / (1.f + 2.276f * a + 2.577f * a * a) : 1.f;
}

inline float widened(float alpha, float co) { return (1.2f - .2f * sqrt(max(co, 0.f))) * alpha; }

inline float brushed(float2 m, float c2, float2 alpha)
{
    return exp(-length_squared(m / alpha) / c2) / (kPi * alpha.x * alpha.y * c2 * c2);
}

inline float brushedSmith(float c, float2 v, float2 alpha)
{
    const float a = c / max(length(v * alpha), 1e-12f);
    return a < 1.6f ? (3.535f * a + 2.181f * a * a) / (1.f + 2.276f * a + 2.577f * a * a) : 1.f;
}

// Chance of sampling the energy lost between microfacets
inline float lostEnergyShare(thread const Lobe& lobe)
{
    if (lobe.oneMinusAverage <= 0.f) return 0.f;
    return max(0.f, lobe.roughness - (lobe.flags & LOBE_COUPLED && lobe.ratio > 1.f ? .3f : .5f));
}

// The transmission compensation term extends beyond the narrow Beckmann
// peak. Give it cosine support, especially at grazing angles, and use the
// identical proposal mixture for light samples and BSDF samples.
inline float glassCosineShare(thread const Lobe& lobe, float co)
{
    return min(.25f, lobe.alpha * (.25f + .5f * (1.f - saturate(co))));
}

inline float3 evalGlass(const device Frame& frame, thread const Lobe& lobe, float3 wo, float3 wi, thread float& pdf)
{
    const float3 n = lobe.normal;
    const float co = min(dot(n, wo), 1.f - 6e-8f), ci = min(-dot(n, wi), 1.f - 6e-8f);
    if (co <= kLightEpsilon || ci <= kLightEpsilon) return 0.f;
    const float3 sum = lobe.ratio * wo + wi;
    if (dot(sum, sum) < 1e-12f) return 0.f;
    const float3 m = normalize(sum) * (lobe.ratio > 1.f ? 1.f : -1.f);
    const float cm = dot(m, n), cmi = -dot(m, wi), cmo = dot(m, wo);
    if (cm <= kLightEpsilon || cmi <= kLightEpsilon || cmo <= kLightEpsilon) return 0.f;
    const float c2 = min(cm * cm, 1.f);
    const float inverse = 1.f / square(lobe.ratio * cmo - cmi);
    const float3 fresnel = glassFresnelTransmission(lobe, cmo);
    const float g = beckmannSmith(co, lobe.alpha) * beckmannSmith(ci, lobe.alpha);
    const float3 f = cmo * cmi * inverse * g * beckmann(c2, square(lobe.alpha)) / co * fresnel * lobe.weight +
                     glassTransmitted(frame, 1.f / lobe.ratio, lobe.roughness, co, ci);
    const float refractionPdf = beckmann(c2, square(widened(lobe.alpha, co))) * cm * cmi * inverse;
    pdf = mix(refractionPdf, ci * kInvPi, glassCosineShare(lobe, co));
    return f * lobe.color * lobe.under;
}

// Without what lies above, and with the cosine
inline shading::LtVec layerLocal(Basis basis, float3 v)
{
    const float3 l = basis.toLocal(v);
    return shading::ltVec(l.x, l.y, l.z);
}

// FabricVelvetBsdfLobe packs its SGGX density in alphaV, the probability of
// single scattering in reflected, and the multiple-scattering colour in k.
inline bool structured(thread const Lobe& lobe)
{
    return kFlakes && (lobe.kind == LOBE_FLAKES || lobe.kind == LOBE_THREADS);
}

inline Basis flakeBasis(thread const Lobe& lobe)
{
    return {lobe.tangent, cross(lobe.normal, lobe.tangent), lobe.normal};
}

inline shading::Microflake flakeModel(thread const Lobe& lobe)
{
    const bool threads = lobe.kind == LOBE_THREADS;
    shading::Microflake model;
    shading::microflakeInit(model, threads, threads ? 1.f : 0.f, 0.f, threads ? 0.f : 1.f,
                            lobe.roughness, lobe.alphaV);
    return model;
}

// Store each band's depth, gain and escape in the diffuse lobe's unused
// tangent, k and average fields, keeping the quadrature out of the light loop.
inline float3 pigmentColor(thread const Lobe& lobe, float mu, float z, bool integrated)
{
    const auto view = shading::coatRay(lobe.ratio, mu), light = shading::coatRay(lobe.ratio, z);
    float3 result;
    for (int c = 0; c < 3; ++c) {
        const shading::PigmentBand band = {lobe.tangent[c], lobe.k[c], lobe.average[c]};
        result[c] = shading::pigmentResponse(band, lobe.color[c], lobe.reflected, view, light, integrated);
    }
    return result;
}

// DwaFabricBsdfLobe fits the BRDF's directional normalization by exponent.
constant float kFabricNormalization[] = {
    .41788f, .52691f, .64072f, .76163f, .88620f, 1.00729f, 1.13352f, 1.26158f,
    1.39352f, 1.52527f, 1.64034f, 1.78520f, 1.91616f, 2.01158f, 2.18194f,
    2.27028f, 2.41961f, 2.54223f, 2.69755f, 2.81754f, 2.98730f, 3.07603f,
    3.22963f, 3.28170f, 3.48190f, 3.61855f, 3.75108f, 3.83304f, 3.96912f,
    4.09358f
};

inline float3 evalFabric(thread const Lobe& lobe, float3 wo, float3 wi, thread float& pdf)
{
    const float co = dot(lobe.normal, wo), ci = dot(lobe.normal, wi);
    if (min(co, ci) <= 1e-6f) return 0.f;
    const float3 sum = wo + wi;
    if (dot(sum, sum) <= 1e-12f) return 0.f;
    const float3 h = normalize(sum);
    const float ho = dot(h, wo);
    if (ho <= 1e-6f) return 0.f;

    const float threadCosine = abs(dot(h, lobe.tangent));
    const float exponent = lobe.alpha;
    // The full-sphere density around the thread axis is folded onto N's
    // hemisphere. Reflecting about H contributes the 1/(4 dot(H, wo)) Jacobian.
    pdf = (exponent + 1.f) * (.5f * kInvPi) * pow(saturate(1.f - threadCosine), exponent) / (4.f * ho);
    const float fitted = kFabricNormalization[uint(exponent) - 1u] *
                         pow(1.f - min(threadCosine, .99f), exponent);
    return lobe.color * lobe.weight * lobe.under * (fitted * ci);
}

#include "NativeHairDiffuse.metal.h"
#include "NativeHairReflection.metal.h"

inline float3 evalBare(const device Frame& frame, thread const Surface& surface, thread const Lobe& lobe,
                       float3 wo, float3 wi, thread float& pdf, bool inner = false)
{
    pdf = 0.f;
    if (lobe.hairDiffuse()) return evalHairDiffuse(lobe, wo, wi, pdf);
    if (lobe.hairSpecular()) return evalHairReflection(lobe, surface.hairScattering, wo, wi, pdf);
    if (kToon && lobe.kind == LOBE_TOON_DIFFUSE) return evalToonDiffuse(frame, surface, lobe, wo, wi, pdf);
    if (kPigment && lobe.kind == LOBE_POLISHED_MIRROR) return 0.f;
    if (kGlass && lobe.kind == LOBE_CLEAR) return 0.f;
    if (kGlass && lobe.kind == LOBE_GLASS) return evalGlass(frame, lobe, wo, wi, pdf);
    const float3 n = lobe.normal;
    const float co = dot(n, wo), ci = dot(n, wi);
    if (kTranslucent && lobe.kind == LOBE_TRANSLUCENT) {
        if (ci >= 0.f) return 0.f;
        pdf = -ci * kInvPi;
        return lobe.color * lobe.weight * (lobe.under * pdf);
    }
    if (ci <= 0.f || (co <= 0.f && lobe.kind != LOBE_LAMBERT)) return 0.f;
    if (structured(lobe)) {
        const Basis basis = flakeBasis(lobe);
        const float3 o = basis.toLocal(wo), i = basis.toLocal(wi);
        const auto model = flakeModel(lobe);
        float density;
        const float f = shading::microflakeEval(model, o.x, o.y, o.z, i.x, i.y, i.z, density);
        pdf = mix(ci * kInvPi, density, lobe.reflected);
        return (lobe.color * f + lobe.k * kInvPi) * ci * lobe.weight * lobe.under;
    }
    if (kFuzz && lobe.kind == LOBE_VELVET) {
        const float3 sum = wo + wi;
        if (dot(sum, sum) < 1e-12f) return 0.f;
        const float h = clamp(dot(n, normalize(sum)), -.99f, .99f);
        pdf = ci * kInvPi;
        return lobe.color * lobe.weight * (lobe.under * lobe.oneMinusAverage * ci * ci *
                                           pow(sqrt(1.f - h * h), 1.f / lobe.roughness));
    }
    if (kFuzz && lobe.kind == LOBE_SHEEN) {
        const float3 side = cross(n, wo);
        const float3 x = dot(side, side) > 1e-12f ? normalize(cross(side, n)) : basisAround(n).x;
        return lobe.color * lobe.weight * (lobe.under * ci * shading::ltcEval(co, ci, dot(x, wi), lobe.roughness, pdf));
    }
    const float fix = inner ? 1.f : shadowTerminator(surface.shadowFix, surface.ng, n, wi);

    if (kFuzz && lobe.kind == LOBE_FABRIC) return evalFabric(lobe, wo, wi, pdf) * fix;

    if (kLayered && lobe.kind == LOBE_LAYERS) {
        const Basis basis = basisAround(n);
        const shading::LtVec o = layerLocal(basis, wo), i = layerLocal(basis, wi);
        pdf = shading::ltPdf(surface.layers, o, i);
        const shading::LtColor f = shading::ltReflection(surface.layers, o, i);
        return float3(f.r, f.g, f.b) * fix;
    }
    if (kPigment && lobe.kind == LOBE_PIGMENT) {
        pdf = ci * kInvPi;
        return pigmentColor(lobe, co, ci, false) * lobe.weight * lobe.under * (fix * pdf);
    }
    if (lobe.kind == LOBE_OREN) {
        // Legacy FlatDiffuse uses the Fujii intensity for both f*cos and
        // the reported MIS density, even though its sampler is cosine.
        const float sigma = .5f * kPi * lobe.roughness;
        const float v = sigma * sigma;
        const float a = 1.f - .5f * v / (v + .33f);
        const float b = .45f * v / (v + .09f);
        const float s = dot(wi, wo) - ci * co;
        pdf = ci * kInvPi * (a + b * s / (s > 0.f ? max(ci, co) + 1.e-6f : 1.f));
        return lobe.color * lobe.weight * (lobe.under * fix * pdf);
    }
    if (lobe.kind == LOBE_LAMBERT) {
        pdf = ci * kInvPi;
        // The way out of a random walk may have a Fresnel boundary
        const float leaves = lobe.reflected > 0.f ? blurredFresnel(ci, lobe.reflectedRatio, 1.f, lobe.spread) : 1.f;
        return lobe.color * lobe.weight * (lobe.under * leaves * fix * ci * kInvPi);
    }
    if (kSurfaceExtras && lobe.kind == LOBE_POROUS) {
        shading::VmfDiffuse porous;
        shading::vmfInit(porous, lobe.roughness);
        pdf = shading::vmfPdf(porous, ci);
        const shading::VmfSide from = shading::vmfSide(porous, co), to = shading::vmfSide(porous, ci);
        const shading::VmfValue v = shading::vmfEval(porous, from, to, dot(wo - co * n, wi - ci * n));
        float3 f;
        for (int i = 0; i < 3; ++i) f[i] = shading::vmfTint(v, shading::vmfBounces(porous, lobe.k[i]));
        return f * lobe.weight * (lobe.under * fix * ci);
    }
    if (lobe.kind == LOBE_EON) {
        const float3 side = cross(n, wo);
        const float3 x = dot(side, side) > 1e-12f ? normalize(cross(side, n)) : basisAround(n).x;
        pdf = shading::eonPdf(co, ci, dot(wi, x), lobe.roughness);
        const auto response = shading::eonEval(co, ci, dot(wo - co * n, wi - ci * n), lobe.roughness);
        return float3(shading::eonTint(response, lobe.color.x), shading::eonTint(response, lobe.color.y),
                      shading::eonTint(response, lobe.color.z)) * lobe.weight * (lobe.under * fix * ci);
    }

    const float3 sum = wo + wi;
    if (dot(sum, sum) < 1e-12f) return 0.f;
    const float3 m = normalize(sum);
    const float cmi = dot(m, wi), cm = dot(m, n);
    if (cmi <= 0.f || cm <= 0.f) return 0.f;

    const float c2 = min(cm * cm, 1.f);
    const float alpha2 = lobe.alpha * lobe.alpha, wide2 = square(widened(lobe.alpha, co));
    float d, g;
    if (kSurfaceExtras && (lobe.flags & LOBE_DIRECTIONAL)) {
        const bool beckmann = lobe.flags & LOBE_BECKMANN;
        const float3 x = lobe.tangent, y = cross(n, x);
        const float mx = dot(m, x), my = dot(m, y);
        d = shading::directionalD4(beckmann, lobe.alpha, lobe.alphaV, mx, my, cm);
        g = shading::directionalG1(beckmann, lobe.alpha, lobe.alphaV, dot(wo, x), dot(wo, y), co) *
            shading::directionalG1(beckmann, lobe.alpha, lobe.alphaV, dot(wi, x), dot(wi, y), ci);
        pdf = shading::directionalD4(beckmann, widened(lobe.alpha, co), widened(lobe.alphaV, co),
                                     mx, my, cm) * cm / cmi;
    } else if (kBrushed && (lobe.flags & LOBE_BRUSHED)) {
        const float3 x = lobe.tangent, y = cross(n, x);
        const float2 alpha(lobe.alpha, lobe.alphaV), wide(widened(alpha.x, co), widened(alpha.y, co));
        const float2 across(dot(m, x), dot(m, y));
        d = .25f * brushed(across, c2, alpha);
        g = brushedSmith(co, float2(dot(wo, x), dot(wo, y)), alpha) *
            brushedSmith(ci, float2(dot(wi, x), dot(wi, y)), alpha);
        pdf = .25f * brushed(across, c2, wide) * cm / cmi;
    } else if (lobe.flags & LOBE_BECKMANN) {
        d = .25f * beckmann(c2, alpha2);
        g = beckmannSmith(co, lobe.alpha) * beckmannSmith(ci, lobe.alpha);
        pdf = .25f * beckmann(c2, wide2) * cm / cmi;
    } else {
        const float tan2 = (1.f - c2) / c2;
        d = .25f * alpha2 / (kPi * c2 * c2 * square(alpha2 + tan2));
        g = 4.f / ((1.f + sqrt(1.f + alpha2 * (1.f - co * co) / (co * co))) *
                   (1.f + sqrt(1.f + alpha2 * (1.f - ci * ci) / (ci * ci))));
        pdf = .25f * wide2 / (kPi * c2 * c2 * square(wide2 + tan2)) * cm / cmi;
    }
    float3 f = lobeFresnel(lobe, cmi) * lobe.weight * (g * d / co);

    const float w = lostEnergyShare(lobe);
    if (w > 0.f) {
        const float missing = lobe.oneMinusAverage;
        if (kGlass && (lobe.flags & LOBE_COUPLED)) {
            const float neta = 1.f / lobe.ratio;
            f += glassReflected(frame, neta, lobe.roughness, co, ci);
            pdf = mix(pdf, ci * (1.f - glassAlbedo(frame, neta, ci, lobe.roughness)) * kInvPi / missing, w);
        } else {
            const device float* table = frame.tables + (lobe.flags & LOBE_BECKMANN ? TABLE_BECKMANN : TABLE_GGX);
            const float ei = 1.f - reflectionAlbedo(table, ci, lobe.roughness);
            const float eo = 1.f - reflectionAlbedo(table, co, lobe.roughness);
            const float3 a = lobe.average;
            f += a * a * ((1.f - missing) * eo * ei * ci * kInvPi / missing) / (1.f - a * missing);
            pdf = mix(pdf, ci * ei * kInvPi / missing, w);
        }
    }
    if (kIridescence && (lobe.flags & LOBE_IRIDESCENT)) {
        const float cosine = lobe.roughness < kLightEpsilon ? co : .5f * (cmi + dot(m, wo));
        f *= irisTint(frame, surface.iris, cosine);
    }
    return f * (lobe.under * fix);
}

inline float3 lobeAlbedo(thread const Lobe& lobe, float3 wo);

// Match UnderClearcoatBsdfLobe and LobeAttenuator. Only glossy reflection
// can return from a denser bending coat. Diffuse retains the old attenuator.
inline bool hasReturns(thread const Coat& coat, thread const Lobe& lobe)
{
    return kCoatReturns && coat.returns && coat.ratio < 1.f && lobe.roughness > 0.f &&
           (lobe.kind == LOBE_DIELECTRIC || lobe.kind == LOBE_CONDUCTOR);
}

inline float3 coatReturned(thread const Surface& surface, thread const Lobe& lobe, thread float& probability)
{
    thread const Coat& coat = surface.coat;
    const auto escape = shading::coatEscape(dot(coat.normal, surface.wo), lobe.roughness, 1.f / coat.ratio);
    // CookTorranceBsdfLobe::albedo is scale times Fresnel. The extra
    // sampling weight for broad lobes must never enter the return series.
    const float3 a = lobeFresnel(lobe, saturate(dot(lobe.normal, coat.wo))) * lobe.weight * lobe.under;
    const float3 again = a * coatAbsorption(coat, .7071f, .7071f);
    const float3 late = a * again * ((1.f - escape.mFirst) * escape.mLater) /
                        max(1.f - again * (1.f - escape.mLater), .01f);
    const float total = luma(late) + luma(a) * escape.mFirst;
    probability = total > 0.f ? luma(late) / total : 0.f;
    return late;
}

inline float3 returnView(thread const Surface& surface)
{
    const float3 n = surface.coat.normal;
    const float c = dot(n, surface.wo);
    return c < .35f ? normalize(.35f * n + sqrt(1.f - .35f * .35f) * normalize(surface.wo - c * n)) : surface.wo;
}

inline Lobe returnLobe(const device Frame& frame, thread const Lobe& base)
{
    Lobe late = {};
    late.kind = LOBE_RETURN;
    late.normal = base.normal;
    late.roughness = base.roughness * (2.f - base.roughness);
    late.alpha = max(.001f, square(late.roughness));
    late.weight = late.average = float3(1.f);
    late.under = 1.f;
    late.oneMinusAverage = reflectionOneMinusAverage(frame.tables + TABLE_GGX, late.roughness);
    return late;
}

// The cosine is included
// Keep the bent-normal tail and all three paths through the groove. The
// three inner evaluations use the original bump and no terminator fix.
inline Lobe facetLobe(thread const Lobe& bent, thread const shading::NormalFacets& facets)
{
    Lobe result = bent;
    result.normal = facets.mBump;
    if (bent.flags & (LOBE_BRUSHED | LOBE_DIRECTIONAL)) {
        const float3 x = bent.tangent - dot(bent.tangent, result.normal) * result.normal;
        result.tangent = length_squared(x) > 1e-12f ? normalize(x) : basisAround(result.normal).x;
    }
    return result;
}

inline float3 evalFacets(const device Frame& frame, thread const Surface& surface, thread const Lobe& bent,
                         float3 wo, float3 wi, thread float& pdf)
{
    const uint index = (bent.flags >> kFacetShift) - 1;
    const uint geometry = index == kCoatFacet ? 1 : 0;
    thread const auto& facets = surface.facets[geometry];
    const float4 pick = surface.facetPicks[index];
    const float seen = surface.facetSeen[geometry];
    float3 value = evalBare(frame, surface, bent, wo, wi, pdf) * surface.facetRest[index];
    pdf *= pick.w;
    const Lobe bump = facetLobe(bent, facets);
    const float leave = shading::bumpEscape(facets, wi);
    float p;
    if (seen > 0.f) {
        value += evalBare(frame, surface, bump, wo, wi, p, true) * (seen * leave);
        pdf += pick.x * p;
        const float3 turned = shading::mirrorUpright(facets, wi);
        value += evalBare(frame, surface, bump, wo, turned, p, true) *
                 (seen * (1.f - shading::bumpEscape(facets, turned)) * shading::uprightEscape(facets, wi));
        pdf += pick.y * p;
    }
    if (seen < 1.f) {
        value += evalBare(frame, surface, bump, shading::mirrorUpright(facets, wo), wi, p, true) *
                 ((1.f - seen) * leave);
        pdf += pick.z * p;
    }
    return value;
}

inline float3 evalWithFacets(const device Frame& frame, thread const Surface& surface, thread const Lobe& lobe,
                                 float3 wo, float3 wi, thread float& pdf)
{
    if (kFacets && (lobe.flags >> kFacetShift)) return evalFacets(frame, surface, lobe, wo, wi, pdf);
    return evalBare(frame, surface, lobe, wo, wi, pdf);
}

#include "NativeCoatedGlass.h"

inline float3 evalLobe(const device Frame& frame, thread const Surface& surface, thread const Lobe& lobe,
                       float3 wi, thread float& pdf)
{
    if (!kCoat || !(lobe.flags & LOBE_COATED))
        return evalWithFacets(frame, surface, lobe, surface.wo, wi, pdf);
    pdf = 0.f;
    thread const Coat& coat = surface.coat;
    if (coat.ratio == 1.f) {
        const float3 f = evalWithFacets(frame, surface, lobe, surface.wo, wi, pdf);
        return f * coat.through * coatAbsorption(coat, max(dot(coat.normal, surface.wo), 0.f),
                                                 max(dot(coat.normal, wi), 0.f));
    }
    if (coatedGlass(lobe)) return evalCoatedGlass(frame, surface, lobe, wi, pdf);
    float3 inside;
    float ci, bent;
    if (coat.cosine <= 0.f || !refracted(coat.normal, wi, coat.ratio, inside, ci, bent) || ci <= kLightEpsilon) {
        return 0.f;
    }
    float3 f = evalWithFacets(frame, surface, lobe, coat.wo, -inside, pdf);
    const float3 passed = coatAbsorption(coat, coat.cosine, bent);
    if (hasReturns(coat, lobe)) {
        const float jacobian = ci / max(bent, .01f) * square(coat.ratio);
        float probability, latePdf = 0.f;
        const float3 late = coatReturned(surface, lobe, probability);
        const Lobe broad = returnLobe(frame, lobe);
        const float3 back = evalBare(frame, surface, broad, returnView(surface), wi, latePdf);
        pdf = mix(pdf * jacobian, latePdf, probability);
        return (f * (1.f - dielectricFresnel(bent, 1.f / coat.ratio)) * jacobian + back * late) *
               coat.through * passed;
    }
    f *= coat.through * passed * (1.f - coat.exit) / max(1.f - passed * coat.exit * lobeAlbedo(lobe, coat.wo), .01f);
    const float jacobian = ci / max(bent, .01f) * (lobe.diffuse() ? 1.f : coat.ratio * coat.ratio);
    pdf *= jacobian;
    return f * jacobian;
}

inline float3 sampleBare(thread const Lobe& lobe, float3 wo, float2 u)
{
    if (lobe.hairDiffuse()) return sampleHairDiffuse(lobe.normal, wo, u);
    const float3 n = lobe.normal;
    const Basis basis = basisAround(n);
    if (structured(lobe)) {
        const Basis axes = flakeBasis(lobe);
        if (u.x < lobe.reflected) {
            const float3 o = axes.toLocal(wo);
            const auto model = flakeModel(lobe);
            float x, y, z;
            shading::microflakeSample(model, o.x, o.y, o.z, u.x / lobe.reflected, u.y, x, y, z);
            return axes.toGlobal(float3(x, y, z));
        }
        if (lobe.reflected >= 1.f) return 0.f;
        const float2 disk = toDisk(float2((u.x - lobe.reflected) / (1.f - lobe.reflected), u.y));
        return axes.toGlobal(float3(disk, sqrt(max(0.f, 1.f - dot(disk, disk)))));
    }
    if (kFuzz && lobe.kind == LOBE_FABRIC) {
        const Basis aroundThread = basisAround(lobe.tangent);
        const float uMagnitude = abs(2.f * u.x - 1.f);
        const float magnitude = 1.f - pow(uMagnitude, 1.f / (lobe.alpha + 1.f));
        const float cosine = copysign(magnitude, u.x - .5f);
        const float sine = sqrt(max(0.f, 1.f - cosine * cosine));
        const float phi = 2.f * kPi * u.y;
        float3 h = aroundThread.toGlobal(float3(sine * cos(phi), sine * sin(phi), cosine));
        if (dot(n, h) < 0.f) h = -h;
        if (dot(n, wo) <= 1e-6f || dot(h, wo) <= 1e-6f) return 0.f;
        const float3 wi = reflect(-wo, h);
        return dot(n, wi) > 1e-6f ? wi : float3(0.f);
    }
    if (kPigment && lobe.kind == LOBE_POLISHED_MIRROR) return reflect(-wo, n);
    if (lobe.kind == LOBE_LAMBERT || (kToon && lobe.kind == LOBE_TOON_DIFFUSE) || lobe.kind == LOBE_OREN ||
        lobe.kind == LOBE_PIGMENT || lobe.kind == LOBE_VELVET || lobe.kind == LOBE_TRANSLUCENT) {
        const float2 p = toDisk(u);
        const float z = sqrt(max(0.f, 1.f - dot(p, p)));
        return basis.toGlobal(float3(p, lobe.kind == LOBE_TRANSLUCENT ? -z : z));
    }
    const float co = dot(n, wo);
    if (kGlass && (lobe.kind == LOBE_CLEAR || lobe.kind == LOBE_GLASS)) {
        float3 m = n;
        if (lobe.kind == LOBE_GLASS) {
            const float share = glassCosineShare(lobe, co);
            if (u.x < share) {
                const float2 disk = toDisk(float2(u.x / share, u.y));
                return basis.toGlobal(float3(disk, -sqrt(max(0.f, 1.f - dot(disk, disk)))));
            }
            u.x = (u.x - share) / (1.f - share);
            const float tan2 = -square(widened(lobe.alpha, abs(co))) * log(1.f - u.x);
            const float c = 1.f / sqrt(1.f + tan2), s = c * sqrt(tan2), phi = 2.f * kPi * u.y;
            m = basis.toGlobal(float3(s * cos(phi), s * sin(phi), c));
        }
        float3 wi;
        float a, b;
        return refracted(m, wo, lobe.ratio, wi, a, b) ? normalize(wi) : float3(0.f);
    }
    if (kSurfaceExtras && lobe.kind == LOBE_POROUS) {
        shading::VmfDiffuse porous;
        shading::vmfInit(porous, lobe.roughness);
        float dx, dy, dz;
        shading::vmfSample(porous, u.x, u.y, dx, dy, dz);
        return normalize(basis.toGlobal(float3(dx, dy, dz)));
    }
    if (lobe.kind == LOBE_EON || lobe.kind == LOBE_SHEEN) {
        const float3 side = cross(n, wo);
        const float3 x = dot(side, side) > 1e-12f ? normalize(cross(side, n)) : basis.x;
        float dx, dy, dz;
        if (lobe.kind == LOBE_EON) shading::eonSample(co, lobe.roughness, u.x, u.y, dx, dy, dz);
        else shading::ltcSample(co, lobe.roughness, u.x, u.y, dx, dy, dz);
        return normalize(dx * x + dy * cross(n, x) + dz * n);
    }
    if (kBrushed && (lobe.flags & LOBE_BRUSHED)) {
        const float2 wide(widened(lobe.alpha, co), widened(lobe.alphaV, co));
        const float turn = 2.f * kPi * u.y;
        const float2 way = normalize(wide * float2(cos(turn), sin(turn)));
        const float slope = length_squared(way / wide);
        const float c2 = slope / (slope - log(max(u.x, 1e-7f)));
        const float3 x = lobe.tangent;
        const float2 across = sqrt(max(0.f, 1.f - c2)) * way;
        const float3 m = across.x * x + across.y * cross(n, x) + sqrt(c2) * n;
        return normalize(2.f * dot(m, wo) * m - wo);
    }
    const float w = lostEnergyShare(lobe);
    float c;
    const bool compensation = u.x < w;
    if (compensation) {
        const float r = lobe.roughness;
        float power;
        if (kGlass && (lobe.flags & LOBE_COUPLED)) {
            const float x = glassRange(max(lobe.ratio, 1.f / lobe.ratio));
            power = lobe.ratio < 1.f ? (.133f * x + 3.02f) * r * r - (.66f * x + 5.12f) * r + 3.009f
                                     : (.38f * x + 2.4f) * r * r - (.68f * x + 4.34f) * r + 2.57f;
        } else {
            power = lobe.flags & LOBE_BECKMANN ? 2.767f * r * r - 5.4f * r + 2.99412f
                                               : 1.1933f * r * r - 2.0969f * r + 1.3698f;
        }
        c = pow(u.x / w, power);
    } else {
        const float r1 = (u.x - w) / (1.f - w), alpha = widened(lobe.alpha, co);
        if (kSurfaceExtras && (lobe.flags & LOBE_DIRECTIONAL)) {
            float mx, my, mz;
            shading::directionalSample(lobe.flags & LOBE_BECKMANN, alpha, widened(lobe.alphaV, co),
                                       r1, u.y, mx, my, mz);
            const float3 x = lobe.tangent;
            const float3 m = mx * x + my * cross(n, x) + mz * n;
            return normalize(2.f * dot(m, wo) * m - wo);
        }
        c = 1.f / sqrt(1.f + alpha * alpha * (lobe.flags & LOBE_BECKMANN ? -log(max(1.f - r1, 1e-7f))
                                                                        : r1 / max(1.f - r1, 1e-7f)));
    }
    const float s = sqrt(max(0.f, 1.f - c * c)), phi = 2.f * kPi * u.y;
    const float3 m = basis.toGlobal(float3(s * cos(phi), s * sin(phi), c));
    return compensation ? m : normalize(2.f * dot(m, wo) * m - wo);
}

// Same eight deterministic quadrature directions as BsdfNormalFacets.ispc.
inline float2 facetEscape(const device Frame& frame, thread const Surface& surface, thread const Lobe& bump,
                          thread const shading::NormalFacets& facets, float3 wo)
{
    float total = 0.f;
    float2 escape = 0.f;
    for (uint i = 0; i < 8; ++i) {
        const uint reversed = ((i & 1u) << 2) | (i & 2u) | ((i & 4u) >> 2);
        const float3 wi = sampleBare(bump, wo, (float2(i, reversed) + .5f) * .125f);
        float pdf;
        const float3 f = evalBare(frame, surface, bump, wo, wi, pdf, true);
        if (pdf > 0.f) {
            const float weight = (f.r + f.g + f.b) / pdf;
            const float leave = shading::bumpEscape(facets, wi);
            total += weight;
            escape += weight * float2(leave, (1.f - leave) *
                shading::uprightEscape(facets, shading::mirrorUpright(facets, wi)));
        }
    }
    return total > 0.f ? escape / total : float2(0.f);
}

inline void prepareFacets(const device Frame& frame, thread Surface& surface, float3 smooth,
                          uint firstBase, uint coatLobe)
{
    // The CPU builder constructs the groove before applying the coat.
    // The proposal and visibility keep that original view for every path.
    const bool base = shading::initNormalFacets(surface.n, smooth, surface.wo, surface.facets[0]);
    const bool coat = coatLobe < surface.count &&
        shading::initNormalFacets(surface.coatN, smooth, surface.wo, surface.facets[1]);
    if (!base && !coat) return;
    surface.facetSeen.x = base ? shading::bumpVisible(surface.facets[0], surface.wo) : 0.f;
    surface.facetSeen.y = coat ? shading::bumpVisible(surface.facets[1], surface.wo) : 0.f;
    uint nextBase = 0;
    // LayerExit adds the visible physical interfaces before createLobes
    // enables normal facets on the CPU. Only the original base uses them.
    for (uint i = firstBase; i < surface.count; ++i) {
        thread Lobe& lobe = surface.lobes[i];
        if ((lobe.kind != LOBE_DIELECTRIC && lobe.kind != LOBE_CONDUCTOR) ||
            lobe.roughness < kLightEpsilon) continue;
        const bool top = i == coatLobe;
        if (top ? !coat : !base) continue;
        const uint geometry = top ? 1 : 0;
        const uint index = top ? kCoatFacet : nextBase++;
        thread const auto& facets = surface.facets[geometry];
        const float seen = surface.facetSeen[geometry];
        const float3 mirrored = shading::mirrorUpright(facets, surface.wo);
        const Lobe bump = facetLobe(lobe, facets);
        float3 shares = 0.f;
        if (seen > 0.f) shares.xy = seen * facetEscape(frame, surface, bump, facets, surface.wo);
        if (seen < 1.f && dot(mirrored, facets.mBump) > 0.f)
            shares.z = (1.f - seen) * facetEscape(frame, surface, bump, facets, mirrored).x;
        const float rest = max(0.f, 1.f - shares.x - shares.y - shares.z);
        const float4 pick = float4(shares, rest) +
            float4(seen > 0.f ? .06f : 0.f, seen > 0.f ? .06f : 0.f, seen < 1.f ? .06f : 0.f, .06f);
        surface.facetRest[index] = rest;
        surface.facetPicks[index] = pick / dot(pick, float4(1.f));
        lobe.flags |= (index + 1) << kFacetShift;
    }
}

inline float3 sampleWithFacets(thread const Surface& surface, thread const Lobe& lobe, float3 wo, float2 u)
{
    if (!kFacets || !(lobe.flags >> kFacetShift)) return sampleBare(lobe, wo, u);
    const uint index = (lobe.flags >> kFacetShift) - 1;
    const float4 pick = surface.facetPicks[index];
    uint path = 0;
    while (path < 3 && u.x >= pick[path]) u.x -= pick[path++];
    u.x = min(u.x / pick[path], 1.f - 1e-6f);
    if (path == 3) return sampleBare(lobe, wo, u);
    thread const auto& facets = surface.facets[index == kCoatFacet ? 1 : 0];
    const float3 view = path == 2 ? shading::mirrorUpright(facets, wo) : wo;
    const Lobe bump = facetLobe(lobe, facets);
    const float3 wi = sampleBare(bump, view, u);
    return path == 1 ? shading::mirrorUpright(facets, wi) : wi;
}

// A black direction means that nothing goes on. Light that the coat would
// keep inside leaves without bending, as on the CPU: then f and pdf are set,
// because evalLobe() knows nothing about it.
inline float3 sampleLobe(const device Frame& frame, thread const Surface& surface, thread const Lobe& lobe, float2 u,
                         thread bool& trapped, thread float3& f, thread float& pdf)
{
    trapped = false;
    if (lobe.hairSpecular()) {
        // The CPU hair sampler retains its outgoing-only absorption and lobe-selection weights.
        return sampleHairReflection(lobe, surface.hairScattering, surface.wo, u, f, pdf);
    }
    if (kLayered && lobe.kind == LOBE_LAYERS) {
        const Basis basis = basisAround(lobe.normal);
        const shading::LtVec d = shading::ltSample(surface.layers, layerLocal(basis, surface.wo), u.x, u.y);
        return normalize(basis.toGlobal(float3(d.x, d.y, d.z)));
    }
    thread const Coat& coat = surface.coat;
    if (!kCoat || !(lobe.flags & LOBE_COATED) || coat.ratio == 1.f)
        return sampleWithFacets(surface, lobe, surface.wo, u);
    if (coatedGlass(lobe)) return coat.cosine > 0.f ? sampleWithFacets(surface, lobe, coat.wo, u) : float3(0.f);
    const bool returns = hasReturns(coat, lobe);
    if (returns) {
        if (coat.cosine <= 0.f) return 0.f;
        float probability;
        coatReturned(surface, lobe, probability);
        if (u.x < probability) {
            const Lobe broad = returnLobe(frame, lobe);
            return sampleBare(broad, returnView(surface), float2(u.x / probability, u.y));
        }
        if (probability >= 1.f) return 0.f;
        u.x = (u.x - probability) / (1.f - probability);
    }
    const float3 inside = sampleWithFacets(surface, lobe, coat.wo, u);
    float3 wi;
    float a, b;
    const float c = dot(inside, coat.normal);
    if (coat.cosine <= 0.f || c <= 0.f) return 0.f;
    if (refracted(coat.normal, inside, 1.f / coat.ratio, wi, a, b)) return normalize(-wi);
    if (returns) return 0.f;
    trapped = true;
    const float3 passed = coatAbsorption(coat, coat.cosine, c);
    const float jacobian = lobe.diffuse() ? 1.f : coat.ratio * coat.ratio;
    f = evalWithFacets(frame, surface, lobe, coat.wo, inside, pdf) * coat.through * passed * (1.f - coat.exit) * jacobian /
        max(1.f - passed * coat.exit * lobeAlbedo(lobe, coat.wo), .01f);
    pdf *= jacobian;
    return inside;
}

inline float3 lobeAlbedo(thread const Lobe& lobe, float3 wo)
{
    if (lobe.spherical()) return lobe.diffuse() ?
        lobe.weight * (hairDiffuseCosine(lobe.normal, wo) * (kInvPi * kInvPi)) : lobe.weight;
    const float c = saturate(dot(lobe.normal, wo));
    switch (lobe.kind) {
    case LOBE_LAMBERT:
    case LOBE_TOON_DIFFUSE:
    case LOBE_OREN:
    case LOBE_EON:
    case LOBE_POROUS:
    case LOBE_LAYERS:
    case LOBE_FABRIC:
    case LOBE_TRANSLUCENT: return lobe.color * lobe.weight * lobe.under;
    case LOBE_PIGMENT: return pigmentColor(lobe, c, c, true) * lobe.weight * lobe.under;
    case LOBE_FLAKES:
    case LOBE_THREADS: return lobe.average * lobe.weight * lobe.under;
    case LOBE_VELVET:
    case LOBE_SHEEN: return lobe.color * lobe.weight * (lobe.under * lobe.alpha);
    case LOBE_GLASS:
    case LOBE_CLEAR: return lobe.color * lobe.weight * (lobe.under * glassFresnelTransmission(lobe, c));
    default: return (lobeFresnel(lobe, c) * lobe.weight +
                     lobe.average * lobe.average * max(0.f, lobe.roughness - .5f)) * lobe.under;
    }
}

// How much light passes the attenuator under a dielectric lobe. With EON it
// belongs to the view direction above a coat, otherwise to the bent one.
inline float underDielectric(float c, float bent, float ratio, float roughness, float weight, bool directional)
{
    return directional && ratio < 1.f
        ? shading::ggxLayerTransmission(c, roughness, 1.f / ratio, blurredFresnel(c, ratio, weight, roughness), weight)
        : blurredFresnel(bent, ratio, weight, roughness);
}

inline float2 anisoWidths(float roughness, float anisotropy, float minimum)
{
    return max(roughness * float2(1.f - max(anisotropy, 0.f), 1.f - max(-anisotropy, 0.f)), minimum);
}

// Return effective reflection roughness and the added slope variance for
// the coupled transmission, even when reflection itself has zero weight.
inline float2 addSpecular(thread Surface& surface, const device Frame& frame, thread const Lobe& start,
                        float roughness, float3 weight, float minRoughness,
                        float3 variance = float3(0.f), float3 smooth = float3(0.f))
{
    const bool emit = maxOf(weight) >= kLightEpsilon && surface.count < kMaxLobes;
    const bool filteredNormal = kSurfaceExtras && any(variance != float3(0.f));
    if (!emit && !filteredNormal) return float2(max(roughness, minRoughness), 0.f);
    float spread = 0.f;
    Lobe lobe = start;
    lobe.weight = weight;
    lobe.roughness = clamp(roughness, minRoughness, 1.f);
    lobe.alpha = max(.001f, lobe.roughness * lobe.roughness);
    const bool brushed = kBrushed && (lobe.flags & LOBE_BRUSHED);
    float2 widths(lobe.roughness);
    if (brushed) {
        widths = anisoWidths(roughness, lobe.alphaV, minRoughness);
        lobe.alpha = max(.001f, widths.x * widths.x);
        lobe.alphaV = max(.001f, widths.y * widths.y);
        lobe.roughness = .5f * (widths.x + widths.y);
        lobe.average = 0.f;
    }
    if (filteredNormal) {
        const float3 s = surface.tangent - dot(surface.tangent, smooth) * smooth;
        const float3 tangent = dot(s, s) > 1e-20f ? normalize(s) : basisAround(smooth).x;
        const float3 n = lobe.normal;
        const float3 x = brushed ? lobe.tangent : basisAround(n).x;
        shading::DirectionalRoughness filtered;
        shading::filterRoughness(variance, tangent, cross(smooth, tangent), smooth, x, cross(n, x), n,
                                 square(widths.x), square(widths.y), filtered);
        lobe.flags = (lobe.flags & ~LOBE_BRUSHED) | LOBE_DIRECTIONAL;
        spread = filtered.mSpread;
        lobe.tangent = filtered.mTangent;
        lobe.alpha = filtered.mAlphaU;
        lobe.alphaV = filtered.mAlphaV;
        lobe.roughness = sqrt(sqrt(lobe.alpha * lobe.alphaV));
    }
    lobe.oneMinusAverage = 0.f;
    if (maxOf(lobe.average) > 0.f && lobe.roughness > .3f) {
        lobe.oneMinusAverage = lobe.flags & LOBE_COUPLED
            ? glassOneMinusAverage(frame, 1.f / lobe.ratio, lobe.roughness)
            : reflectionOneMinusAverage(frame.tables + (lobe.flags & LOBE_BECKMANN ? TABLE_BECKMANN : TABLE_GGX),
                                        lobe.roughness);
    }
    if (emit) surface.lobes[surface.count++] = lobe;
    return float2(lobe.roughness, spread);
}

inline void packInterface(thread float* p, float3 normal, float3 tangent, float2 width, bool buried)
{
    // A buried mirror gets a little blur, one walk cannot connect two mirrors
    if (buried) width = max(width, .1f);
    p[0] = normal.x, p[1] = normal.y, p[2] = normal.z;
    p[3] = tangent.x, p[4] = tangent.y, p[5] = tangent.z;
    width = min(width * width, 1.f);
    p[6] = width.x, p[7] = width.y;
}

#include "NativeLayerFlux.h"

constant bool kLegacyLayers = kFeatures & FEATURE_LEGACY_LAYERS;

// Return RGB transmission to the original base lobes. The visible interfaces
// and the volume return are additive, so neither receives this transmission.
inline float3 addPhysicalLayers(thread Surface& surface, const device Frame& frame, const device Tile* tiles,
                               const device Material& material, thread const GraphContext& ctx, float minRoughness,
                               const device float* optical, float blend, bool dielectricTable, float nm)
{
    if (dot(ctx.normal, surface.wo) <= 0.f) return 1.f;
    const device PhysicalLayers& set = frame.physicalLayers[material.layers];
#define AMOUNT(slot) average(evaluate(frame, tiles, slot, ctx))
    const bool quality = set.accurate && !optical && !dielectricTable;
    const bool metal = AMOUNT(material.metallic) == 1.f && AMOUNT(material.specular) == 1.f &&
        AMOUNT(material.secondarySpecular) == 0.f && (quality ||
        (AMOUNT(material.roughness) >= .1f && AMOUNT(material.anisotropy) == 0.f));
    const bool complexBase = set.complexBase ||
        (kIridescence && material.iridescenceTarget && surface.iris.amount > 0.f) || AMOUNT(material.coat) != 0.f ||
        AMOUNT(material.transmission) != 0.f || AMOUNT(material.fuzz) != 0.f ||
        AMOUNT(material.translucency) != 0.f || length_squared(ctx.normal - surface.n) > 1e-12f;
    const bool pigment = !complexBase && AMOUNT(material.specular) == 0.f && AMOUNT(material.diffuseRoughness) == 0.f;
    bool accurate = quality && !complexBase && (pigment || metal);
    float2 roughAniso[kPhysicalLayers];
    int coated = -1;
    const device float* layerFilm = nullptr;
    float layerBlend = 0.f;
    float3 buriedResponse[kPhysicalLayers] = {};
    int original[kPhysicalLayers];
    thread float* table = surface.layers;
    const Basis basis = basisAround(ctx.normal);
    const float3 dp = basis.toLocal(surface.tangent);
    int count = 0;
    float gaps = 1.f;
    for (int i = 0; i < kPhysicalLayers; ++i) {
        const device auto& layer = set.layer[i];
        const float mask = saturate(AMOUNT(layer.mask));
        if (mask <= 0.f) continue;
        const float givenIor = AMOUNT(layer.ior), thickness = max(0.f, AMOUNT(layer.thickness));
        const float3 passes = evaluate(frame, tiles, layer.absorption, ctx);
        const float3 scatter = max(evaluate(frame, tiles, layer.scattering, ctx), 0.f);
        original[count] = i;
        const bool filmed = nm > 0.f && layer.film[0] != 0;
        if (filmed) {
            accurate = false;
            coated = count;
            const bool mapped = material.filmThickness.texture != -1;
            layerFilm = filmSlice(frame.curves + layer.film[0] - 1, mapped, nm, layerBlend);
            const float mu = saturate(dot(ctx.normal, surface.wo));
            for (int j = 0; j < count; ++j) {
                const float eta = table[LT_HEADER + j * LT_STRIDE + 9];
                const float inside = sqrt(max(0.f, 1.f - (1.f - mu * mu) / (eta * eta)));
                float b;
                const int offset = layer.film[1 + original[j]] - 1;
                const device float* response = filmSlice(frame.curves + offset, mapped, nm, b);
                buriedResponse[j] = filmFresnel(response, b, inside);
            }
        }
        // The first layer may be nothing but air
        if (!filmed && !count && givenIor <= 1.f && (thickness <= 0.f || (all(passes >= 1.f) && all(scatter <= 0.f)))) continue;
        // LayerExit adapts the chosen shading-space normal once, before
        // LayerFlux projects the surface tangent onto each interface.
        const float3 raw = evaluate(frame, tiles, layer.normal, ctx);
        const float squared = dot(raw, raw);
        const float3 ns = squared > 1e-12f && squared < 1e12f && dot(raw, ctx.normal) > 0.f
                        ? normalize(raw) : ctx.normal;
        const float3 mirror = adaptNormal(ns, surface.ng, surface.wo);
        const float3 localNormal = basis.toLocal(mirror);
        const float3 n = localNormal.z > 0.f ? normalize(localNormal) : float3(0.f, 0.f, 1.f);
        float3 along = dp - dot(dp, n) * n;
        along = dot(along, along) > 1e-12f ? normalize(along) : basisAround(n).x;
        const float ior = clamp(givenIor, 1.f, 3.f);
        const float roughness = clamp(AMOUNT(layer.roughness), 0.f, 1.f);
        const float anisotropy = clamp(AMOUNT(layer.anisotropy), -.99f, .99f);
        const float2 stretch = sqrt(float2(1.f + anisotropy, 1.f - anisotropy));

        if ((filmed || ior != 1.f) && gaps > 0.f) {
            Lobe lobe = {};
            if (filmed) {
                lobe.film = layerFilm;
                lobe.filmBlend = layerBlend;
            }
            lobe.kind = LOBE_DIELECTRIC;
            lobe.normal = mirror;
            lobe.ratio = 1.f / ior;
            lobe.weight = mask * gaps;
            lobe.under = 1.f;
            lobe.roughness = max(roughness, minRoughness);
            lobe.alpha = max(.001f, lobe.roughness * lobe.roughness);
            lobe.tangent = basis.toGlobal(along);
            lobe.alphaV = lobe.alpha;
            if (anisotropy != 0.f && lobe.roughness > 0.f) {
                const float2 widths = max(min(roughness * stretch, 1.f), minRoughness);
                lobe.flags = LOBE_BRUSHED | LOBE_BECKMANN;
                lobe.roughness = .5f * (widths.x + widths.y);
                lobe.alpha = max(.001f, widths.x * widths.x);
                lobe.alphaV = max(.001f, widths.y * widths.y);
            }
            surface.lobes[surface.count++] = lobe;
        }
        gaps *= 1.f - mask;

        thread float* p = table + LT_HEADER + count * LT_STRIDE;
        packInterface(p, n, along, max(roughness, minRoughness) * stretch, count > 0);
        p[8] = mask;
        p[9] = ior;
        p[10] = min(thickness, 1e6f);
        const float3 axis = layer.particles == 2 ? along : n;
        for (int c = 0; c < 3; ++c) {
            p[11 + c] = passes[c] <= 0.f ? 1e30f : -log(min(1.f, passes[c]));
            p[14 + c] = min(scatter[c], 1e6f);
            p[19 + c] = axis[c];
        }
        p[17] = clamp(AMOUNT(layer.phase), -.95f, .95f);
        p[18] = layer.particles;
        p[22] = AMOUNT(layer.particleRoughness);
        p[23] = 0.f;
        roughAniso[count] = float2(max(roughness, minRoughness), anisotropy);
        if (maxOf(scatter) * thickness > 8.f) accurate = false;
        ++count;
    }
    if (!count) return 1.f;

    table[LT_COUNT] = count;
    table[LT_METAL] = metal;
    const float3 r = metal ? clamp(evaluate(frame, tiles, material.metallicColor, ctx), 0.f, .999f)
                               : saturate(evaluate(frame, tiles, material.albedo, ctx));
    float3 eta = 1.f, k = 0.f;
    if (metal) {
        const float3 edge = clamp(evaluate(frame, tiles, material.metallicEdgeColor, ctx), 0.f, .999f);
        const float3 root = sqrt(r);
        eta = edge * (1.f - r) / (1.f + r) + (1.f - edge) * (1.f + root) / (1.f - root);
        k = sqrt(max(float3(0.f), r * (eta + 1.f) * (eta + 1.f) - (eta - 1.f) * (eta - 1.f)) / (1.f - r));
    }
    for (int c = 0; c < 3; ++c) {
        table[LT_ALBEDO + c] = pigment || metal ? r[c] : 1.f;
        table[LT_ETA + c] = eta[c];
        table[LT_K + c] = k[c];
    }
    const float3 x = length_squared(dp.xy) > 1e-12f ? float3(normalize(dp.xy), 0.f) : float3(1.f, 0.f, 0.f);
    const float2 brush = brushingDirection(evaluate(frame, tiles, material.shadingTangent, ctx).xy);
    const float3 way = brush.x * x + brush.y * float3(-x.y, x.x, 0.f);
    const float base = max(saturate(AMOUNT(material.roughness)), minRoughness);
    const float a = clamp(AMOUNT(material.anisotropy), -1.f, 1.f);
    packInterface(table + LT_BASE, float3(0.f, 0.f, 1.f), way,
                  base * float2(1.f - max(a, 0.f), 1.f - max(-a, 0.f)), true);
#undef AMOUNT

    if (kLegacyLayers && !accurate) {
        // The entire stack switches together after the final optical depth
        // is known. Even isotropic legacy coats use the two-width Beckmann path.
        for (uint j = 0; j < surface.count; ++j) {
            if (surface.lobes[j].roughness > 0.f) surface.lobes[j].flags |= LOBE_BRUSHED | LOBE_BECKMANN;
        }
        float3 back, transmission;
        layerFlux(table, basis.toLocal(surface.wo), roughAniso, optical, blend, coated,
                  layerFilm, layerBlend, buriedResponse, back, transmission);
        if (maxOf(back) > 0.f && surface.count < kMaxLobes) {
            Lobe scatter = {};
            scatter.kind = LOBE_LAMBERT;
            scatter.normal = ctx.normal;
            scatter.color = back;
            scatter.weight = 1.f;
            scatter.under = 1.f;
            scatter.roughness = 1.f;
            surface.lobes[surface.count++] = scatter;
        }
        return transmission;
    }
    if (surface.count < kMaxLobes) {
        Lobe lobe = {};
        lobe.kind = LOBE_LAYERS;
        lobe.normal = ctx.normal;
        lobe.color = max(r, .1f);       // only for its chance
        lobe.weight = 1.f - gaps;
        lobe.under = 1.f;
        lobe.roughness = 1.f;
        surface.lobes[surface.count++] = lobe;
    }
    return gaps;
}

inline float3 slopeCovariance(const device Frame& frame, const device Tile* tiles,
                              const device Material& material, thread const GraphContext& ctx, float side,
                              float inputDial)
{
    const float scale = normalVarianceScale(material, inputDial);
    if (material.normalVarianceMoments < 0) {
        return evaluate(frame, tiles, material.normalVariance, ctx) * scale;
    }
    const device Texture& texture = frame.textures[material.normalVariance.texture];
    if (!(texture.flags & TEXTURE_WRAP) && (any(ctx.st < 0.f) || any(ctx.st > 1.f))) return 0.f;
    const float3 a = sampleTexture(frame, tiles, material.normalVariance.texture, ctx.st, ctx.footprint);
    const float3 b = sampleTexture(frame, tiles, material.normalVarianceMoments, ctx.st, ctx.footprint);
    const float2 v = max(float2(a.z, b.x) - a.xy * a.xy, 0.f);
    const float c = b.y - a.x * a.y;
    if (!isfinite(v.x + v.y + c)) return 0.f;
    const float2 flip = select(float2(1.f), float2(-1.f), float2(texture.scaleX, texture.scaleY) < 0.f);
    const float2 s = flip * float2(texture.rotationCos, texture.rotationSin);
    const float2 t = flip * float2(-texture.rotationSin, texture.rotationCos);
    return scale * float3(dot(s * s, v) + 2.f * s.x * s.y * c,
                                                 dot(t * t, v) + 2.f * t.x * t.y * c,
                                                 side * (dot(s * t, v) + (s.x * t.y + s.y * t.x) * c));
}

struct GradedColors
{
    float3 emission, albedo, metal, edge, fuzz, transmission, diffuseTransmission, primary, secondary;
};

inline float3 gradeValue(float3 v, float amount, float hue, float sat, float3 gain)
{
    const float3 rgb = mapHueShift(v, hue);
    const float y = dot(rgb, float3(.212671f, .715160f, .072169f));
    return max(0.f, mix(v, (y + (rgb - y) * sat) * gain, amount));
}

// Resolve each bound control once per hit. Moonshine applies outer
// corrections first and preserves emission above one between passes.
inline void gradeColors(const device Frame& frame, const device Tile* tiles, thread const GraphContext& ctx,
                        uint index, thread GradedColors& c)
{
    while (index) {
        const device ColorCorrection& g = frame.corrections[index - 1];
        index = g.next;
        const float amount = saturate(average(evaluate(frame, tiles, g.amount, ctx)));
        if (amount <= kMapEpsilon) continue;
        const float hue = average(evaluate(frame, tiles, g.hue, ctx));
        const float sat = max(0.f, average(evaluate(frame, tiles, g.saturation, ctx)));
        const float3 gain = average(evaluate(frame, tiles, g.gain, ctx)) * mapTmiScale(evaluate(frame, tiles, g.tmi, ctx));
        c.emission = gradeValue(c.emission, amount, hue, sat, gain);
        c.albedo = saturate(gradeValue(c.albedo, amount, hue, sat, gain));
        c.metal = saturate(gradeValue(c.metal, amount, hue, sat, gain));
        c.edge = saturate(gradeValue(c.edge, amount, hue, sat, gain));
        c.fuzz = saturate(gradeValue(c.fuzz, amount, hue, sat, gain));
        c.transmission = saturate(gradeValue(c.transmission, amount, hue, sat, gain));
        c.diffuseTransmission = saturate(gradeValue(c.diffuseTransmission, amount, hue, sat, gain));
        c.primary = saturate(gradeValue(c.primary, amount, hue, sat, gain));
        c.secondary = saturate(gradeValue(c.secondary, amount, hue, sat, gain));
    }
}

inline float adjustmentValue(const device Frame& frame, thread const Hit& hit, int offset, float missing)
{
    if (offset < 0) return missing;
    const float v = readPrimvar(frame, hit, offset, 1).x;
    return isfinite(v) ? v : missing;
}

inline float2 adjustmentPair(const device Frame& frame, thread const Hit& hit, const device int* keys,
                             float2 v, float amount, bool clampValue)
{
    if (keys[0] < 0 || amount <= kMapEpsilon) return v;
    const float target = adjustmentValue(frame, hit, keys[0], INFINITY);
    if (isfinite(target)) {
        v = mix(v, float2(target), amount * adjustmentValue(frame, hit, keys[1], 1.f));
        if (clampValue) v = saturate(v);
    }
    v *= mix(1.f, adjustmentValue(frame, hit, keys[2], 1.f), amount);
    return clampValue ? saturate(v) : v;
}

inline void adjustColors(const device Frame& frame, thread const Hit& hit, const device Adjustment& a,
                         float amount, thread GradedColors& c)
{
    if (a.disableDiffuse) c.albedo = 0.f;
    if (amount <= kMapEpsilon || a.color[0] < 0) return;
    const float h = adjustmentValue(frame, hit, a.color[0], 0.f);
    const float s = adjustmentValue(frame, hit, a.color[1], 1.f);
    const float3 rgb = readPrimvar(frame, hit, a.color[3], 3);
    const float3 g = adjustmentValue(frame, hit, a.color[2], 1.f) * (isfinite(rgb.x) ? rgb : float3(1.f));
    c.albedo = saturate(gradeValue(c.albedo, amount, h, s, g));
    c.metal = saturate(gradeValue(c.metal, amount, h, s, g));
    c.edge = saturate(gradeValue(c.edge, amount, h, s, g));
    c.fuzz = saturate(gradeValue(c.fuzz, amount, h, s, g));
    c.transmission = saturate(gradeValue(c.transmission, amount, h, s, g));
    c.diffuseTransmission = saturate(gradeValue(c.diffuseTransmission, amount, h, s, g));
}

#include "NativeUsdParameters.h"

inline void buildSurface(thread Surface& surface, const device Frame& frame,
                         const device Tile* tiles, const device Material& material,
                         thread const GraphContext& ctx, float3 smooth, float side, bool entering, float minRoughness,
                         bool diffuseOnly, bool walks, uint flags)
{
    surface.count = 0;
    surface.emission = evaluate(frame, tiles, material.emission, ctx);
    if (material.flags & MATERIAL_DWA_EMISSION) surface.emission = max(float3(0.f), surface.emission);
    surface.scatter = {};
    if ((kExtraFeatures & EXTRA_HAIR_DIFFUSE) && material.hairModel == HAIR_DIFFUSE) {
        buildHairDiffuse(surface, frame, tiles, material, ctx, walks);
        return;
    }
    if ((kExtraFeatures & EXTRA_HAIR_DIFFUSE) && material.hairModel == HAIR_REFLECTION) {
        buildHairReflection(surface, frame, tiles, material, ctx, diffuseOnly, minRoughness);
        return;
    }
#define VALUE(name) evaluate(frame, tiles, material.name, ctx)
#define AMOUNT(name) saturate(average(VALUE(name)))

    const bool adjust = kAdjust && material.adjustment;
    const bool grade = adjust || (kCorrection && material.correction);
    float2 adjustedSpecular = 0.f;
    float4 adjustedRoughness = 0.f;
    GradedColors colors;
    if (grade) {
        colors = GradedColors{max(surface.emission, 0.f), saturate(VALUE(albedo)),
            saturate(VALUE(metallicColor)), saturate(VALUE(metallicEdgeColor)), saturate(VALUE(fuzzColor)),
            saturate(VALUE(transmissionColor)), kTranslucent ? saturate(VALUE(translucencyColor)) * AMOUNT(translucency) : float3(0.f),
            material.iridescenceTarget ? saturate(VALUE(irisPrimary)) : float3(0.f),
            material.iridescenceTarget ? saturate(VALUE(irisSecondary)) : float3(0.f)};
        if (kCorrection) gradeColors(frame, tiles, ctx, material.correction, colors);
        if (adjust) {
            const device Adjustment& a = frame.adjustments[material.adjustment - 1];
            const float amount = saturate(average(evaluate(frame, tiles, a.amount, ctx)));
            const float scale = a.emissionMode == 2 ? 1.f : a.emissionMode == 1 ? amount : 0.f;
            colors.emission = max(0.f, colors.emission + scale * evaluate(frame, tiles, a.emission, ctx));
            adjustColors(frame, *ctx.hit, a, amount, colors);
            adjustedSpecular = adjustmentPair(frame, *ctx.hit, a.specular,
                float2(a.disableSpecular ? 0.f : AMOUNT(specular), a.disableCoat ? 0.f : AMOUNT(coat)), amount, true);
            adjustedRoughness.xy = adjustmentPair(frame, *ctx.hit, a.roughness,
                float2(AMOUNT(roughness), AMOUNT(secondaryRoughness)), amount, true);
            adjustedRoughness.zw = adjustmentPair(frame, *ctx.hit, a.roughness,
                float2(AMOUNT(coatRoughness), AMOUNT(fuzzRoughness)), amount, true);
            if (amount > kMapEpsilon && a.roughness[3] >= 0) {
                float4 limits;
                for (int j = 0; j < 4; ++j) limits[j] = adjustmentValue(frame, *ctx.hit, a.roughness[3 + j], INFINITY);
                if (all(isfinite(limits)) && limits.x != limits.y) {
                    const float4 remap = (adjustedRoughness - limits.x) * (limits.w - limits.z) /
                                         (limits.y - limits.x) + limits.z;
                    adjustedRoughness = saturate(mix(adjustedRoughness, remap, amount));
                }
            }
        }
        surface.emission = colors.emission;
    }

    if (kIridescence && material.iridescenceTarget) {
        thread Iridescence& iris = surface.iris;
        iris.amount = AMOUNT(iridescence);
        iris.thickness = max(0.f, average(VALUE(irisThickness)));
        iris.exponent = max(0.f, average(VALUE(irisExponent)));
        iris.normal = AMOUNT(irisNormal);
        iris.grazing = AMOUNT(irisGrazing);
        iris.count = material.irisCount;
        iris.offset = material.irisRamp;
        iris.hsv = material.irisHSV;
        iris.flip = material.hueFlip;
        if (!iris.count) {
            iris.primary = saturate((grade ? colors.primary : VALUE(irisPrimary)));
            iris.secondary = saturate((grade ? colors.secondary : VALUE(irisSecondary)));
        }
    }

    const SurfaceIndices indices = usdSurfaceIndices(frame, tiles, material, ctx);
    const float specular = diffuseOnly ? 0.f : (adjust ? adjustedSpecular.x : AMOUNT(specular));
    const float metallic = diffuseOnly ? 0.f : AMOUNT(metallic);
    const float nm = kSurfaceExtras && entering && !diffuseOnly &&
            (material.conductorFilm >= 0 || material.dielectricFilm >= 0 || material.filmTarget >= 3)
        ? clamp(average(VALUE(filmThickness)), 0.f, float(kFilmMaxNm)) : 0.f;
    const bool mappedFilm = material.filmThickness.texture != -1;
    float dielectricBlend = 0.f;
    const device float* dielectricFilm = nm > 0.f && material.dielectricFilm >= 0
        ? filmSlice(frame.curves + material.dielectricFilm, mappedFilm, nm, dielectricBlend) : nullptr;
    float transmission = diffuseOnly || !kGlass ? 0.f : AMOUNT(transmission);
    if (kGlass && (material.flags & MATERIAL_OPACITY) && !diffuseOnly) {
        transmission = usdUsesCutout(frame, tiles, material, ctx) ? 0.f : 1.f - transmission;
    }
    // Use the same response for the base lobe and the refraction
    // correction inside each covered column, including zero-thickness gaps.
    float conductorBlend = 0.f;
    const device float* conductor = nullptr;
    if (kSurfaceExtras && specular * metallic > 0.f) {
        if (nm > 0.f && material.conductorFilm >= 0)
            conductor = filmSlice(frame.curves + material.conductorFilm, mappedFilm, nm, conductorBlend);
        else if (material.metalFilm >= 0)
            conductor = frame.curves + material.metalFilm;
    }
    const bool coatedBase = dielectricFilm && (material.filmTarget == 2 ? (adjust ? adjustedSpecular.y : AMOUNT(coat)) > 0.f :
                            metallic < 1.f && max(specular, transmission) > 0.f);
    const float3 layerTransmission = kLayered && material.layers >= 0 && entering && !diffuseOnly
        ? addPhysicalLayers(surface, frame, tiles, material, ctx, minRoughness, conductor, conductorBlend, coatedBase, nm)
        : float3(1.f);
    const uint firstBase = surface.count;
    const float second = AMOUNT(secondarySpecular);
    float roughness = (adjust ? adjustedRoughness.x : AMOUNT(roughness));
    float secondRoughness = second > 0.f ? (adjust ? adjustedRoughness.y : AMOUNT(secondaryRoughness)) : 0.f;
    float lostBumps = 0.f;
    if (material.normalFiltering > 0.f && surface.normalLength != 1.f) {
        // Toksvig: the bumps the image pyramid lost become roughness
        const float remains = clamp(mix(1.f, surface.normalLength, surface.inputNormalDial), .01f, 1.f);
        lostBumps = (1.f - remains) / remains;
        roughness = mix(roughness, sqrt(lostBumps + roughness * roughness), material.normalFiltering);
        secondRoughness = mix(secondRoughness, sqrt(lostBumps + secondRoughness * secondRoughness), material.normalFiltering);
    }
    const float3 mirror = adaptNormal(surface.n, surface.ng, surface.wo);
    const float c = max(0.f, dot(mirror, surface.wo));
    const float cn = max(0.f, dot(material.flags & MATERIAL_WALK_NORMAL_MAP ? surface.n : smooth, surface.wo));
    const bool eon = material.flags & MATERIAL_EON;
    const bool thin = flags & MATERIAL_THIN;
    const bool outside = entering || thin;
    float above = 1.f;             // passes the fuzz
    float walkUnder = 1.f;          // the walk sees every layer with one normal
    float3 filmWalkUnder = 1.f;

    const float fuzz = !kFuzz || diffuseOnly || !entering ? 0.f : AMOUNT(fuzz);
    uint belowFuzz = firstBase;
    float3 fuzzTransmission = 1.f;
    if (kFlakes && fuzz > 0.f && material.fuzzStructure) {
        const bool threads = material.fuzzStructure == 2;
        Lobe flake = {};
        flake.kind = threads ? LOBE_THREADS : LOBE_FLAKES;
        flake.normal = surface.fuzzN;
        flake.roughness = (adjust ? adjustedRoughness.w : AMOUNT(fuzzRoughness));
        flake.alpha = max(.001f, square(flake.roughness));
        flake.alphaV = max(0.f, average(VALUE(fuzzDensity)));
        flake.color = saturate((grade ? colors.fuzz : VALUE(fuzzColor)));
        flake.weight = fuzz;
        flake.under = 1.f;
        const float angle = average(VALUE(fuzzThreadAngle)) * (kPi / 180.f);
        const float3 u = surface.tangent;
        float3 t = cos(angle) * u + sin(angle) * cross(flake.normal, u);
        t -= flake.normal * dot(t, flake.normal);
        const float len = dot(t, t);
        flake.tangent = len > 1e-12f && len < 1e12f ? normalize(t) : basisAround(flake.normal).x;
        const auto model = flakeModel(flake);
        float3 o = flakeBasis(flake).toLocal(surface.wo);
        o.z = max(o.z, .01f);
        o = normalize(o);
        const auto view = shading::microflakeResponse(model, threads, flake.roughness, o.x, o.y, o.z);
        const auto mean = shading::microflakeResponse(model, threads, flake.roughness, .5774f, .5774f, .5774f);
        const float white = maxOf(flake.color);
        const float total = shading::microflakeReflectance(view, white);
        flake.reflected = total > 0.f ? clamp(white * view.single / total, .1f, 1.f) : 1.f;
        for (int c = 0; c < 3; ++c) {
            flake.k[c] = shading::microflakeMultiple(view, flake.color[c]);
            flake.average[c] = shading::microflakeReflectance(view, flake.color[c]);
            fuzzTransmission[c] = mix(1.f, shading::microflakeBelow(view, mean, flake.color[c]), fuzz);
        }
        surface.lobes[surface.count++] = flake;
        belowFuzz = surface.count;
    } else if (kFuzz && fuzz > 0.f) {
        const bool ltc = material.flags & MATERIAL_LTC_FUZZ;
        const float given = (adjust ? adjustedRoughness.w : AMOUNT(fuzzRoughness));
        if (ltc || given > 0.f) {
            Lobe lobe = {};
            lobe.kind = ltc ? LOBE_SHEEN : LOBE_VELVET;
            lobe.normal = surface.fuzzN;
            lobe.color = saturate((grade ? colors.fuzz : VALUE(fuzzColor)));
            const float blur = ltc ? given : saturate(.05f + given);
            lobe.roughness = clamp(blur, .05f, 1.f);
            const float co = max(0.f, dot(surface.fuzzN, surface.wo));
            lobe.weight = fuzz;
            lobe.under = 1.f;
            lobe.alpha = ltc ? shading::ltcAlbedo(co, given) : velvetAlbedo(frame, co, lobe.roughness);
            if (ltc) lobe.roughness = given;
            else lobe.oneMinusAverage = 1.f / frame.tables[TABLE_VELVET_SCALE + clamp(int(lobe.roughness * 20.f - 1.f), 0, 19)];
            surface.lobes[surface.count++] = lobe;
            const float covers = fuzz * (material.flags & MATERIAL_ABSORBING_FUZZ ? 1.f : maxOf(lobe.color));
            above = 1.f - covers * (ltc ? lobe.alpha : velvetAlbedo(frame, co, blur));
            walkUnder = 1.f - covers * (ltc ? shading::ltcAlbedo(cn, given) : velvetAlbedo(frame, cn, blur));
        }
    }

    float fabricThrough = 1.f;
    if (kFuzz && material.fabric) {
        const float spec = 1.f - AMOUNT(fabricDiffuse);
        if (diffuseOnly) {
            fabricThrough = 1.f - spec;
        } else if (spec > 0.f) {
            const float3 n = (material.flags & MATERIAL_NORMAL_MAP) ? mirror : surface.n;
            const float3 reference = material.fabric & FABRIC_UV_TANGENT ? surface.tangent : float3(1.f, 0.f, 0.f);
            const float3 side = cross(n, reference);
            const float3 y = dot(side, side) > 1e-20f ? normalize(side) : basisAround(n).y;
            const Basis basis = {cross(y, n), y, n};
            const float3 warp = VALUE(warpDirection);
            const float3 direction = dot(warp, warp) > 1e-20f ? normalize(warp) : float3(1.f, 0.f, 0.f);
            const float3 warpColor = saturate(VALUE(warpColor));
            const float warpWidth = AMOUNT(warpRoughness);
            const bool independent = material.fabric & FABRIC_INDEPENDENT_WEFT;
            const float3 weftColor = independent ? saturate(VALUE(weftColor)) : warpColor;
            const float weftWidth = independent ? AMOUNT(weftRoughness) : warpWidth;
            const float elevation = clamp(average(VALUE(warpElevation)), -89.f, 89.f) * (kPi / 180.f);
            const float sine = sin(elevation), cosine = cos(elevation);
            for (int i = 0; i < 2; ++i) {
                const float weight = spec * (i ? 1.f - material.warpCoverage : material.warpCoverage);
                const float3 color = i ? weftColor : warpColor;
                if (weight <= 0.f || maxOf(color) <= 0.f) continue;
                const float3 axis = i ? float3(-direction.y, direction.x, direction.z)
                    : float3(direction.x * cosine - direction.z * sine, direction.y,
                             direction.x * sine + direction.z * cosine);
                Lobe fabric = {};
                fabric.kind = LOBE_FABRIC;
                fabric.normal = n;
                fabric.tangent = normalize(basis.toGlobal(axis));
                fabric.roughness = clamp(max(i ? weftWidth : warpWidth, minRoughness), .05f, 1.f);
                fabric.alpha = ceil(1.f + 29.f * square(1.f - fabric.roughness));
                fabric.color = color;
                fabric.weight = weight;
                fabric.under = above;
                surface.lobes[surface.count++] = fabric;
                fabricThrough -= weight;
            }
        }
    }

    Lobe lobe = {};
    lobe.normal = mirror;
    lobe.under = above;

    uint coated = 0;
    uint coatLobe = kMaxLobes;
    float bent = c;                 // cosine of the view direction below the coat
    surface.coat = {};
    surface.coat.ratio = 1.f;
    surface.coat.returns = kCoatReturns && (flags & MATERIAL_COAT_RETURNS);
    const bool layered = material.flags & MATERIAL_LAYERED_COAT;
    const float coat = !kCoat || diffuseOnly || (layered && !entering) ? 0.f : (adjust ? adjustedSpecular.y : AMOUNT(coat));
    // DwaBase::resolveOuterSpecularParams adds independent crossing slope
    // variances, before applying the path's roughness floor.
    float internal = 0.f;
    if (kCoat && entering && coat > 0.f && (flags & MATERIAL_COAT_DARKEN)) {
        const float eta = indices.coat;
        internal = max(0.f, 1.f - (1.f - square((eta - 1.f) / (eta + 1.f))) / square(eta));
    }
    bool polished = false;
    if (kPigment && (flags & MATERIAL_PIGMENT) && (flags & MATERIAL_BENDING_COAT) && !thin &&
        entering && coat > 0.f && specular == 0.f && transmission == 0.f && fuzz == 0.f &&
        AMOUNT(diffuseRoughness) == 0.f && AMOUNT(translucency) == 0.f &&
        !(flags & MATERIAL_WALK) && !(material.filmTarget == 2 && dielectricFilm)) {
        const float3 n = surface.coatN;
        polished = shading::supportsPigmentCoat(indices.coat, dot(n, surface.wo),
                     max((adjust ? adjustedRoughness.z : AMOUNT(coatRoughness)), minRoughness), length_squared(n - surface.n),
                     length_squared(n - adaptNormal(n, surface.ng, surface.wo)));
    }
    if (polished) {
        // The pigment accounts for both crossings. No ordinary attenuator.
        if (indices.coat > 1.f) {
            Lobe delta = {};
            delta.kind = LOBE_POLISHED_MIRROR;
            delta.normal = surface.coatN;
            delta.ratio = 1.f / indices.coat;
            delta.weight = coat;
            delta.under = 1.f;
            surface.lobes[surface.count++] = delta;
        }
    } else if (kCoat && coat > 0.f) {
        if (entering && (flags & MATERIAL_COAT_ROUGHEN)) {
            const float mu = saturate(dot(smooth, surface.wo));
            const float t = sqrt(max(square(indices.coat) - 1.f + square(mu), kMapEpsilon));
            const float width = (adjust ? adjustedRoughness.z : AMOUNT(coatRoughness)) * sqrt(min(.5f * abs(1.f - mu / t), 1.f));
            const float spread = 2.f * square(square(width));
            roughness = mix(roughness, sqrt(sqrt(min(1.f, square(square(roughness)) + spread))), coat);
            secondRoughness = mix(secondRoughness, sqrt(sqrt(min(1.f, square(square(secondRoughness)) + spread))), coat);
        }
        const float coatRoughness = clamp((adjust ? adjustedRoughness.z : AMOUNT(coatRoughness)), minRoughness, 1.f);
        lobe.kind = LOBE_DIELECTRIC;
        lobe.film = material.filmTarget == 2 ? dielectricFilm : nullptr;
        lobe.filmBlend = dielectricBlend;
        lobe.ratio = outside ? 1.f / indices.coat : indices.coat;
        lobe.average = dielectricAverage(1.f / lobe.ratio);
        lobe.flags = flags & MATERIAL_BECKMANN_COAT ? LOBE_BECKMANN : 0;
        if (layered) {
            thread Coat& top = surface.coat;
            lobe.normal = adaptNormal(surface.coatN, surface.ng, surface.wo);
            top.normal = lobe.normal;
            top.weight = coat;
            top.thickness = max(0.f, average(VALUE(coatThickness)));
            top.color = saturate(VALUE(coatColor));
            const bool absorbs = top.thickness > 0.f && any(top.color != 1.f);
            const bool bends = (flags & MATERIAL_BENDING_COAT) && !thin && indices.coat != 1.f;
            if (((flags & MATERIAL_BENDING_COAT) && !thin) || absorbs) lobe.average = 0.f;
            if (!absorbs) top.thickness = 0.f;
            const float topCosine = max(0.f, dot(top.normal, surface.wo));
            if (kSurfaceExtras && lobe.film) {
                const float spread = saturate(1.f - pow(1.f - coatRoughness * coatRoughness, 3.f));
                top.through = filmTransmission(lobe, topCosine, coat, spread);
                filmWalkUnder *= filmTransmission(lobe, cn, coat, spread);
            } else {
                top.through = blurredFresnel(topCosine, lobe.ratio, coat, coatRoughness);
                walkUnder *= blurredFresnel(cn, lobe.ratio, coat, coatRoughness);
            }
            if (bends) {
                top.ratio = lobe.ratio;
                float3 wo;
                float co;
                if (!refracted(top.normal, surface.wo, top.ratio, wo, co, top.cosine) || co <= kLightEpsilon) {
                    top.cosine = 0.f;
                }
                top.wo = -wo;
                top.exit = dielectricFresnel(top.cosine, 1.f / top.ratio);
                bent = max(0.f, dot(mirror, top.wo));
            }
            coated = LOBE_COATED;
        }
        if (kIridescence && material.iridescenceTarget == 2) lobe.flags |= LOBE_IRIDESCENT;
        const uint beforeCoat = surface.count;
        addSpecular(surface, frame, lobe, coatRoughness, coat, minRoughness);
        if (surface.count > beforeCoat) coatLobe = beforeCoat;
        lobe.normal = mirror;
        lobe.film = nullptr;
    }

    lobe.flags = coated | (flags & MATERIAL_BECKMANN ? LOBE_BECKMANN : 0);
    if (kIridescence && material.iridescenceTarget == 1) lobe.flags |= LOBE_IRIDESCENT;
    const float anisotropy = clamp(average(VALUE(anisotropy)), -1.f, 1.f);
    if (kBrushed && anisotropy != 0.f) {
        const float3 side = surface.tangent - dot(surface.tangent, surface.n) * surface.n;
        const float3 along = dot(side, side) > 1e-20f ? normalize(side) : basisAround(surface.n).x;
        const float2 brush = brushingDirection(VALUE(shadingTangent).xy);
        const float3 way = brush.x * along + brush.y * cross(surface.n, along);
        const float3 flat = way - dot(way, mirror) * mirror;
        if (dot(flat, flat) > 1e-12f) {
            lobe.tangent = normalize(flat);
            lobe.alphaV = anisotropy;
            lobe.flags |= LOBE_BRUSHED | LOBE_BECKMANN;
        }
    }
    float through = max(0.f, fabricThrough);
    const float3 variance = kSurfaceExtras && (material.flags & MATERIAL_DIRECTIONAL_NORMAL)
        ? slopeCovariance(frame, tiles, material, ctx, entering ? side : -side, surface.inputNormalDial) : float3(0.f);
    const bool filteredBase = any(variance != float3(0.f));
    const float metal = specular * metallic;
    if (metal > kLightEpsilon) {
        const float3 metalColor = saturate((grade ? colors.metal : VALUE(metallicColor)));
        const float3 dark = internal > 0.f && (!(flags & MATERIAL_BENDING_COAT) || thin)
            ? mix(float3(1.f), (1.f - internal) / (1.f - metalColor * internal), coat) : float3(1.f);
        const float3 r = min(metalColor * dark, .999f);
        const float3 edge = clamp((grade ? colors.edge : VALUE(metallicEdgeColor)) * dark, 0.f, .999f);
        const float3 root = sqrt(r);
        const float3 eta = edge * (1.f - r) / (1.f + r) + (1.f - edge) * (1.f + root) / (1.f - root);
        lobe.kind = LOBE_CONDUCTOR;
        lobe.color = eta;
        lobe.k = sqrt(max(float3(0.f), r * (eta + 1.f) * (eta + 1.f) - (eta - 1.f) * (eta - 1.f)) / (1.f - r));
        lobe.average = conductorAverage(r, edge);
        if (conductor) {
            lobe.film = conductor;
            lobe.filmBlend = conductorBlend;
            lobe.average = filmRow(conductor, kFilmTableSize - 3, conductorBlend);
        }
        addSpecular(surface, frame, lobe, roughness, metal * (1.f - second), minRoughness, variance, smooth);
        addSpecular(surface, frame, lobe, secondRoughness, metal * second, minRoughness, variance, smooth);
        lobe.film = nullptr;
        through = 1.f - metal;
        if (through < kLightEpsilon) through = 0.f;
    }

    if (through > 0.f) {
        float under = above;
        float3 filmUnder = 1.f;
        if (max(specular, transmission) > kLightEpsilon) {
            // From the inside both use the index of refraction, as light is lost otherwise
            const float reflecting = entering ? 1.f / indices.primary : thin ? 1.f / indices.glass : indices.glass;
            const float bending = outside ? 1.f / indices.glass : indices.glass;
            const bool ownRoughness = material.flags & MATERIAL_OWN_GLASS_ROUGHNESS;
            for (int i = 0; i < 2; ++i) {
                const float share = i ? second : 1.f - second;
                const float reflected = specular * share, transmitted = transmission * share;
                if (reflected + transmitted <= 0.f) continue;
                const float baseBlur = saturate(i ? secondRoughness : roughness);
                const float blur = max(baseBlur, minRoughness);
                const float transBlur = ownRoughness && (filteredBase || blur >= kLightEpsilon)
                    ? saturate(mix(AMOUNT(transmissionRoughness),
                                   sqrt(lostBumps + square(AMOUNT(transmissionRoughness))), material.normalFiltering))
                    : baseBlur;
                // BsdfBuilder_addMicrofacetAnisotropicBSDF uses the two widths for
                // reflection and their arithmetic mean for the transmission lobe.
                const bool brushed = kBrushed && (lobe.flags & LOBE_BRUSHED) && (filteredBase || blur >= kLightEpsilon);
                float glassBlur = brushed ? dot(anisoWidths(transBlur, anisotropy, minRoughness), float2(.5f))
                                                : max(transBlur, minRoughness);
                float reflectionBlur = brushed ? dot(anisoWidths(baseBlur, anisotropy, minRoughness), float2(.5f))
                                                     : blur;
                lobe.kind = LOBE_DIELECTRIC;
                lobe.film = material.filmTarget == 1 ? dielectricFilm : nullptr;
                lobe.filmBlend = dielectricBlend;
                lobe.color = 0.f;
                lobe.ratio = reflecting;
                lobe.average = dielectricAverage(1.f / bending);
                lobe.under = above;
                const uint flags = lobe.flags;
                if (transmitted > 0.f) lobe.flags |= LOBE_COUPLED;
                const float2 filtered = addSpecular(surface, frame, lobe, baseBlur, reflected * through,
                                                    minRoughness, variance, smooth);
                if (filteredBase) {
                    reflectionBlur = filtered.x;
                    glassBlur = sqrt(sqrt(min(1.f, square(square(glassBlur)) + filtered.y)));
                }
                lobe.flags = flags;
                if (transmitted > kLightEpsilon && surface.count < kMaxLobes) {
                    Lobe glass = lobe;
                    glass.normal = surface.n;
                    glass.color = saturate((grade ? colors.transmission : VALUE(transmissionColor)));
                    glass.weight = transmitted * through;
                    // Only the isotropic and smooth CPU builders flatten thin
                    // transmission. The rough anisotropic builder uses the
                    // outside ratio on both faces, even for a thin sheet.
                    glass.ratio = thin && !brushed ? 1.f : bending;
                    glass.kind = (!filteredBase && blur < kLightEpsilon) || glass.ratio == 1.f ? LOBE_CLEAR : LOBE_GLASS;
                    glass.roughness = glass.kind == LOBE_CLEAR ? 0.f : glassBlur;
                    glass.alpha = max(.001f, glassBlur * glassBlur);
                    glass.reflected = reflected;
                    glass.reflectedRatio = reflecting;
                    glass.spread = ownRoughness && reflected > 0.f
                        ? saturate(1.f - pow(1.f - square(reflectionBlur), 3.f)) : 0.f;
                    surface.lobes[surface.count++] = glass;
                }
                if (reflected > kLightEpsilon && transmitted < 1.f) {
                    const bool directional = eon && transmitted == 0.f && !(lobe.flags & LOBE_BECKMANN) &&
                                             indices.primary == indices.glass;
                    if (kSurfaceExtras && lobe.film) {
                        const float spread = saturate(1.f - pow(1.f - glassBlur * glassBlur, 3.f));
                        filmUnder *= filmTransmission(lobe, bent, reflected, spread);
                        filmWalkUnder *= filmTransmission(lobe, cn, reflected, spread);
                    } else {
                        under *= underDielectric(c, bent, reflecting, directional ? reflectionBlur : glassBlur, reflected, directional);
                        walkUnder *= underDielectric(c, cn, reflecting, directional ? reflectionBlur : glassBlur, reflected, directional);
                    }
                }
            }
            through *= 1.f - transmission;
            if (through < kLightEpsilon) through = 0.f;
        }

        const float3 translucent = grade ? colors.diffuseTransmission :
            kTranslucent ? saturate(VALUE(translucencyColor)) * AMOUNT(translucency) : float3(0.f);
        const float3 stays = 1.f - (material.flags & MATERIAL_COLOR_TRANSLUCENT ? translucent : float3(maxOf(translucent)));
        float3 albedo = saturate((grade ? colors.albedo : VALUE(albedo)));
        if (internal > 0.f) albedo *= mix(float3(1.f), (1.f - internal) / (1.f - albedo * internal), coat);
        const bool legacy = kLegacyWalk && (material.flags & MATERIAL_LEGACY_WALK);
        float3 distance = kWalk && walks && (material.flags & MATERIAL_WALK) ? VALUE(scatterDistance) : float3(0.f);
        if (legacy) distance = saturate(distance) * max(0.f, average(VALUE(walkDensity)));
        lobe = {};
        lobe.normal = surface.n;
        lobe.weight = through;
        lobe.under = under;
        lobe.flags = coated;
        if (kSurfaceExtras && dielectricFilm) lobe.weight *= filmUnder;
        if (kWalk && through > 0.f && any(distance != 0.f)) {
            thread Scatter& scatter = surface.scatter;
            scatter.weight = through * walkUnder * (legacy ? float3(1.f) : stays);
            if (kSurfaceExtras && dielectricFilm) scatter.weight *= filmWalkUnder;
            scatter.color = legacy ? albedo * stays : albedo;
            scatter.distance = distance;
        } else if (through > 0.f && maxOf(albedo * stays) > 0.f && surface.count < kMaxLobes) {
            const float diffuseWidth = AMOUNT(diffuseRoughness);
            lobe.kind = eon ? LOBE_EON : diffuseWidth > 0.f ? LOBE_OREN : LOBE_LAMBERT;
            lobe.color = albedo * stays;
            lobe.roughness = lobe.kind == LOBE_LAMBERT ? 1.f : diffuseWidth;
            if (kToon && material.toonIndex) {
                setupToonDiffuse(frame, tiles, ctx, material, smooth, lobe);
            } else if (polished) {
                lobe.kind = LOBE_PIGMENT;
                lobe.ratio = indices.coat;
                lobe.reflected = coat;
                const float thickness = max(0.f, average(VALUE(coatThickness)));
                const float3 tint = saturate(VALUE(coatColor));
                for (int c = 0; c < 3; ++c) {
                    const auto band = shading::pigmentBand(lobe.ratio, albedo[c], tint[c], thickness);
                    lobe.tangent[c] = band.depth;
                    lobe.k[c] = band.gain;
                    lobe.average[c] = band.escape;
                }
            } else if (kSurfaceExtras && (material.flags & MATERIAL_POROUS)) {
                lobe.kind = LOBE_POROUS;
                shading::VmfDiffuse porous;
                shading::vmfInit(porous, lobe.roughness);
                for (int i = 0; i < 3; ++i) lobe.k[i] = shading::vmfColor(porous, lobe.color[i]).c1;
            }
            surface.lobes[surface.count++] = lobe;
        }
        if (kTranslucent && through > 0.f && maxOf(translucent) > 0.f && surface.count < kMaxLobes) {
            lobe.kind = LOBE_TRANSLUCENT;
            lobe.color = translucent;
            lobe.roughness = 1.f;
            surface.lobes[surface.count++] = lobe;
        }
    }
#undef AMOUNT
#undef VALUE

    if (kFlakes && belowFuzz > firstBase) {
        for (uint i = belowFuzz; i < surface.count; ++i) surface.lobes[i].under *= fuzzTransmission;
        surface.scatter.weight *= fuzzTransmission;
    }
    if (kLayered && material.layers >= 0 && all(layerTransmission == 0.f)) surface.count = firstBase;
    if (kFacets && (material.flags & MATERIAL_FACETS))
        prepareFacets(frame, surface, smooth, firstBase, coatLobe);
    if (kLayered && material.layers >= 0) {
        for (uint i = firstBase; i < surface.count; ++i) {
            thread Lobe& base = surface.lobes[i];
            // The facet wrapper scales all of its paths, including their
            // compensation. Bare Cook-Torrance adds compensation separately.
            const bool faceted = kFacets && (base.flags >> kFacetShift);
            if (!faceted && (base.kind == LOBE_CONDUCTOR || base.kind == LOBE_DIELECTRIC || base.kind == LOBE_GLASS))
                base.weight *= layerTransmission;
            else
                base.under *= layerTransmission;
        }
        surface.scatter.weight *= layerTransmission;
    }
    surface.scatter.pick = maxOf(surface.scatter.weight) > 0.f
        ? max(luma(surface.scatter.weight * max(surface.scatter.color, .05f)), 1e-4f) : 0.f;
    float total = surface.scatter.pick;
    for (uint i = 0; i < surface.count; ++i) {
        thread Lobe& l = surface.lobes[i];
        if (kLobeLightSets) {
            // Fuzz uses the diffuse set in DwaBase. A physical metal base
            // retains its specular set even when it exits broadly.
            const bool diffuse = l.kind == LOBE_LAYERS
                ? surface.layers[LT_METAL] == 0.f
                : l.diffuse() || structured(l) || l.kind == LOBE_VELVET || l.kind == LOBE_SHEEN;
            l.lightSet = diffuse ? material.diffuseLightSet : material.specularLightSet;
        }
        l.pick = 0.f;
        if (maxOf(l.under) <= 0.f) continue;
        if (l.kind != LOBE_LAMBERT && l.kind != LOBE_TOON_DIFFUSE && l.kind != LOBE_TRANSLUCENT &&
            dot(l.normal, surface.wo) <= 0.f) continue;
        float3 strength;
        if (coatedGlass(l)) {
            strength = coatedGlassAlbedo(surface, l);
        } else if (kCoat && (l.flags & LOBE_COATED)) {
            strength = lobeAlbedo(l, surface.coat.ratio == 1.f ? surface.wo : surface.coat.wo) * surface.coat.through;
        } else {
            strength = lobeAlbedo(l, surface.wo);
        }
        l.pick = max(luma(strength), 1e-4f);
        if (kGlass && l.kind == LOBE_GLASS && l.ratio > 1.f) {
            // At total internal reflection the smooth Fresnel estimate vanishes.
            // Facets tilted toward the eye can still transmit. Estimate their
            // contribution at one RMS slope, only for proposal selection.
            const float c = saturate(dot(l.normal, surface.wo));
            const float tilted = min(1.f, (c + l.alpha * sqrt(1.f - c * c)) * rsqrt(1.f + square(l.alpha)));
            const float3 tint = l.color * l.weight * l.under;
            const float3 rough = max(glassFresnelTransmission(l, tilted) * .5f, float3(.25f * l.alpha));
            l.pick = max(l.pick, luma(tint * rough));
        }
        total += l.pick;
    }
    total = max(total, 1e-20f);
    for (uint i = 0; i < surface.count; ++i) surface.lobes[i].pick /= total;
    surface.scatter.pick /= total;
}

// Sum of all lobes. diffuseScale and specularScale belong to the light. The
// density is that of picking a lobe and then this direction.
// The same by light path event. True if there is more than one.
inline bool splitSurface(const device Frame& frame, thread const Surface& surface, float3 wi, float diffuseScale,
                         float specularScale, uint visibility, thread float3* parts)
{
    for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) parts[i] = 0.f;
    const bool below = dot(wi, surface.ng) <= 0.f;
    uint seen = 0;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        if (lobe.pick <= 0.f || !lobe.matchesSide(below) || !(visibility & lobe.mask())) continue;
        float p;
        const uint event = lobe.event();
        seen |= 1u << event;
        parts[event] += evalLobe(frame, surface, lobe, wi, p) * (lobe.diffuse() ? diffuseScale : specularScale);
    }
    return popcount(seen) > 1;
}

inline float3 evalSurface(const device Frame& frame, thread const Surface& surface, float3 wi,
                          float diffuseScale, float specularScale, uint visibility, thread float& pdf)
{
    pdf = 0.f;
    float3 f = 0.f;
    const bool below = dot(wi, surface.ng) <= 0.f;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        if (lobe.pick <= 0.f || !lobe.matchesSide(below)) continue;
        float p;
        const float3 value = evalLobe(frame, surface, lobe, wi, p);
        pdf += lobe.pick * p;
        if (!(visibility & lobe.mask())) continue;
        f += value * (lobe.diffuse() ? diffuseScale : specularScale);
    }
    return f;
}

} // namespace native
} // namespace moonray
