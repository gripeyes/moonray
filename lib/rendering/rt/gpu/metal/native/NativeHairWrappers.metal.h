// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3 evaluateHairCorrection(const device MapInstruction& op, thread const float3* values)
{
    const float3 original = values[op.colorA];
    const float amount = saturate(average(values[op.amountInput]));
    if (amount <= kMapEpsilon) return original;
    const float hue = average(values[op.colorB]);
    const float3 shifted = mapHueShift(original, hue);
    const float luminance = dot(shifted, float3(.212671f, .715160f, .072169f));
    const float saturation = max(0.f, average(values[op.lowerInput]));
    const float3 gain = average(values[op.gammaInput]) * mapTmiScale(values[op.upperInput]);
    const float3 corrected = (luminance + (shifted - luminance) * saturation) * gain;
    return max(0.f, mix(original, corrected, amount));
}

inline float3 evaluateHairLayerProfile(const device MapInstruction& op, thread const float3* input)
{
    const float3 radiusA = input[op.colorA], radiusB = input[op.colorB];
    const float a = average(input[op.lowerInput]), b = average(input[op.upperInput]);
    const float t = saturate(average(input[op.amountInput]));
    if (t <= kMapEpsilon) return op.operation == MAP_HAIR_LAYER_RADIUS ? radiusA : float3(a);
    if (t >= 1.f - kMapEpsilon) return op.operation == MAP_HAIR_LAYER_RADIUS ? radiusB : float3(b);
    const bool hasA = maxOf(abs(radiusA)) > kMapEpsilon && a > kMapEpsilon;
    const bool hasB = maxOf(abs(radiusB)) > kMapEpsilon && b > kMapEpsilon;
    if (op.operation == MAP_HAIR_LAYER_WEIGHT) return mix(hasB && !hasA ? 0.f : a, hasA && !hasB ? 0.f : b, t);
    if (hasA != hasB) return hasA ? radiusA : radiusB;
    if (!(op.flags & (MAP_DWA_HSV | MAP_DWA_HSL))) return mix(radiusA, radiusB, t);
    const bool hsl = op.flags & MAP_DWA_HSL;
    const float3 v = mix(blendComponents(radiusA, hsl), blendComponents(radiusB, hsl), t);
    const float chroma = v.y * (hsl ? 1.f - abs(2.f * v.z - 1.f) : v.z);
    return (v.z - (hsl ? .5f : 1.f) * chroma) + chroma * hueSpectrum(v.x);
}
