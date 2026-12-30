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
