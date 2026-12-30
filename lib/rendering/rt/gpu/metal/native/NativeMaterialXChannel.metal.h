// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3 materialXRgbToHsv(float3 rgb)
{
    const float top = max(rgb.x, max(rgb.y, rgb.z));
    const float bottom = min(rgb.x, min(rgb.y, rgb.z));
    const float diff = top - bottom;
    float hue = 0.f;
    if (diff != 0.f) {
        if (top == rgb.x) hue = fmod((rgb.y - rgb.z) / diff + 6.f, 6.f);
        else if (top == rgb.y) hue = (rgb.z - rgb.x) / diff + 2.f;
        else hue = (rgb.x - rgb.y) / diff + 4.f;
    }
    return float3(hue / 6.f, top == 0.f ? 0.f : diff / top, top);
}

inline float3 evaluateMaterialXChannel(const device MapInstruction& op, thread const float3* results)
{
    const float3 color = results[op.colorA];
    if (op.operation == MAP_MX_COMBINE3)
        return float3(color.x, results[op.colorB].x, results[op.amountInput].x);
    if (op.operation == MAP_MX_EXTRACT) return float3(color[op.lowerInput]);
    return materialXRgbToHsv(color);
}
