// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float invertApertureCdf(const device float* cdf, uint count, float u, thread uint& index)
{
    const float target = u * cdf[count - 1];
    uint first = 0, last = count - 1;
    while (first < last) {
        const uint middle = first + (last - first) / 2;
        if (cdf[middle] < target || cdf[middle] == 0.f) first = middle + 1;
        else last = middle;
    }
    index = first;
    const float previous = first == 0 ? 0.f : cdf[first - 1];
    const float mass = cdf[first] - previous;
    const float texel = float(first) + (mass > 0.f ? (target - previous) / mass : 0.f);
    return min(texel * (1.f / count), 0x1.fffffep-1f);
}

inline float2 sampleLargeAperture(const device Frame& frame, float2 u)
{
    const device float* table = frame.curves + frame.apertureOffset;
    uint row, column;
    const float y = invertApertureCdf(table, frame.apertureHeight, u.y, row);
    const device float* line = table + frame.apertureHeight + row * frame.apertureWidth;
    const float x = invertApertureCdf(line, frame.apertureWidth, u.x, column);
    return 2.f * float2(x, y) - 1.f;
}
