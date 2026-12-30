// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ColorRampControl evaluates the entire ramp in its interpolation space,
// including both factors of the UxV ramp, before converting the result.
inline float3 decodeRampColor(float3 color, int space)
{
    const float s = color.y, level = color.z;
    if (abs(s) <= kMapEpsilon) return float3(level);

    float hue = fmod(color.x, 1.f);
    if (hue < 0.f) hue += 1.f;
    hue *= 360.f;
    if (abs(hue - 360.f) <= kMapEpsilon) hue = 0.f;
    hue = precise::divide(hue, 60.f);
    const int sector = int(hue);
    const float fraction = hue - float(sector);

    float low, high, falling, rising;
    if (space == 1) { // ColorRampControlSpace HSV
        low = level * (1.f - s);
        high = level;
        falling = level * (1.f - s * fraction);
        rising = level * (1.f - s * (1.f - fraction));
    } else { // ColorRampControlSpace HSL
        const float blend = s * (1.f - 2.f * fraction);
        if (level < .5f) {
            low = level * (1.f - s);
            high = level * (1.f + s);
            falling = level * (1.f + blend);
            rising = level * (1.f - blend);
        } else {
            low = level * (1.f + s) - s;
            high = level * (1.f - s) + s;
            falling = level * (1.f - blend) + blend;
            rising = level * (1.f + blend) - blend;
        }
    }

    switch (sector) {
    case 0: return float3(high, rising, low);
    case 1: return float3(falling, high, low);
    case 2: return float3(low, high, rising);
    case 3: return float3(low, falling, high);
    case 4: return float3(rising, low, high);
    case 5: return float3(high, low, falling);
    default: return float3(low);
    }
}
