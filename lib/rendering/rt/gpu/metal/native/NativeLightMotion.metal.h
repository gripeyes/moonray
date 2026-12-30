// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float lightMotionScale(const device Light& light, float t)
{
    return kLightExtras && (light.flags & LIGHT_SCALE_MOTION) ? mix(1.f, light.motionEndScale, t) : 1.f;
}

inline float3 scaledLightOpenPoint(const device Light& light, float3 p, float t, float scale)
{
    const float3 open = lightOpenPoint(light, p, t);
    const float3 center(light.position);
    return scale == 1.f ? open : center + (open - center) / scale;
}
