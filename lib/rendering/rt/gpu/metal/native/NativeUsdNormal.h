// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kUsdConstantNormal = (kExtraFeatures & EXTRA_USD_CONSTANT_NORMAL) != 0;

// UsdPreviewSurface supplies the tangent-space vector directly, including
// the handedness of the original face when shading from its back.
inline float3 usdConstantNormal(thread const Hit& hit, float3 direction)
{
    if (length_squared(hit.dpds) < kLightEpsilon * kLightEpsilon) return hit.n;
    const float3 bitangent = cross(hit.n, hit.dpds);
    if (length_squared(bitangent) == 0.f || length_squared(direction) == 0.f) return hit.n;
    const float3 y = normalize(bitangent);
    const float3 x = cross(y, hit.n);
    const float side = hit.entering ? hit.side : -hit.side;
    return normalize(x * direction.x + y * (direction.y * side) + hit.n * direction.z);
}
