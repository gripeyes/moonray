// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3 sampleGlitterGGX(float3 n, float3 wo, float alpha, float2 u)
{
    const float co = dot(n, wo);
    if (co <= 0.f) return 0.f;
    const float c = rsqrt(1.f + square(widened(alpha, co)) * u.x / max(1.f - u.x, 1.e-7f));
    const float s = sqrt(max(1.f - c * c, 0.f));
    const float phi = 2.f * kPi * u.y;
    return reflect(-wo, basisAround(n).toGlobal(float3(s * cos(phi), s * sin(phi), c)));
}

inline float3 sampleGlitterMacro(thread const Lobe& lobe, float3 wo, float2 u)
{
    if (dot(lobe.tangent, wo) > 0.f) {
        const float3 wi = sampleGlitterGGX(lobe.tangent, wo, lobe.alpha, u);
        if (dot(lobe.normal, wi) > 0.f) return wi;
    }
    return sampleGlitterGGX(lobe.normal, wo, lobe.alpha, u);
}
