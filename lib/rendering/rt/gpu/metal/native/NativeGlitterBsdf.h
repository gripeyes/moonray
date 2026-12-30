// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included inside moonray::native after conductorFresnel. DWA's
// StochasticFlakesBsdf evaluates both the incident and outgoing reflection
// caches. The PDF uses only the cache from the outgoing direction.
struct GlitterReflectionWeights
{
    float total;
    float intersect;
    float3 color;
};

struct GlitterMicroflake
{
    float3 normal;
    Basis axes;
    float3 macroColors[4];
    const device packed_float3* normals;
    const device float* randoms;
    float3 variation;
    thread const GlitterFlake* flakes;
    uint count;
    uint macroCount;
    float cosGamma;
    float width;
};

inline float3 glitterMicroNormal(thread const GlitterMicroflake& micro, uint i)
{
    return micro.axes.toGlobal(float3(micro.normals[micro.flakes[i].id]));
}

inline GlitterReflectionWeights glitterReflectionWeights(thread const GlitterMicroflake& micro,
                                                            float3 from, float3 toward)
{
    GlitterReflectionWeights weights{};
    for (uint i = 0; i < micro.count; ++i) {
        const float3 n = glitterMicroNormal(micro, i);
        const float w = max(0.f, dot(n, from));
        weights.total += w;
        if (dot(toward, reflect(-from, n)) >= micro.cosGamma) {
            weights.intersect += w;
            const float3 base = micro.macroColors[i % micro.macroCount];
            weights.color += w * glitterVaryColor(base, micro.variation, micro.flakes[i].id, micro.randoms);
        }
    }
    if (weights.intersect > kLightEpsilon) weights.color /= weights.intersect;
    return weights;
}

inline float glitterMicroSmith(float c, float width)
{
    const float a = c / (width * sqrt(max(1.f - c * c, 0.f)));
    if (a >= 1.6f) return 1.f;
    return (3.535f * a + 2.181f * a * a) / (1.f + 2.276f * a + 2.577f * a * a);
}

inline float3 glitterConductor(float rAngle, float3 r)
{
    r = min(r, .999f);
    const float3 root = sqrt(r);
    const float3 eta = r * (1.f - r) / (1.f + r) + (1.f - r) * (1.f + root) / (1.f - root);
    const float3 high = eta + 1.f, low = eta - 1.f;
    const float3 k = sqrt(max(float3(0.f), r * high * high - low * low) / (1.f - r));
    return conductorFresnel(rAngle, eta, k);
}

inline float3 evalGlitterMicro(thread const GlitterMicroflake& micro, float3 wo,
                               float3 wi, thread float& pdf)
{
    pdf = 0.f;
    const float co = min(dot(micro.normal, wo), 1.f - kLightEpsilon);
    const float ci = min(dot(micro.normal, wi), 1.f - kLightEpsilon);
    const float3 sum = wo + wi;
    if (min(co, ci) <= kLightEpsilon || dot(sum, sum) <= kLightEpsilon * kLightEpsilon) return 0.f;
    const float angle = dot(normalize(sum), wi);
    if (angle <= kLightEpsilon) return 0.f;

    const GlitterReflectionWeights outgoing = glitterReflectionWeights(micro, wo, wi);
    const GlitterReflectionWeights incoming = glitterReflectionWeights(micro, wi, wo);
    if (min(outgoing.total, incoming.total) <= 0.f) return 0.f;
    const float cone = 2.f * kPi * (1.f - micro.cosGamma);
    const float weight = 0.5f * (outgoing.intersect + incoming.intersect);
    const float d = weight / (float(micro.count) * cone);
    const float g = glitterMicroSmith(co, micro.width) * glitterMicroSmith(ci, micro.width);
    pdf = outgoing.intersect / (cone * outgoing.total);
    return glitterConductor(angle, 0.5f * (outgoing.color + incoming.color)) * (d * g / co);
}

inline float3 sampleGlitterMicro(thread const GlitterMicroflake& micro, float3 wo, float2 u)
{
    float total = 0.f;
    for (uint i = 0; i < micro.count; ++i) {
        total += max(0.f, dot(glitterMicroNormal(micro, i), wo));
    }
    if (total <= 0.f) return 0.f;

    // Invert the reflection-cache CDF without storing it per ray.
    float remain = u.x * total;
    for (uint i = 0; i < micro.count; ++i) {
        const float3 n = glitterMicroNormal(micro, i);
        const float w = max(0.f, dot(n, wo));
        if (remain < w && w > 0.f) {
            const float z = mix(1.f, micro.cosGamma, remain / w);
            const float r = sqrt(max(0.f, 1.f - z * z));
            const float phi = 2.f * kPi * u.y;
            const Basis cone = basisAround(reflect(-wo, n));
            return cone.toGlobal(float3(r * cos(phi), r * sin(phi), z));
        }
        remain -= w;
    }
    return 0.f;
}
