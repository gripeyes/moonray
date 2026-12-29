// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Sampling and small helpers of the native Metal renderer.

#pragma once

namespace moonray {
namespace native {

inline float3 shutterRotate(float3 v, float3 rotation, float cosine, float t)
{
    const float angle = acos(clamp(cosine, 0.f, 1.f));
    const float sine = sin(angle);
    const float3 q = rotation * (sine < 1e-5f ? t : sin(t * angle) / sine);
    return v + 2.f * cross(q, cross(q, v) + cos(t * angle) * v);
}

constant float kPi = 3.14159265358979f;
constant float kInvPi = 0.318309886183791f;
constant float kInfinity = 1e30f;
constant float kLightEpsilon = 1e-6f;       // sEpsilon in MoonRay
constant float kShadowEnd = 1.f - 1e-3f;    // sHitEpsilonEnd

inline float square(float x) { return x * x; }
inline float maxOf(float3 c) { return max(c.x, max(c.y, c.z)); }
inline float average(float3 c) { return (c.x + c.y + c.z) * (1.f / 3.f); }
inline float luma(float3 c) { return dot(c, float3(.2126f, .7152f, .0722f)); }

// Owen scrambled Sobol pairs. Every use has its own dimension, and each is
// stratified over the samples of the pixel.
inline uint mixBits(uint x)
{
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

inline uint owen(uint x, uint seed)
{
    x = reverse_bits(x);
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return reverse_bits(x);
}

inline uint sobolSecond(uint i)
{
    // Pascal's triangle modulo two. Direction j contains precisely the
    // submasks of j. Accumulate all 32 columns in five fixed XOR stages
    // instead of iterating over the high bits of each scrambled index.
    i ^= (i >> 1) & 0x55555555u;
    i ^= (i >> 2) & 0x33333333u;
    i ^= (i >> 4) & 0x0f0f0f0fu;
    i ^= (i >> 8) & 0x00ff00ffu;
    i ^= i >> 16;
    return reverse_bits(i);
}

struct Random
{
    uint index;
    uint key;
    uint dimension;

    float2 pair()
    {
        const uint seed = mixBits(key ^ (0x9e3779b9u * ++dimension));
        const uint i = owen(index, seed);
        const uint2 bits(owen(reverse_bits(i), mixBits(seed + 1u)),
                         owen(sobolSecond(i), mixBits(seed + 2u)));
        return min(float2(bits) * 0x1p-32f, 0x1.fffffep-1f);
    }
};

inline float2 toDisk(float2 u)
{
    const float2 p = 2.f * u - 1.f;
    if (p.x == 0.f && p.y == 0.f) return float2(0.f);
    float r, phi;
    if (abs(p.x) > abs(p.y)) {
        r = p.x;
        phi = .25f * kPi * (p.y / p.x);
    } else {
        r = p.y;
        phi = .5f * kPi - .25f * kPi * (p.x / p.y);
    }
    return r * float2(cos(phi), sin(phi));
}

struct Basis
{
    float3 x, y, z;

    float3 toGlobal(float3 v) const { return v.x * x + v.y * y + v.z * z; }
    float3 toLocal(float3 v) const { return float3(dot(v, x), dot(v, y), dot(v, z)); }
};

inline Basis basisAround(float3 n)
{
    const float s = n.z >= 0.f ? 1.f : -1.f;
    const float a = -1.f / (s + n.z);
    const float b = n.x * n.y * a;
    return {float3(1.f + s * n.x * n.x * a, s * b, -s * n.x),
            float3(b, s + n.y * n.y * a, -n.y), n};
}

// Octahedral unit vector in 2 x 16 bits
inline float3 unpackNormal(uint packed)
{
    const float2 p = unpack_snorm2x16_to_float(packed);
    float3 n(p, 1.f - abs(p.x) - abs(p.y));
    const float t = saturate(-n.z);
    n.xy += select(float2(t), float2(-t), n.xy >= 0.f);
    return normalize(n);
}

inline float3 transformPoint(thread const InstanceTransform& m, float3 p)
{
    thread const float* r = m.rows;
    return float3(r[0]*p.x + r[1]*p.y + r[2]*p.z + r[3],
                  r[4]*p.x + r[5]*p.y + r[6]*p.z + r[7],
                  r[8]*p.x + r[9]*p.y + r[10]*p.z + r[11]);
}

inline float3 transformVector(thread const InstanceTransform& m, float3 v)
{
    thread const float* r = m.rows;
    return float3(r[0]*v.x + r[1]*v.y + r[2]*v.z,
                  r[4]*v.x + r[5]*v.y + r[6]*v.z,
                  r[8]*v.x + r[9]*v.y + r[10]*v.z);
}

// By the cofactors, which is the inverse transpose without its scale
inline float3 transformNormal(thread const InstanceTransform& m, float3 n)
{
    thread const float* r = m.rows;
    const float3 a(r[0], r[1], r[2]), b(r[4], r[5], r[6]), c(r[8], r[9], r[10]);
    const float3 result(dot(cross(b, c), n), dot(cross(c, a), n), dot(cross(a, b), n));
    return dot(a, cross(b, c)) < 0.f ? -result : result;
}

// Offsets of the pixel filters in pixels, around 0
inline float quadraticSpline(float r)
{
    if (r < 1.f / 6.f) return pow(6.f * r, 1.f / 3.f) - 1.5f;
    if (r > 5.f / 6.f) return 1.5f - pow(6.f * (1.f - r), 1.f / 3.f);
    float u = (6.f * r - 3.f) * .25f;
    for (int i = 0; i < 4; ++i) {
        u = (8.f * u * u * u - 12.f * r + 6.f) / (12.f * u * u - 9.f);
    }
    return u;
}

inline float cubicSpline(float r)
{
    const float tail = min(r, 1.f - r);
    float x;
    if (tail < 1.f / 24.f) {
        x = pow(24.f * tail, .25f) - 2.f;
    } else {
        x = (tail - .5f) * 1.5f;
        for (int i = 0; i < 4; ++i) {
            const float f = .5f + x * (2.f / 3.f - x * x * (1.f / 3.f + x * .125f)) - tail;
            x -= f / (2.f / 3.f - x * x * (1.f + .5f * x));
        }
    }
    return r < .5f ? x : -x;
}

inline float filterQuantile(const device Frame& frame, float u)
{
    const device float* cdf = frame.curves + frame.filterCdf;
    uint lo = 0, hi = frame.filterBins;
    while (hi > lo + 1) {
        const uint mid = (lo + hi) / 2;
        if (cdf[mid] <= u) lo = mid; else hi = mid;
    }
    const float bin = float(lo) + (u - cdf[lo]) / max(cdf[hi] - cdf[lo], 1e-20f);
    return .5f + frame.filterWidth * (bin / float(frame.filterBins) - .5f);
}

inline float2 filterOffset(const device Frame& frame, float2 u)
{
    switch (frame.filterType) {
    case 3: return float2(filterQuantile(frame, u.x), filterQuantile(frame, u.y));
    case 1: return float2(cubicSpline(u.x), cubicSpline(u.y)) * frame.filterWidth * .25f + .5f;
    case 2: return float2(quadraticSpline(u.x), quadraticSpline(u.y)) * frame.filterWidth / 3.f + .5f;
    default: return (u - .5f) * frame.filterWidth + .5f;
    }
}

} // namespace native
} // namespace moonray
