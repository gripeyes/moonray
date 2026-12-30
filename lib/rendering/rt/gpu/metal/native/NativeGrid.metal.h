// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Sparse Tree4 records from NativeSparseGrid.h. Probe the finest block
// first. Empty slots terminate each chain, even for an all-background grid.
inline float sparseVoxel(const device float* grid, int3 p, uint header = 20u)
{
    const uint mask = as_type<uint>(grid[19]);
    for (uint level = 1; level <= 3; ++level) {
        const int low = level == 1 ? 7 : level == 2 ? 127 : 4095;
        const int3 key = p & ~low;
        const uint3 q = as_type<uint3>(key) >> 3;
        uint h = q.x * 73856093u ^ q.y * 19349663u ^ q.z * 83492791u;
        for (;;) {
            const device float* entry = grid + header + 5 * (h++ & mask);
            const uint kind = uint(entry[3]);
            if (kind == 0) break;
            if ((kind == level || (kind == 4 && level == 1)) &&
                all(int3(as_type<int>(entry[0]), as_type<int>(entry[1]), as_type<int>(entry[2])) == key)) {
                if (kind != 4) return entry[4];
                const int3 local = p & 7;
                return grid[as_type<uint>(entry[4]) + local.x * 64 + local.y * 8 + local.z];
            }
        }
    }
    return grid[18];
}

inline float sparseInterpolate(float3 v, float t, bool quadratic)
{
    if (!quadratic) return mix(v.x, v.y, t);
    return t * (t * (.5f * (v.x + v.z) - v.y) + .5f * (v.z - v.x)) + v.y;
}

inline float sparseFilteredSample(const device float* grid, int3 base, float3 t, uint mode, uint header)
{
    const bool quadratic = mode == 2;
    const int count = quadratic ? 3 : 2;
    const int3 start = base - int(quadratic);
    float3 x = 0.f;
    for (int i = 0; i < count; ++i) {
        float3 y = 0.f;
        for (int j = 0; j < count; ++j) {
            float3 z = 0.f;
            for (int k = 0; k < count; ++k)
                z[k] = sparseVoxel(grid, start + int3(i, j, k), header);
            y[j] = sparseInterpolate(z, t.z, quadratic);
        }
        x[i] = sparseInterpolate(y, t.y, quadratic);
    }
    return sparseInterpolate(x, t.x, quadratic);
}


inline float sparseIndexSample(const device float* grid, float3 index, uint mode, uint header)
{
    if (!all(isfinite(index)) || any(abs(index) >= 2147483648.f)) return grid[18];
    if (mode == 0) return sparseVoxel(grid, int3(round(index)), header);
    const float3 base = floor(index);
    return sparseFilteredSample(grid, int3(base), index - base, mode, header);
}

inline float sparseIndexSample(const device float* grid, float3 index, uint mode)
{
    return sparseIndexSample(grid, index, mode, 20u);
}

inline float sparseSample(const device float* grid, float3 p, uint mode)
{
    float3 index = rowsTimes(grid, p, 1.f);
    if (grid[12] != 0.f) {
        index.xy *= grid[12] / (grid[13] * index.z + 1.f);
        index.z *= grid[14];
        index += float3(grid[15], grid[16], grid[17]);
    }
    return sparseIndexSample(grid, index, mode);
}

#include "NativeFrustumGrid.h"

// FloatRampControl uses the left knot's interpolation mode. Its final
// endpoint belongs to the last span, including constant spans.
inline float densityRamp(const device float* knots, float x)
{
    const int n = int(knots[0]);
    if (n == 0) return 0.f;
    knots++;
    if (x < knots[0] || n == 1) return knots[1];
    if (x > knots[4 * (n - 1)]) return knots[4 * (n - 1) + 1];
    int lo = 0, hi = n - 1;
    while (hi > lo + 1) {
        const int mid = (lo + hi) / 2;
        if (knots[4 * mid] > x) hi = mid;
        else lo = mid;
    }
    const device float* a = knots + 4 * lo;
    const float h = a[4] - a[0], b = a[1], c = a[5];
    if (abs(h) <= 0x1p-23f) return b;
    const float t = (x - a[0]) / h, tt = t*t;
    switch (int(a[2])) {
    case 0: return b;
    case 1: return mix(b, c, t);
    case 2: return mix(b, c, tt);
    case 3: return mix(b, c, t * (2.f - t));
    case 4: return mix(b, c, sin(t * 1.57079632679f));
    case 5: {
        const float u = lo == 0 ? b : a[-3], v = hi + 1 == n ? c : a[9];
        return b + .5f*t*((c-u) + t*((2.f*u-5.f*b+4.f*c-v) + t*(3.f*(b-c)+v-u)));
    }
    default:
        return mix(b, c, tt*(3.f-2.f*t)) + h*t*(1.f-t)*((1.f-t)*a[3] - t*a[7]);
    }
}

inline float3 vdbFilter(const device Frame& frame, const device LightFilter& f,
                        float3 p, float t, Random rng)
{
    float3 v = mix(rowsTimes(f.toFilter, p, 1.f), rowsTimes(f.toScreen, p, 1.f), t);
    if (f.radius > 0.f) {
        const float2 u = rng.pair();
        const float w = rng.pair().x;
        if (f.edge == 0.f) v += f.radius * float3(cookieWarp(u.x), cookieWarp(u.y), cookieWarp(w));
        else {
            const float z = 2.f*u.x - 1.f, r = sqrt(max(0.f, 1.f-z*z)), phi = 6.28318530718f*u.y;
            v += f.radius * pow(w, 1.f/3.f) * float3(r*cos(phi), r*sin(phi), z);
        }
    }
    float d = 1.f;
    if (f.cookieTexture >= 0) {
        const device float* grid = frame.curves + f.cookieTexture;
        d = grid[12] < 0.f ? sparseFrustumSample(grid, v, f.mode) : sparseSample(grid, v, f.mode);
    }
    if (f.flags & LIGHTFILTER_INVERT) d = 1.f - d;
    return mix(float3(f.color), float3(1.f), max(0.f, densityRamp(frame.curves + f.curve, d)));
}
