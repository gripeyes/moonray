// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(__METAL_VERSION__)
#define IES_TABLE const device float *
#define IES_INDEX int
#elif defined(ISPC)
#define IES_TABLE const uniform float * uniform
#define IES_INDEX uniform int
#else
#define IES_TABLE const float *
#define IES_INDEX int
#include <cmath>
namespace moonray { namespace pbr {
using std::acos;
using std::asin;
using std::atan2;
using std::cos;
using std::sin;
#endif

// First enclosing interval. Axially symmetric tables have one horizontal row.
static inline int
iesInterval(IES_TABLE a, IES_INDEX n, float angle)
{
    int lo = 0, hi = n - 1;
    while (hi > lo + 1) {
        int mid = (lo + hi) / 2;
        if (angle < a[mid]) hi = mid;
        else lo = mid;
    }
    return lo;
}

// LM-63 vertical samples vary fastest. Input is a unit vector in photometric
// coordinates (+Z forward). Apply UsdLux polar scaling before changing axes.
static inline float
iesLookup(IES_TABLE data, float x, float y, float z)
{
    IES_INDEX nv = (IES_INDEX)data[0], nh = (IES_INDEX)data[1];
    IES_TABLE va = data + 5;
    IES_TABLE ha = va + nv;
    IES_TABLE cd = ha + nh;
    const float pi = 3.14159265359f;
    const float deg = 180.f / pi;
    float theta = atan2(sqrt(x*x+y*y), z);
    if (data[3] != 0.f && data[3] != 1.f) {
        float t = data[3] > 0.f ? theta / data[3] : pi + (theta - pi) / (-data[3]);
        if (t < 0.f || t > pi) return 0.f;
        float s = theta > 0.f && theta < pi ? sin(t) / sin(theta) : 0.f;
        x *= s;
        y *= s;
        z = cos(t);
        theta = t;
    }
    float v, h;
    if (data[2] == 1.f) {
        v = theta * deg;
        h = (x == 0.f && y == 0.f) ? 0.f : atan2(y, x) * deg;
        if (h < 0.f) h += 360.f;
        if (ha[0] == 90.f && ha[nh-1] == 270.f) {
            if (h < 90.f) h = 180.f - h;
            if (h > 270.f) h = 540.f - h;
        } else {
            if (ha[nh-1] <= 180.f && h > 180.f) h = 360.f - h;
            if (ha[nh-1] <= 90.f && h > 90.f) h = 180.f - h;
        }
    } else {
        if (z < 0.f) return 0.f;
        if (data[2] == 2.f) {
            h = asin(x < -1.f ? -1.f : (x > 1.f ? 1.f : x)) * deg;
            v = y == 0.f ? 0.f : atan2(y,z) * deg;
        } else {
            h = x == 0.f ? 0.f : atan2(x,z) * deg;
            v = asin(y < -1.f ? -1.f : (y > 1.f ? 1.f : y)) * deg;
        }
        if (ha[0] == 0.f && h < 0.f) h = -h;
        if (va[0] == 0.f && v < 0.f) v = -v;
    }
    if (v < va[0] || v > va[nv-1]) return 0.f;
    int i = iesInterval(va,nv,v);
    int j = iesInterval(ha,nh,h);
    float t = (v - va[i]) / (va[i+1] - va[i]);
    int k = j * nv + i;
    float a = cd[k] + t * (cd[k+1] - cd[k]);
    if (nh == 1) return data[4] * a;
    float u = (h - ha[j]) / (ha[j+1] - ha[j]);
    float b = cd[k+nv] + t * (cd[k+nv+1] - cd[k+nv]);
    return data[4] * (a + u * (b - a));
}

#undef IES_TABLE
#undef IES_INDEX
#if !defined(ISPC) && !defined(__METAL_VERSION__)
}}
#endif
