// SPDX-License-Identifier: Apache-2.0
#pragma once
// Conditional exit flux, excluding directly visible interfaces. Equal
// projected area cells in (cos^2 theta, phi) store 128 times RGB mass.
// Periodic azimuth and clamped radial interpolation preserve the integral.
#ifdef ISPC
#define MR_TABLE uniform float * varying
#define MR_ATAN2 atan2
#define MR_FLOOR floor
#else
#include <cmath>
namespace moonray {
namespace shading {
#define MR_TABLE const float*
#define MR_ATAN2 std::atan2
#define MR_FLOOR std::floor
#endif

struct LayerLookup {
    int a, b, c, d;
    float u, v;
};

static inline LayerLookup
layerLookup(float x, float y, float z)
{
    const float s = (x == 0.f && y == 0.f ? 0.f : MR_ATAN2(y, x)) * 2.54647908947f + 15.5f;
    const float t = (z > 1.f ? 1.f : z*z) * 8.f - .5f;
    const int i = (int)MR_FLOOR(s);
    const int j = (int)MR_FLOOR(t);
    const int row0 = j < 0 ? 0 : j * 16;
    const int row1 = j >= 7 ? 112 : (j + 1) * 16;
    LayerLookup l;
    l.a = (row0 + (i & 15)) * 3;
    l.b = (row0 + ((i + 1) & 15)) * 3;
    l.c = (row1 + (i & 15)) * 3;
    l.d = (row1 + ((i + 1) & 15)) * 3;
    l.u = s - i;
    l.v = t - j;
    return l;
}

static inline float
layerValue(MR_TABLE table, const LayerLookup &l, int k)
{
    const float lo = table[l.a+k]*(1.f-l.u) + table[l.b+k]*l.u;
    const float hi = table[l.c+k]*(1.f-l.u) + table[l.d+k]*l.u;
    return lo*(1.f-l.v) + hi*l.v;
}
#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
#undef MR_TABLE
#undef MR_ATAN2
#undef MR_FLOOR
