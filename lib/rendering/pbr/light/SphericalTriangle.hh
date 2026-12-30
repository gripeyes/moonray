// SPDX-License-Identifier: Apache-2.0
#pragma once

// Uniform solid angle sampling of a triangle, after Arvo, Stratified Sampling
// of Spherical Triangles (SIGGRAPH 1995). Independent implementation. Include
// the 3 component vector type before this file.

#ifdef ISPC
#define ST_VEC3 Vec3f
#define ST_MAKE Vec3f_ctor
#else
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif
namespace moonray {
namespace pbr {
#ifdef __METAL_VERSION__
#define ST_VEC3 float3
#define ST_MAKE float3
#else
#define ST_VEC3 scene_rdl2::math::Vec3f
#define ST_MAKE scene_rdl2::math::Vec3f
#endif
#endif

#ifdef __METAL_VERSION__
#define ST_REF thread
#else
#define ST_REF
#endif

// Beyond four edge lengths solid angle and area sampling are nearly the same.
static inline bool
sphericalTriangleNear(ST_REF const ST_VEC3& a, ST_REF const ST_VEC3& b, ST_REF const ST_VEC3& c)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::max;
#endif
    const ST_VEC3 ab = b - a;
    const ST_VEC3 bc = c - b;
    const ST_VEC3 ca = a - c;
    return dot(a, a) <= 16.f * max(dot(ab, ab), max(dot(bc, bc), dot(ca, ca)));
}

// Solid angle of a triangle with corners relative to the shading point (Van
// Oosterom and Strackee 1983).
static inline float
sphericalTriangleAngle(ST_REF const ST_VEC3& a, ST_REF const ST_VEC3& b, ST_REF const ST_VEC3& c)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::atan2;
#endif
    const float la = length(a);
    const float lb = length(b);
    const float lc = length(c);
    const float volume = abs(dot(a, cross(b - a, c - a)));
    return 2.f * atan2(volume, la*lb*lc + dot(a, b)*lc + dot(b, c)*la + dot(c, a)*lb);
}

// Barycentric weights of b and c for the point drawn on the triangle.
static inline void
sphericalTriangleSample(ST_REF const ST_VEC3& a, ST_REF const ST_VEC3& b, ST_REF const ST_VEC3& c, float solidAngle,
                        float u, float v, ST_REF float& wb, ST_REF float& wc)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::cos;
    using std::max;
    using std::min;
    using std::sin;
    using std::sqrt;
#endif
    const ST_VEC3 na = a * (1.f / length(a));
    const ST_VEC3 nb = b * (1.f / length(b));
    const ST_VEC3 nc = c * (1.f / length(c));

    // Corner at a. Its sine and cosine without the sines of the two sides.
    const float cosC = dot(na, nb);
    float sinAlpha = abs(dot(na, cross(nb - na, nc - na)));
    float cosAlpha = dot(nb, nc) - cosC * dot(na, nc);
    const float norm = 1.f / max(sqrt(sinAlpha*sinAlpha + cosAlpha*cosAlpha), 1.e-20f);
    sinAlpha *= norm;
    cosAlpha *= norm;

    // Cut off a triangle with the wanted share of the area by moving c along
    // its side a c.
    const float area = u * solidAngle;
    const float sinArea = sin(area);
    const float cosArea = cos(area);
    const float s = sinArea * cosAlpha - cosArea * sinAlpha;
    const float t = cosArea * cosAlpha + sinArea * sinAlpha;
    const float uu = t - cosAlpha;
    const float vv = s + sinAlpha * cosC;
    const float below = (vv * s + uu * t) * sinAlpha;
    const float ratio = abs(below) > 1.e-20f ? ((vv * t - uu * s) * cosAlpha - vv) / below : 1.f;
    const float q = min(max(ratio, -1.f), 1.f);
    ST_VEC3 side = nc - na * dot(na, nc);
    side = side * (1.f / max(length(side), 1.e-20f));
    const ST_VEC3 moved = na * q + side * sqrt(max(1.f - q*q, 0.f));

    // Then a point on the arc from b to the moved corner
    const ST_VEC3 gap = moved - nb;
    const float drop = v * .5f * dot(gap, gap);
    ST_VEC3 arc = moved - nb * dot(nb, moved);
    arc = arc * (1.f / max(length(arc), 1.e-20f));
    const ST_VEC3 w = nb * (1.f - drop) + arc * sqrt(max(drop * (2.f - drop), 0.f));

    // Back to the flat triangle
    const ST_VEC3 e1 = b - a;
    const ST_VEC3 e2 = c - a;
    const ST_VEC3 p = cross(w, e2);
    const float det = dot(e1, p);
    const float inv = abs(det) > 1.e-30f ? 1.f / det : 0.f;
    const ST_VEC3 o = a * -1.f;
    wb = min(max(dot(o, p) * inv, 0.f), 1.f);
    wc = min(max(dot(w, cross(o, e1)) * inv, 0.f), 1.f);
    const float sum = wb + wc;
    if (sum > 1.f) {
        wb /= sum;
        wc /= sum;
    }
}

#undef ST_VEC3
#undef ST_MAKE
#undef ST_REF

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif
