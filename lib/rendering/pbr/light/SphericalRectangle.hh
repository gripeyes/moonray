// SPDX-License-Identifier: Apache-2.0
#pragma once

// Uniform solid angle sampling of a rectangle, after Urena, Fajardo and King,
// An Area-Preserving Parametrization for Spherical Rectangles (EGSR 2013).
// Independent implementation from the paper.

#if defined(__METAL_VERSION__)
#define MOONRAY_RECTANGLE_REF thread
#else
#define MOONRAY_RECTANGLE_REF
#endif

#ifndef ISPC
#ifndef __METAL_VERSION__
#include <algorithm>
#include <cmath>
#endif
namespace moonray {
namespace pbr {
#endif

struct SphericalRectangle
{
    float x0, x1, y0, y1, z;    // corners and plane relative to the shading point
    float b0, b1, k;
    float solidAngle;           // zero when area sampling is the better choice
};

static inline float
sphericalRectangleCorner(float x, float y, float z)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::atan;
    using std::sqrt;
#endif
    return atan(x*y / (z * sqrt(x*x + y*y + z*z)));
}

// The position is in the light's local space. Draws and reverse hits must make
// the same choice, so it depends on nothing else.
static inline void
sphericalRectangleInit(MOONRAY_RECTANGLE_REF SphericalRectangle& s, float px, float py, float pz, float halfWidth, float halfHeight)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::abs;
    using std::sqrt;
#endif
    s.solidAngle = 0.f;
    // Beyond four half diagonals both densities are nearly the same.
    const float limit = 16.f * (halfWidth*halfWidth + halfHeight*halfHeight);
    if (px*px + py*py + pz*pz > limit) return;

    s.x0 = -halfWidth - px;
    s.x1 = halfWidth - px;
    s.y0 = -halfHeight - py;
    s.y1 = halfHeight - py;
    s.z = abs(pz);
    const float z2 = pz*pz;
    if (!(z2 > 0.f)) return;

    // Each term is the arcsine of the product of two edge plane normals. The
    // arctangent form keeps its precision when the point is close to the plane.
    const float a0 = sphericalRectangleCorner(-s.y0, s.x1, s.z);
    const float a1 = sphericalRectangleCorner(s.x1, s.y1, s.z);
    const float a2 = sphericalRectangleCorner(s.y1, -s.x0, s.z);
    const float a3 = sphericalRectangleCorner(-s.x0, -s.y0, s.z);
    const float angle = a0 + a1 + a2 + a3;
    s.b0 = -s.y0 / sqrt(z2 + s.y0*s.y0);
    s.b1 = s.y1 / sqrt(z2 + s.y1*s.y1);
    s.k = 3.14159265359f - a2 - a3;
    // Slivers lose their float precision here and gain nothing.
    if (angle > 1.e-3f) s.solidAngle = angle;
}

// Point on the rectangle, relative to the shading point.
static inline void
sphericalRectangleSample(MOONRAY_RECTANGLE_REF const SphericalRectangle& s, float u, float v,
                         MOONRAY_RECTANGLE_REF float& x, MOONRAY_RECTANGLE_REF float& y)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::cos;
    using std::max;
    using std::min;
    using std::sin;
    using std::sqrt;
#endif
    const float au = u * s.solidAngle + s.k;
    const float fu = (cos(au) * s.b0 - s.b1) / sin(au);
    // cu / sqrt(1 - cu^2) with cu = sign(fu) / sqrt(fu^2 + b0^2)
    const float rest = sqrt(max(fu*fu + s.b0*s.b0 - 1.f, 1.e-14f));
    x = min(max((fu > 0.f ? s.z : -s.z) / rest, s.x0), s.x1);

    const float d2 = x*x + s.z*s.z;
    const float h0 = s.y0 / sqrt(d2 + s.y0*s.y0);
    const float h1 = s.y1 / sqrt(d2 + s.y1*s.y1);
    const float h = h0 + v * (h1 - h0);
    y = min(max(h * sqrt(d2 / max(1.f - h*h, 1.e-14f)), s.y0), s.y1);
}

// The random numbers which lead to a point on the rectangle, relative to the
// shading point. The map keeps area, so the first one is a ratio of areas.
static inline void
sphericalRectangleInvert(MOONRAY_RECTANGLE_REF const SphericalRectangle& s, float x, float y,
                         MOONRAY_RECTANGLE_REF float& u, MOONRAY_RECTANGLE_REF float& v)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::max;
    using std::min;
    using std::sqrt;
#endif
    const float part = sphericalRectangleCorner(x, s.y1, s.z) - sphericalRectangleCorner(s.x0, s.y1, s.z) -
                       sphericalRectangleCorner(x, s.y0, s.z) + sphericalRectangleCorner(s.x0, s.y0, s.z);
    u = min(max(part / s.solidAngle, 0.f), 1.f);
    const float d2 = x*x + s.z*s.z;
    const float h0 = s.y0 / sqrt(d2 + s.y0*s.y0);
    const float h1 = s.y1 / sqrt(d2 + s.y1*s.y1);
    v = min(max((y / sqrt(d2 + y*y) - h0) / (h1 - h0), 0.f), 1.f);
}

// A surface receives light by the cosine to its normal. Following the cosines of
// the four corners removes most of what is left of that noise (Hart et al. 2020,
// Practical Product Sampling by Fitting and Composing Warps). Peters 2021 solves
// the same problem exactly at a higher cost.
struct CosineWarp
{
    float w00, w10, w01, w11;   // first index follows u
};

// The normal is in the light's local space, z as the signed height of the light
// over the point. A zero normal leaves the sampling as it is.
static inline void
cosineWarpInit(MOONRAY_RECTANGLE_REF CosineWarp& c, MOONRAY_RECTANGLE_REF const SphericalRectangle& s,
               float nx, float ny, float nz)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::max;
    using std::sqrt;
#endif
    const float z2 = s.z*s.z;
    c.w00 = max((nx*s.x0 + ny*s.y0 + nz) / sqrt(s.x0*s.x0 + s.y0*s.y0 + z2), 0.f);
    c.w10 = max((nx*s.x1 + ny*s.y0 + nz) / sqrt(s.x1*s.x1 + s.y0*s.y0 + z2), 0.f);
    c.w01 = max((nx*s.x0 + ny*s.y1 + nz) / sqrt(s.x0*s.x0 + s.y1*s.y1 + z2), 0.f);
    c.w11 = max((nx*s.x1 + ny*s.y1 + nz) / sqrt(s.x1*s.x1 + s.y1*s.y1 + z2), 0.f);
    // The middle can face the surface when no corner does. Keep every density
    // well above zero.
    const float least = .1f * max(max(c.w00, c.w10), max(c.w01, c.w11)) + .02f;
    c.w00 += least;
    c.w10 += least;
    c.w01 += least;
    c.w11 += least;
}

// Density over the unit square, one on average.
static inline float
cosineWarpPdf(MOONRAY_RECTANGLE_REF const CosineWarp& c, float u, float v)
{
    const float w = (1.f - v) * ((1.f - u) * c.w00 + u * c.w10) + v * ((1.f - u) * c.w01 + u * c.w11);
    return 4.f * w / (c.w00 + c.w10 + c.w01 + c.w11);
}

static inline float
cosineWarpLinear(float a, float b, float u)
{
#if !defined(ISPC) && !defined(__METAL_VERSION__)
    using std::min;
    using std::sqrt;
#endif
    const float sum = u * (a + b);
    return min(sum / (a + sqrt(a*a + (b - a) * sum)), 1.f);
}

static inline void
cosineWarpSample(MOONRAY_RECTANGLE_REF const CosineWarp& c,
                         MOONRAY_RECTANGLE_REF float& u, MOONRAY_RECTANGLE_REF float& v)
{
    v = cosineWarpLinear(c.w00 + c.w10, c.w01 + c.w11, v);
    u = cosineWarpLinear((1.f - v) * c.w00 + v * c.w01, (1.f - v) * c.w10 + v * c.w11, u);
}

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif

#undef MOONRAY_RECTANGLE_REF
