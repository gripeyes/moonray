// SPDX-License-Identifier: Apache-2.0
#pragma once

// Uniform solid angle sampling of a rectangle, after Urena, Fajardo and King,
// An Area-Preserving Parametrization for Spherical Rectangles (EGSR 2013).
// Independent implementation from the paper.

#ifndef ISPC
#include <algorithm>
#include <cmath>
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
#ifndef ISPC
    using std::atan;
    using std::sqrt;
#endif
    return atan(x*y / (z * sqrt(x*x + y*y + z*z)));
}

// The position is in the light's local space. Draws and reverse hits must make
// the same choice, so it depends on nothing else.
static inline void
sphericalRectangleInit(SphericalRectangle& s, float px, float py, float pz, float halfWidth, float halfHeight)
{
#ifndef ISPC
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
sphericalRectangleSample(const SphericalRectangle& s, float u, float v, float& x, float& y)
{
#ifndef ISPC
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

#ifndef ISPC
} // namespace pbr
} // namespace moonray
#endif
