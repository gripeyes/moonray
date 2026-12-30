// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef __METAL_VERSION__
#include <cmath>
#endif

namespace moonray {
namespace shading {

// Principal curvature in an orthonormal basis of the tangent plane.
// Diagonalizing the symmetric form avoids subtracting two nearly equal
// squares in H^2-K and normalizing a zero eigenvector at an umbilic.
struct PrincipalCurvature {
    float first, second;
    float x, y;  // unit eigenvector in the Gram-Schmidt basis of dPds,dPdt
};

inline PrincipalCurvature principalCurvature(float e, float f, float g, float l, float m, float n)
{
#ifdef __METAL_VERSION__
    using metal::sqrt;
#else
    using std::sqrt;
#endif
    const float det = e*g - f*f;
    if (!(det > 1.e-7f * e*g)) return {0.f, 0.f, 1.f, 0.f};
    const float a = l / e;
    const float b = (m - f*a) / sqrt(det);
    const float c = (e*n - 2.f*f*m + f*f*a) / det;
    const float center = .5f * (a + c);
    const float d = .5f * (a - c);
    const float radius = sqrt(d*d + b*b);
    const float x = d >= 0.f ? radius + d : b;
    const float y = d >= 0.f ? b : radius - d;
    const float len = sqrt(x*x + y*y);
    return {center + radius, center - radius, len > 0.f ? x / len : 1.f, len > 0.f ? y / len : 0.f};
}

} // namespace shading
} // namespace moonray
