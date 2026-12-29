// SPDX-License-Identifier: Apache-2.0

#pragma once

// Roughness for bumps that texture filtering has averaged away. The spread of
// their slopes joins the roughness of the lobe, so brushed or woven relief
// keeps its direction in the distance. Olano and Baker, "LEAN Mapping" (I3D
// 2010). The lobe follows Heitz, "Understanding the Masking-Shadowing Function
// in Microfacet-Based BRDFs" (JCGT 2014).

#if defined(__METAL_VERSION__)
namespace moonray {
namespace shading {
#define DIRECTIONAL_ARG const thread metal::float3&
#define DIRECTIONAL_OUT thread
#elif !defined(ISPC)
#include <scene_rdl2/common/math/Math.h>
#include <scene_rdl2/common/math/ReferenceFrame.h>
#include <algorithm>
#include <cmath>
namespace moonray {
namespace shading {
#define DIRECTIONAL_ARG const scene_rdl2::math::Vec3f&
#define DIRECTIONAL_OUT
#else
#define DIRECTIONAL_ARG const varying Vec3f&
#define DIRECTIONAL_OUT varying
#endif

struct DirectionalRoughness
{
#if defined(__METAL_VERSION__)
    using Vec3f = metal::float3;
#elif !defined(ISPC)
    using Vec3f = scene_rdl2::math::Vec3f;
#endif
    Vec3f mTangent;        // direction of mAlphaU
    float mAlphaU, mAlphaV;
    float mSpread;         // sum of the added slope variances
};

// variance is that of the slopes along s, along t and their covariance, in the
// normal map frame S, T, surface. X, Y, N is the frame of the lobe.
static inline void
filterRoughness(DIRECTIONAL_ARG variance,
                DIRECTIONAL_ARG S, DIRECTIONAL_ARG T, DIRECTIONAL_ARG surface,
                DIRECTIONAL_ARG X, DIRECTIONAL_ARG Y, DIRECTIONAL_ARG N,
                const float alphaU, const float alphaV,
                DIRECTIONAL_OUT DirectionalRoughness& r)
{
#if defined(__METAL_VERSION__)
    using metal::atan2;
    using metal::cos;
    using metal::dot;
    using metal::max;
    using metal::min;
    using metal::sin;
    using metal::sqrt;
#elif !defined(ISPC)
    using std::atan2;
    using std::cos;
    using std::max;
    using std::min;
    using std::sin;
    using std::sqrt;
#endif
    const float ss = max(variance.x, 0.f), tt = max(variance.y, 0.f);
    const float limit = sqrt(ss * tt);
    const float st = max(min(variance.z, limit), -limit);

    // Slopes on the surface turn into slopes around the bumped normal
    const float nz = dot(N, surface);
    const float xs = nz * dot(X, S), xt = nz * dot(X, T);
    const float ys = nz * dot(Y, S), yt = nz * dot(Y, T);
    const float xx = xs * xs * ss + 2.f * xs * xt * st + xt * xt * tt;
    const float yy = ys * ys * ss + 2.f * ys * yt * st + yt * yt * tt;
    const float xy = xs * ys * ss + (xs * yt + xt * ys) * st + xt * yt * tt;
    r.mSpread = xx + yy;

    // A lobe of width alpha has slope variance alpha^2 / 2
    const float a = 0.5f * alphaU * alphaU + xx;
    const float b = 0.5f * alphaV * alphaV + yy;
    const float mean = 0.5f * (a + b), halfDifference = 0.5f * (a - b);
    const float reach = sqrt(halfDifference * halfDifference + xy * xy);
    const float angle = reach > 0.f ? 0.5f * atan2(xy, halfDifference) : 0.f;
    r.mTangent = X * cos(angle) + Y * sin(angle);
    r.mAlphaU = max(min(sqrt(2.f * (mean + reach)), 1.f), 0.001f);
    r.mAlphaV = max(min(sqrt(2.f * max(mean - reach, 0.f)), 1.f), 0.001f);
}

// Density of microfacet normals over four, with m given in the lobe frame
static inline float
directionalD4(const bool beckmann, const float alphaU, const float alphaV,
              const float mx, const float my, const float mz)
{
#if defined(__METAL_VERSION__)
    using metal::exp;
#elif !defined(ISPC)
    using std::exp;
#endif
    const float x = mx / (alphaU * mz), y = my / (alphaV * mz);
    const float t = x * x + y * y, z2 = mz * mz;
    const float scale = 0.0795774715f / (alphaU * alphaV * z2 * z2);
    return beckmann ? scale * exp(-t) : scale / ((1.f + t) * (1.f + t));
}

// Share of the microfacets seen from direction v in the lobe frame
static inline float
directionalG1(const bool beckmann, const float alphaU, const float alphaV,
              const float vx, const float vy, const float vz)
{
#if defined(__METAL_VERSION__)
    using metal::sqrt;
#elif !defined(ISPC)
    using std::sqrt;
#endif
    const float x = alphaU * vx, y = alphaV * vy;
    const float t = (x * x + y * y) / (vz * vz);
    if (beckmann) {
        const float a = t > 1.e-12f ? 1.f / sqrt(t) : 1.e6f;
        return a < 1.6f ? (3.535f * a + 2.181f * a * a) / (1.f + 2.276f * a + 2.577f * a * a) : 1.f;
    }
    return 2.f / (1.f + sqrt(1.f + t));
}

// Microfacet normal drawn from directionalD4 times its cosine
static inline void
directionalSample(const bool beckmann, const float alphaU, const float alphaV,
                  const float r1, const float r2,
                  DIRECTIONAL_OUT float& mx, DIRECTIONAL_OUT float& my, DIRECTIONAL_OUT float& mz)
{
#if defined(__METAL_VERSION__)
    using metal::cos;
    using metal::log;
    using metal::max;
    using metal::sin;
    using metal::sqrt;
#elif !defined(ISPC)
    using std::cos;
    using std::log;
    using std::max;
    using std::sin;
    using std::sqrt;
#endif
    const float rest = max(1.f - r1, 1.e-7f);
    const float slope = sqrt(beckmann ? -log(rest) : r1 / rest);
    const float phi = 6.28318530718f * r2;
    const float x = slope * alphaU * cos(phi), y = slope * alphaV * sin(phi);
    mz = 1.f / sqrt(1.f + x * x + y * y);
    mx = x * mz;
    my = y * mz;
}

#undef DIRECTIONAL_ARG
#undef DIRECTIONAL_OUT

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
