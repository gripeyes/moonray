// EON BRDF and CLTC importance sampling adapted from the reference GLSL for
// Jamie Portsmouth, Peter Kutz, and Stephen Hill, "EON: A Practical
// Energy-Preserving Rough Diffuse BRDF", JCGT 14(1), 2025, revised 2026-02-04.
// https://jcgt.org/published/0014/01/06/
// https://github.com/jamportz/EON-diffuse
// SPDX-License-Identifier: MIT
//
// Copyright (c) 2024 Jamie Portsmouth
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#if defined(ISPC)
#define MOONRAY_EON_MATH(name) name
#define MOONRAY_EON_CONSTANT static const uniform float
#define MOONRAY_EON_OUT
#elif defined(__METAL_VERSION__)
namespace moonray {
namespace shading {

#define MOONRAY_EON_MATH(name) metal::name
#define MOONRAY_EON_CONSTANT constant constexpr float
#define MOONRAY_EON_OUT thread
#else
#include <algorithm>
#include <cmath>

namespace moonray {
namespace shading {

#define MOONRAY_EON_MATH(name) std::name
#define MOONRAY_EON_CONSTANT constexpr float
#define MOONRAY_EON_OUT
#endif

MOONRAY_EON_CONSTANT eonPi = 3.14159265358979323846f;
MOONRAY_EON_CONSTANT eonInvPi = 1.0f / eonPi;
MOONRAY_EON_CONSTANT eonFonC1 = 0.5f - 2.0f / (3.0f * eonPi);
MOONRAY_EON_CONSTANT eonFonC2 = 2.0f / 3.0f - 28.0f / (15.0f * eonPi);

inline float
eonSqrtNonnegative(float x)
{
    return MOONRAY_EON_MATH(sqrt)(MOONRAY_EON_MATH(max)(0.0f, x));
}

// Directional single-scattering energy deficit divided by roughness * A_F.
inline float
eonFonDeficitFactor(float mu)
{
    const float sinTheta = eonSqrtNonnegative((1.0f - mu) * (1.0f + mu));
    const float g = sinTheta * (MOONRAY_EON_MATH(acos)(mu) - sinTheta * mu)
        + (2.0f / 3.0f) * (sinTheta * mu * (1.0f + sinTheta + sinTheta * sinTheta)
                            / (1.0f + sinTheta) - sinTheta);
    return MOONRAY_EON_MATH(max)(0.0f, eonFonC1 - g * eonInvPi);
}

// Evaluate the angular factors once for all three pigment channels.
struct EonResponse
{
    float single;
    float multiple;
    float averageDeficit;
};

inline float
eonTint(EonResponse response, float albedo)
{
    const float d = response.averageDeficit;
    const float rhoMs = albedo * albedo * (1.0f - d) / (1.0f - albedo * d);
    return response.single * albedo + response.multiple * rhoMs;
}

// Integrate the BRDF analytically for lobe selection.
inline EonResponse
eonDirectional(float cosOut, float roughness)
{
    const float b = roughness / (1.0f + eonFonC1 * roughness);
    const float loss = b * eonFonDeficitFactor(MOONRAY_EON_MATH(min)(cosOut, 1.0f));
    EonResponse response = {1.0f - loss, loss, b * (eonFonC1 - eonFonC2)};
    return response;
}

// Unit directions point away from the surface. dotProjected is the dot
// product of their tangent projections. Neither term includes the cosine.
inline EonResponse
eonEval(float cosOut, float cosIn, float dotProjected, float roughness)
{
    const float a = 1.0f / (1.0f + eonFonC1 * roughness);
    const float b = roughness * a;
    const float sOverT = dotProjected > 0.0f
        ? dotProjected / MOONRAY_EON_MATH(max)(cosOut, cosIn) : dotProjected;
    const float averageDeficitFactor = eonFonC1 - eonFonC2;
    EonResponse response;
    response.single = (a + b * sOverT) * eonInvPi;
    response.averageDeficit = b * averageDeficitFactor;
    response.multiple = b / averageDeficitFactor
        * eonFonDeficitFactor(MOONRAY_EON_MATH(min)(cosOut, 1.0f))
        * eonFonDeficitFactor(MOONRAY_EON_MATH(min)(cosIn, 1.0f)) * eonInvPi;
    return response;
}

inline void
eonLtcCoefficients(float mu, float r, MOONRAY_EON_OUT float& a, MOONRAY_EON_OUT float& b,
                   MOONRAY_EON_OUT float& c, MOONRAY_EON_OUT float& d)
{
    c = 1.0f + r * (0.20013f + (-0.506373f + 0.261777f * mu) * mu);
    if (mu == 1.0f) {
        // The projected outgoing direction vanishes at normal incidence.
        a = c;
        b = d = 0.0f;
        return;
    }

    a = 1.0f + r * (0.303392f + (-0.518982f + 0.111709f * mu) * mu
                    + (-0.276266f + 0.335918f * mu) * r);
    b = r * (-1.16407f + 1.15859f * mu + (0.150815f - 0.150105f * mu) * r)
        / (mu * mu * mu - 1.43545f);
    d = r * (0.540852f + (-1.01625f + 0.475392f * mu) * mu)
        / (-1.0743f + (0.0725628f + mu) * mu);
}

inline float
eonCltcAreaFraction(float d)
{
    return 0.5f * (1.0f + 1.0f / MOONRAY_EON_MATH(sqrt)(1.0f + d * d));
}

inline float
eonUniformProbability(float mu, float r)
{
    return MOONRAY_EON_MATH(pow)(r, 0.1f)
        * (0.162925f + (-0.372058f + (0.538233f - 0.290822f * mu) * mu) * mu);
}

// Solid-angle density of the same CLTC and uniform mixture used in eonSample.
inline float
eonPdf(float cosOut, float cosIn, float localWiX, float roughness)
{
    if (cosOut <= 0.0f || cosIn <= 0.0f) {
        return 0.0f;
    }
    if (roughness == 0.0f) {
        return MOONRAY_EON_MATH(min)(cosIn, 1.0f) * eonInvPi;
    }

    const float mu = MOONRAY_EON_MATH(min)(cosOut, 1.0f);
    const float z = MOONRAY_EON_MATH(min)(cosIn, 1.0f);
    const float sinIn = eonSqrtNonnegative((1.0f - z) * (1.0f + z));
    const float x = MOONRAY_EON_MATH(max)(-sinIn, MOONRAY_EON_MATH(min)(sinIn, localWiX));
    const float ySquared = MOONRAY_EON_MATH(max)(0.0f, sinIn * sinIn - x * x);

    float a, b, c, d;
    eonLtcCoefficients(mu, roughness, a, b, c, d);
    const float ad = a - b * d;
    const float determinant = c * ad;
    // Apply adj(M) to wi. Only the squared y component enters the Jacobian.
    const float hx = c * (x - b * z);
    const float hz = c * (a * z - d * x);
    const float lengthSquared = hx * hx + ad * ad * ySquared + hz * hz;
    const float cltcPdf = determinant * determinant * MOONRAY_EON_MATH(max)(0.0f, hz) * eonInvPi
        / (lengthSquared * lengthSquared * eonCltcAreaFraction(d));
    const float uniformProbability = eonUniformProbability(mu, roughness);
    return (1.0f - uniformProbability) * cltcPdf + uniformProbability * (0.5f * eonInvPi);
}

// Samples a unit direction in the frame with wo = (sqrt(1 - cosOut^2), 0, cosOut).
// cosOut is positive, and roughness and both random numbers lie in [0, 1].
inline void
eonSample(float cosOut, float roughness, float u1, float u2,
          MOONRAY_EON_OUT float& x, MOONRAY_EON_OUT float& y, MOONRAY_EON_OUT float& z)
{
    const float mu = MOONRAY_EON_MATH(min)(cosOut, 1.0f);
    const float phi = 2.0f * eonPi * u2;
    const float cosPhi = MOONRAY_EON_MATH(cos)(phi);
    const float sinPhi = MOONRAY_EON_MATH(sin)(phi);
    if (roughness == 0.0f) {
        const float radius = MOONRAY_EON_MATH(sqrt)(u1);
        x = radius * cosPhi;
        y = radius * sinPhi;
        z = MOONRAY_EON_MATH(sqrt)(1.0f - u1);
        return;
    }

    const float uniformProbability = eonUniformProbability(mu, roughness);
    if (u1 < uniformProbability) {
        z = u1 / uniformProbability;
        const float radius = eonSqrtNonnegative((1.0f - z) * (1.0f + z));
        x = radius * cosPhi;
        y = radius * sinPhi;
        return;
    }

    const float radius = MOONRAY_EON_MATH(sqrt)((u1 - uniformProbability) / (1.0f - uniformProbability));
    float a, b, c, d;
    eonLtcCoefficients(mu, roughness, a, b, c, d);
    const float areaFraction = eonCltcAreaFraction(d);
    const float hy = radius * sinPhi;
    const float halfWidth = eonSqrtNonnegative((1.0f - hy) * (1.0f + hy));
    // The clipped disk lies on the side favored by d * hx + hz >= 0.
    const float shift = (1.0f - areaFraction) * halfWidth;
    const float hx = areaFraction * radius * cosPhi + (d < 0.0f ? -shift : shift);
    const float hz = eonSqrtNonnegative((halfWidth - hx) * (halfWidth + hx));
    const float tx = a * hx + b * hz;
    const float ty = c * hy;
    const float tz = MOONRAY_EON_MATH(max)(0.0f, d * hx + hz);
    const float inverseLength = 1.0f / MOONRAY_EON_MATH(sqrt)(tx * tx + ty * ty + tz * tz);
    x = tx * inverseLength;
    y = ty * inverseLength;
    z = tz * inverseLength;
}

#undef MOONRAY_EON_CONSTANT
#undef MOONRAY_EON_OUT
#undef MOONRAY_EON_MATH

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
