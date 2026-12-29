// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __METAL_VERSION__
#define PIGMENT_REF thread
#else
#define PIGMENT_REF
#endif

#ifdef ISPC
#define COAT_MATH(f) f
#define COAT_CONST static const uniform float
#define COAT_INDEX uniform int
#elif defined(__METAL_VERSION__)
namespace moonray {
namespace shading {
#define COAT_MATH(f) metal::f
#define COAT_CONST const float
#define COAT_INDEX int
#else
#include <cmath>
namespace moonray {
namespace shading {
#define COAT_MATH(f) std::f
#define COAT_CONST static constexpr float
#define COAT_INDEX int
#endif

// The standard mirror loses precision right above index matching.
// Exactly matched media need no delta. Reject incompatible shading frames.
static inline bool
supportsPigmentCoat(float n, float mu, float width, float diffuseError2, float adaptedError2)
{
    return (n == 1.f || (n >= 1.001f && n <= 3.f)) && mu > 0.f &&
           width == 0.f && diffuseError2 <= 1.e-12f && adaptedError2 <= 1.e-12f;
}

// Smooth dielectric above a Lambert reflector. A diffuse return forgets
// its incoming direction, so the infinite series reduces to a scalar per band.
struct PigmentBand {
    float depth, gain, escape;
};

struct PigmentCoat {
    float eta, coverage;
    PigmentBand red, green, blue;
};

struct CoatRay {
    float cosine, transmission;
};

static inline CoatRay
coatRay(float n, float u)
{
    CoatRay ray;
    if (n == 1.f) {
        ray.cosine = u;
        ray.transmission = 1.f;
    } else {
        const float c = COAT_MATH(sqrt)(((n - 1.f) * (n + 1.f) + u*u) / (n*n));
        const float s = (u - n*c) / (u + n*c);
        const float p = (n*u - c) / (n*u + c);
        ray.cosine = c;
        ray.transmission = 1.f - .5f * (s*s + p*p);
    }
    return ray;
}

static inline float
coatBeer(float depth, float cosine)
{
    if (depth == 0.f) return 1.f;
    if (depth >= 90.f || cosine <= 0.f) return 0.f;
    return COAT_MATH(exp)(-depth / cosine);
}

static inline PigmentBand
pigmentBand(float n, float b, float color, float thickness)
{
    PigmentBand band;
    band.depth = thickness <= 0.f ? 0.f : (color <= 0.f ? 90.f : -thickness * COAT_MATH(log)(color));
    // Gauss-Legendre on [0,1]. Subtract the transmitted flux in exterior
    // coordinates to avoid integrating through the critical angle.
    COAT_CONST x[12] = {.009219683f,.047941372f,.11504866f,.20634102f,.31608425f,.43738330f,
                        .56261670f,.68391575f,.79365898f,.88495134f,.95205863f,.99078032f};
    COAT_CONST w[12] = {.023587668f,.053469663f,.080039164f,.10158371f,.11674627f,.12457352f,
                        .12457352f,.11674627f,.10158371f,.080039164f,.053469663f,.023587668f};
    float loss = 0.f, exitFlux = 0.f, escape = 0.f;
    for (COAT_INDEX i = 0; i < 12; ++i) {
        const CoatRay ray = coatRay(n, x[i]);
        const float weight = 2.f * x[i] * w[i];
        const float t = coatBeer(band.depth, ray.cosine);
        loss += weight * (1.f - coatBeer(2.f * band.depth, x[i]));
        escape += weight * ray.transmission * t;
        exitFlux += weight * ray.transmission * t*t;
    }
    // n^2 (1 - b R), rearranged to avoid cancellation for white paint.
    band.gain = n == 1.f ? b : b / (n*n * (1.f - b + b*loss) + b*exitFlux);
    band.escape = escape;
    return band;
}

static inline float
pigmentResponse(PIGMENT_REF const PigmentBand &band, float b, float coverage,
                PIGMENT_REF const CoatRay &outRay, PIGMENT_REF const CoatRay &inRay, bool integrated)
{
    const float ti = integrated ? band.escape :
        inRay.transmission * coatBeer(band.depth, inRay.cosine);
    const float to = outRay.transmission * coatBeer(band.depth, outRay.cosine);
    return (1.f - coverage)*b + coverage*band.gain*ti*to;
}

#ifndef ISPC
} // namespace shading
} // namespace moonray
#endif
#undef COAT_MATH
#undef COAT_CONST
#undef COAT_INDEX
#undef PIGMENT_REF
