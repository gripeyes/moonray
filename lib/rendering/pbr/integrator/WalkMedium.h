// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "WalkAlbedo.h"

namespace moonray { namespace pbr {
inline float walkFlight(float u, float sigma)
{
    return -std::log1p(-std::clamp(u, 0.f, 0x1.fffffep-1f)) / sigma;
}

// Eight-point Gauss-Legendre on [0,1] with the projected area factor.
template<typename Transmission>
inline float walkExitFlux(const Transmission& t)
{
    constexpr float mu[] = {.01985507f,.10166676f,.23723380f,.40828268f,
                            .59171732f,.76276620f,.89833324f,.98014493f};
    constexpr float w[] = {.10122854f,.22238103f,.31370665f,.36268378f};
    float flux = 0.f;
    for (int i = 0; i < 8; ++i) flux += w[std::min(i,7-i)] * mu[i] * t.eval(mu[i]).r;
    return flux;
}

inline float
walkSingleAlbedo(float color, float g, bool physical)
{
    const float a = std::isfinite(color) ? std::clamp(color, 0.f, 1.f) : 0.f;
    return physical ? a : walkAlbedo(a, g);
}

struct WalkMedium
{
    float extinction; // inverse scene units
    float albedo;
    float g;
};

// Apparent albedo is calibrated for cosine incidence on a matched half space.
// Physical input supplies single-scatter albedo and the actual mean free path.
// Chiang et al., SIGGRAPH 2016, eqs. 2 and 3, doi:10.1145/2897839.2927433.
// The similarity transform keeps reduced extinction fixed as g changes.
inline WalkMedium
makeWalkMedium(float color, float distanceMm, float metersPerUnit, float anisotropy, bool physical)
{
    if (!std::isfinite(distanceMm)) distanceMm = 0.f;
    if (!std::isfinite(anisotropy)) anisotropy = 0.f;
    const float a = std::isfinite(color) ? std::clamp(color, 0.f, 1.f) : 0.f;
    const float g = std::abs(anisotropy) <= .001f ? 0.f : std::clamp(anisotropy, -.5f, .8f);
    const float alpha = walkSingleAlbedo(a, g, physical);
    const float x = a - .8f;
    const float shape = physical ? 1.f : (1.9f - a + 3.5f*x*x) * (1.f - alpha*g);
    const float units = std::isfinite(metersPerUnit) && metersPerUnit > 0.f ? metersPerUnit : 1.f;
    // A zero channel is the local limit, not a transparent channel.
    const float mfp = std::clamp(distanceMm, .0001f, 1.e8f) * shape;
    return {1000.f * units / mfp, alpha, g};
}
}} // namespace moonray::pbr
