// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <moonray/rendering/shading/EvalShader.h>
#include <moonray/rendering/shading/State.h>
#include <scene_rdl2/scene/rdl2/Map.h>
#include <scene_rdl2/scene/rdl2/Material.h>

#include <algorithm>
#include <cmath>

namespace moonray {
namespace shading {

/// Color and density that vary inside a random walk medium. The material owns
/// it, and the maps are evaluated at the positions the walk visits.
struct WalkInterior
{
    const scene_rdl2::rdl2::Material* mMaterial = nullptr;
    const scene_rdl2::rdl2::Map* mColorMap = nullptr;
    const scene_rdl2::rdl2::Map* mDensityMap = nullptr;
    scene_rdl2::math::Color mColor{1.f};
    float mDensity = 1.f;

    bool isUniform() const
    {
        return !mColorMap && !mDensityMap && mDensity == 1.f && mColor == scene_rdl2::math::sWhite;
    }

    scene_rdl2::math::Color color(TLState* tls, const State& state) const
    {
        return mColor * sampleMap(mColorMap, tls, state);
    }

    /// Relative to the density at the walk distance, which is the highest.
    float density(TLState* tls, const State& state) const
    {
        const scene_rdl2::math::Color c = sampleMap(mDensityMap, tls, state);
        const float d = mDensity * (c.r + c.g + c.b) / 3.f;
        return std::isfinite(d) ? std::clamp(d, 0.f, 1.f) : 0.f;
    }

private:
    scene_rdl2::math::Color sampleMap(const scene_rdl2::rdl2::Map* map, TLState* tls, const State& state) const
    {
        scene_rdl2::math::Color result(1.f);
        if (map) {
            sample(mMaterial, map, tls, state, &result);
        }
        return result;
    }
};

} // namespace shading
} // namespace moonray
