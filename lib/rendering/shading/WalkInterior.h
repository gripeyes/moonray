// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <moonray/rendering/shading/EvalShader.h>
#include <moonray/rendering/shading/State.h>
#include <moonray/rendering/shading/Xform.h>
#include <moonray/rendering/shading/bsdf/Microflake.h>
#include <scene_rdl2/scene/rdl2/Map.h>
#include <scene_rdl2/scene/rdl2/Material.h>

#include <algorithm>
#include <cmath>

namespace moonray {
namespace shading {

/// Color, density and fibers inside a random walk medium. The material owns
/// it, and the maps are evaluated at the positions the walk visits.
struct WalkInterior
{
    const scene_rdl2::rdl2::Material* mMaterial = nullptr;
    const scene_rdl2::rdl2::Map* mColorMap = nullptr;
    const scene_rdl2::rdl2::Map* mDensityMap = nullptr;
    scene_rdl2::math::Color mColor{1.f};
    float mDensity = 1.f;
    // Fibers after Jakob et al., A Radiative Transfer Framework for Rendering
    // Materials with Anisotropic Structure (2010). Zero is off, one is aligned.
    float mFibers = 0.f;
    scene_rdl2::math::Vec3f mFiber{0.f, 1.f, 0.f};      // object space
    const scene_rdl2::rdl2::Map* mFiberMap = nullptr;
    const Xform* mXform = nullptr;

    bool isUniform() const
    {
        return !mColorMap && !mDensityMap && mDensity == 1.f && mColor == scene_rdl2::math::sWhite && !hasFibers();
    }

    bool hasFibers() const { return mFibers > 0.f; }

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

    /// Fibers at the state, in render space.
    Microflake fibers(TLState* tls, const State& state) const
    {
        using scene_rdl2::math::Vec3f;
        Vec3f v = mFiber;
        if (mFiberMap) {
            const scene_rdl2::math::Color c = sampleMap(mFiberMap, tls, state);
            v = Vec3f(c.r, c.g, c.b);
        }
        v = mXform->transformVector(ispc::SHADING_SPACE_OBJECT, ispc::SHADING_SPACE_RENDER, state, v);
        const float length = v.length();
        v = std::isfinite(length) && length > 1.e-12f ? v / length : Vec3f(0.f, 1.f, 0.f);
        Microflake m;
        microflakeInit(m, true, v.x, v.y, v.z, roughness(), 0.f);
        return m;
    }

    /// Extinction across the fibers. The average over all directions is one, so
    /// the walk distance keeps its meaning.
    float fiberExtinction() const
    {
        const float r = roughness(), e = std::sqrt(1.f - r*r);
        return 2.f / (r + (e > 1.e-3f ? std::asin(e) / e : 1.f));
    }

private:
    float roughness() const { return std::clamp(1.f - mFibers, 0.05f, 1.f); }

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
