// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/core/Cryptomatte.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/scene/rdl2/Geometry.h>
#include <scene_rdl2/scene/rdl2/Layer.h>
#include <scene_rdl2/scene/rdl2/RenderOutput.h>
#include <scene_rdl2/scene/rdl2/SceneVariables.h>

#include <vector>

namespace moonray {
namespace rndr {

inline bool unsupportedNativeCryptomatte(const scene_rdl2::rdl2::RenderOutput& output)
{
    return output.getCryptomatteOutputP0() || output.getCryptomatteOutputRefP() ||
           output.getCryptomatteOutputRefN() || output.getCryptomatteOutputUV() ||
           output.getCryptomatteOutputBeauty() || output.getCryptomatteSupportResumeRender() ||
           output.getCryptomatteRecordReflected() || output.getCryptomatteRecordRefracted();
}

inline bool hasNativeCryptomatteRayEpsilon(const scene_rdl2::rdl2::Layer& layer)
{
    for (int id = 0; id < layer.getAssignmentCount(); ++id) {
        const auto* geometry = layer.lookupGeomAndPart(id).first;
        if (geometry && geometry->get(scene_rdl2::rdl2::Geometry::sRayEpsilon) > 0.f) return true;
    }
    return false;
}

inline unsigned appendNativeCryptomatteSettings(std::vector<float>& curves,
                                               const scene_rdl2::rdl2::SceneVariables& vars,
                                               bool multiPresence)
{
    using scene_rdl2::rdl2::SceneVariables;
    const unsigned offset = curves.size();
    curves.insert(curves.end(), {
        float(vars.get(SceneVariables::sMaxPresenceDepth)), vars.get(SceneVariables::sPresenceThreshold),
        1.f - scene_rdl2::math::saturate(vars.get(SceneVariables::sPresenceQuality)), float(multiPresence)
    });
    return offset + 1;
}

inline const char* nativeCryptomatteFailure(const native::Frame& frame, const float* values, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        switch (int(values[i * frame.layerFloats + frame.cryptomatteOffset])) {
        case native::CRYPTO_FRAGMENT_CAPACITY: return "too many Cryptomatte fragments for one pixel";
        case native::CRYPTO_STOCHASTIC_PRESENCE: return "stochastic presence in Cryptomatte fragments";
        case native::CRYPTO_NONFINITE_ID: return "nonfinite Cryptomatte ID";
        }
    }
    return nullptr;
}

inline void mergeNativeCryptomatte(pbr::CryptomatteBuffer& buffer, unsigned x, unsigned y, const float* pixel)
{
    using namespace scene_rdl2::math;
    const float* fragment = pixel + 1;
    for (int i = 0; i < native::kCryptomatteIds && fragment[3] > 0.f; ++i) {
        buffer.addAccumulatedSampleVector(x, y, fragment[0], fragment[1], Vec3f(fragment[4], fragment[5], fragment[6]),
                               Vec3f(fragment[7], fragment[8], fragment[9]), Color4(0.f),
                               Vec3f(0.f), Vec3f(0.f), Vec3f(0.f), Vec2f(0.f), unsigned(fragment[2]),
                               unsigned(fragment[3]));
        fragment += native::kCryptomatteFragmentFloats;
    }
}

} // namespace rndr
} // namespace moonray
