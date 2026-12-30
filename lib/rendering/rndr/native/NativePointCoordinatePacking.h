// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeAnalyticPrimvars.h"
#include <moonray/rendering/rt/gpu/metal/native/NativePointCoordinates.h>

namespace moonray::rndr {

inline const char* packNativePointCoordinates(NativeScene& scene, const rt::MetalGPUAccelerator& accelerator,
                                              bool& animated)
{
    if (!scene.mFrame.analytic) return nullptr;
    const auto* records = accelerator.getNativeHitRecords();
    const auto start = scene.mCorners.size();
    constexpr size_t maxCorners = (64u * 1024u * 1024u) / sizeof(native::Corner);
    for (size_t i = 0; i < scene.mMeshes.size(); ++i) {
        const auto& record = records[i].mData;
        if (record.mSurface != rt::SURFACE_POINTS) continue;
        const auto* primitive = native::analyticAttributesSource(record.mUserData);
        if (!native::supportsNativePointCoordinates(primitive)) return "animated point coordinates or authored shading frame";
        const auto* attrs = primitive->getAttributes();
        if (!attrs) continue;
        const auto key = native::pointCoordinateKey(*attrs);
        if (key.getIndex() < 0) continue;
        const size_t count = primitive->getSubPrimitiveCount();
        const size_t samples = attrs->getTimeSampleCount(key.getIndex());
        if (count == 0) continue;
        if (count > (maxCorners - (scene.mCorners.size() - start)) / samples ||
            count > (std::numeric_limits<uint32_t>::max() - scene.mCorners.size()) / 3) {
            return "more than 64 MiB of point coordinates or scene address space";
        }
        auto& mesh = scene.mMeshes[i];
        mesh.firstCorner = scene.mCorners.size();
        mesh.cornerStride = samples == 2 ? count + 1 : 1;
        animated |= samples == 2;
        for (size_t sample = 0; sample < samples; ++sample) {
            for (size_t p = 0; p < count; ++p) {
                const auto st = getAnalyticPrimvar<scene_rdl2::math::Vec2f>(attrs, key, p, 1.f, int(sample));
                scene.mCorners.push_back({0u, st.x, st.y});
            }
        }
    }
    return nullptr;
}

} // namespace moonray::rndr
