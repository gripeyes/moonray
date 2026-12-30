// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/core/DeepBuffer.h>
#include <moonray/rendering/rndr/FrameState.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <moonray/shading/AttributeKey.h>

#include <vector>

namespace moonray {
namespace rndr {

inline const char* unsupportedNativeDeep(const FrameState& fs, const native::Frame& frame)
{
    if (fs.mDeepFormat != int(pbr::DeepFormat::OpenEXR2_0)) return "deep images with subpixel masks";
    if (frame.maxPresence) return "deep images with presence or cutouts";
    if (fs.mDeepIDChannelNames->size() > native::kDeepSurfaceIdLimit) return "too many deep ID channels";
    if (fs.mRenderMode == RenderMode::PROGRESSIVE_FAST) return "deep images in fast preview";
    return nullptr;
}

inline void setupNativeDeep(const FrameState& fs, native::Frame& frame, std::vector<native::Layer>& layers,
                            std::vector<int>& attributeKeys, std::vector<float>& attributeMissing,
                            uint32_t& attributeFloats)
{
    native::Layer ids = {};
    ids.attribute = attributeFloats;
    for (const auto& name : *fs.mDeepIDChannelNames) {
        if (ids.channels == native::kDeepSurfaceIdLimit) break;
        attributeKeys.push_back(shading::TypedAttributeKey<float>(name).getIndex());
        attributeMissing.push_back(0.f);
        ++attributeFloats;
        ++ids.channels;
    }
    layers.push_back(ids);
    frame.deepOffset = 1 + frame.layerFloats;
    frame.layerFloats += native::kDeepSurfaceFloats;
}

inline void mergeNativeDeep(pbr::DeepBuffer& deep, const native::Frame& frame,
                            const native::Pixel& pixel, const float* values, unsigned x, unsigned y)
{
    const float* record = values + frame.deepOffset - 1;
    if (!(record[0] >= 0.f)) return;
    const scene_rdl2::math::Vec3f normal(record[2], record[3], record[4]);
    const scene_rdl2::math::Color radiance(pixel.sum[0], pixel.sum[1], pixel.sum[2]);
    // OpenEXR ignores the subpixel mask. The CPU writer handles segment
    // merging and derives coverage from the final film sample counts.
    deep.addSample(nullptr, x, y, .5f, .5f, 0, record + native::kDeepSurfaceHitFloats,
                   record[0], record[1], normal, pixel.sum[3], radiance, values, 1.f, 1.f);
}

} // namespace rndr
} // namespace moonray
