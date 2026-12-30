// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/core/DeepBuffer.h>
#include <moonray/rendering/pbr/sampler/Sampler.h>
#include <moonray/rendering/rndr/FrameState.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <moonray/rendering/shading/AttributeKey.h>

#include <vector>

namespace moonray {
namespace rndr {

// Off until deep images match the CPU in a running renderer.
inline constexpr bool kNativeDeepQualified = false;

inline const char* unsupportedNativeDeep(const FrameState& fs, const native::Frame& frame)
{
    if (fs.mDeepFormat != int(pbr::DeepFormat::OpenEXR2_0) &&
        fs.mDeepFormat != int(pbr::DeepFormat::OpenDCX2_0)) return "unknown deep image format";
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
    ids.filter = fs.mDeepFormat == int(pbr::DeepFormat::OpenDCX2_0);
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

inline void configureNativeDeep(pbr::DeepBuffer& deep, unsigned samplesPerPixel)
{
    deep.setSamplesPerPixel(samplesPerPixel);
    const unsigned resolution = samplesPerPixel >= 64 ? 8 : samplesPerPixel >= 16 ? 4 :
                                samplesPerPixel >= 4 ? 2 : 1;
    deep.setSubpixelRes(resolution);
}

inline void setNativeDeepRaster(const FrameState& fs, const native::Frame& frame, float* values, size_t index,
                                unsigned x, unsigned y, unsigned sample, unsigned target, StereoView stereo)
{
    pbr::Sampler sampler(pbr::PixelScramble(x, y, fs.mFrameNumber, stereo), fs.mPixelFilter, true, target);
    const pbr::Sample offset = sampler.getPrimarySample(x, y, fs.mFrameNumber, sample, false, 0.f);
    float* record = values + index * frame.layerFloats + frame.deepOffset - 1;
    record[native::kDeepSurfaceRaster] = offset.pixelX;
    record[native::kDeepSurfaceRaster + 1] = offset.pixelY;
}

inline void mergeNativeDeep(pbr::DeepBuffer& deep, const native::Frame& frame,
                            const native::Pixel& pixel, const float* values, unsigned x, unsigned y,
                            bool volumeReplay = false)
{
    const float* record = values + frame.deepOffset - 1;
    if (!(record[0] >= 0.f)) return;
    const scene_rdl2::math::Vec3f normal(record[2], record[3], record[4]);
    const scene_rdl2::math::Color radiance(pixel.sum[0], pixel.sum[1], pixel.sum[2]);
    const bool masked = frame.deepVolumeEnabled || deep.getFormat() == pbr::DeepFormat::OpenDCX2_0;
    const float sx = masked ? record[native::kDeepSurfaceRaster] : .5f;
    const float sy = masked ? record[native::kDeepSurfaceRaster + 1] : .5f;
    deep.addSample(nullptr, x, y, sx, sy, 0, record + native::kDeepSurfaceHitFloats,
                   record[0], record[1], normal, volumeReplay ? 1.f : pixel.sum[3], radiance, values, 1.f, 1.f);
}

} // namespace rndr
} // namespace moonray
