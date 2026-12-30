// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeOutputDeep.h"

#include <moonray/rendering/pbr/core/Aov.h>
#include <moonray/rendering/pbr/core/PbrTLState.h>
#include <moonray/rendering/pbr/integrator/VolumeProperties.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeOutputDeepVolume.h>
#include <scene_rdl2/render/util/Arena.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace moonray::rndr {

constexpr unsigned kDeepVolumeBatchPixels = 64;
constexpr size_t kDeepVolumeBatchBytes = 32 * 1024 * 1024;

inline const char* unsupportedNativeDeepVolume(const FrameState& fs)
{
    if (fs.mRenderMode != RenderMode::BATCH || fs.mSamplingMode != SamplingMode::UNIFORM ||
        fs.mPixelSampleMap || fs.mMaxSamplesPerPixel > 1024) return "nonuniform or unbounded deep volume sampling";
    if (fs.mRequiresCryptomatteBuffer) return "Cryptomatte with deep volume replay";
    if (fs.mRequiresHeatMap) return "heat map with deep volume replay";
    for (const auto& entry : *fs.mAovSchema) {
        if (entry.type() != pbr::AOV_TYPE_BEAUTY && entry.type() != pbr::AOV_TYPE_ALPHA) {
            return "extra AOV channels in deep volume samples";
        }
    }
    return nullptr;
}

struct NativeDeepVolumeSample
{
    native::DeepVolumeRay ray;
    float x, y;
};

inline bool nativeDeepVolumeHit(const native::DeepVolumeRay& ray)
{
    const auto* end = ray.records + ray.events;
    return std::any_of(ray.records, end, [](const native::DeepVolumeEvent& event) {
        return event.type == native::DEEP_VOLUME_SEGMENT;
    });
}

// Bound the aligned scratch array in DeepBuffer::VolumePixelBuffer::mergeSegments.
inline bool nativeDeepVolumeCompressionFits(const NativeDeepVolumeSample* samples, unsigned count)
{
    constexpr auto inf = std::numeric_limits<float>::infinity();
    float front = inf, back = -inf, span = 0.f;
    unsigned segmentCount = 0, rayCount = 0;
    for (unsigned sample = 0; sample < count; ++sample) {
        const auto& ray = samples[sample].ray;
        float first = inf, last = -inf;
        for (unsigned i = 0; i < ray.events; ++i) {
            const auto& event = ray.records[i];
            if (event.type != native::DEEP_VOLUME_SEGMENT) continue;
            if (!(event.begin >= last && event.end > event.begin && std::isfinite(event.end))) return false;
            first = std::min(first, event.begin);
            last = event.end;
            ++segmentCount;
        }
        if (last == -inf) continue;
        front = std::min(front, first);
        back = std::max(back, last);
        span += last - first;
        ++rayCount;
    }
    if (!segmentCount) return true;
    const float aligned = std::ceil((back - front) / (span / segmentCount));
    return aligned <= float(kDeepVolumeBatchBytes / sizeof(scene_rdl2::math::Color) / rayCount);
}

inline void mergeNativeDeepVolume(pbr::DeepBuffer& deep, pbr::TLState* tls, unsigned x, unsigned y,
                                  const NativeDeepVolumeSample* samples, unsigned count)
{
    using scene_rdl2::math::Color;
    SCOPED_MEM(tls->mPixelArena);
    std::array<pbr::VolumeProperties, native::kDeepVolumeEventLimit> segments;
    for (unsigned sample = 0; sample < count; ++sample) {
        const auto& input = samples[sample];
        unsigned segmentCount = 0;
        for (unsigned i = 0; i < input.ray.events; ++i) {
            const auto& event = input.ray.records[i];
            const Color value(event.value.x, event.value.y, event.value.z);
            if (event.type == native::DEEP_VOLUME_SEGMENT) {
                auto& segment = segments[segmentCount++];
                segment.mTStart = event.begin;
                segment.mDelta = event.end - event.begin;
                segment.mSigmaT = value;
            } else {
                const auto& tr = event.transmittance;
                deep.addVolumeSample(tls, x, y, event.begin, Color(tr.x, tr.y, tr.z), value, nullptr);
            }
        }
        if (segmentCount) {
            deep.addVolumeSegments(tls, x, y, input.x, input.y, input.ray.rayZ, segments.data(), segmentCount);
        }
    }
    deep.finishPixel(tls->mThreadIdx);
}

} // namespace moonray::rndr
