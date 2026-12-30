// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>

namespace moonray {
namespace rndr {

// The CPU uses the pixel's total sample count for camera differentials.
template <typename Frame>
void setNativeSampleDifferentials(Frame& frame, unsigned sampleCount, float textureBlur, float resolution)
{
    const float samples = std::sqrt(float(std::max(1u, sampleCount)));
    const float scale = 1.f + textureBlur * (samples > 1.f ? 2.f : 1.f);
    frame.primaryDifferential = 1.f / std::min(2.f, samples);
    frame.differentialScale = std::max(1.f, scale / resolution);
    frame.textureScale = textureBlur == 0.f ? 1.f : frame.differentialScale;
    frame.primaryTextureScale = textureBlur == 0.f ? 1.f : std::max(1.f, samples * .5f);
}

} // namespace rndr
} // namespace moonray
