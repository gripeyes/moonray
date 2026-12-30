// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace moonray::rndr {

// The motion signature selects the kernel and its saved archives separately
// from the two feature words. Keep all bits of the extra word available.
constexpr const char* nativeStepKernel(uint32_t motion)
{
    constexpr const char* kernels[] = {"nativeStep", "nativeStep_im", "nativeStep_pm", "nativeStep_im_pm"};
    return kernels[motion];
}

constexpr bool sameNativeCameraPipeline(uint32_t oldMotion, uint64_t oldFeatures,
                                         uint32_t motion, uint64_t features)
{
    return oldMotion == motion && (oldFeatures >> 32) == (features >> 32);
}

} // namespace moonray::rndr
