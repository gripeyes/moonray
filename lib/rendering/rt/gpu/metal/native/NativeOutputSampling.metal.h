// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeSurface.h"

namespace moonray {
namespace native {

constant bool kOutputSampleCutoff = kExtraFeatures & EXTRA_OUTPUT_SAMPLE_CUTOFF;

inline bool skipOutputSample(const device Frame& frame, const device Layer& layer, uint sample)
{
    // Match the scalar filter. The caller passes the absolute camera sample index.
    return layer.filter == FILTER_FIRST_SAMPLES && sample >= frame.samplesPerPixel;
}

} // namespace native
} // namespace moonray
