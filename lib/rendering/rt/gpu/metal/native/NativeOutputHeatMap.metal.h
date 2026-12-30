// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray::native {

constant bool kOutputHeatMap = kExtraFeatures & EXTRA_OUTPUT_HEAT_MAP;

inline void
resetNativeHeatMap(const device Frame& frame, device float* layers, uint pixel)
{
    layers[pixel * frame.layerFloats + frame.heatMapOffset - 1] = 0.f;
}

inline void
countNativeHeatMapRay(const device Frame& frame, device float* layers, uint pixel)
{
    // One active path owns each pixel within a wave. Dispatches are ordered.
    layers[pixel * frame.layerFloats + frame.heatMapOffset - 1] += 1.f;
}

} // namespace moonray::native
