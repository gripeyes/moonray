// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray {
namespace native {

constant bool kOutputDiffuseRoughness = kExtraFeatures & EXTRA_OUTPUT_DIFFUSE_ROUGHNESS;

inline float2 diffuseRoughnessOutput()
{
    // The Lambert and Oren-Nayar property reports unit roughness, including the
    // FlatDiffuse lobe whose profile may use EON, porous diffuse or pigment.
    return float2(1.f);
}

} // namespace native
} // namespace moonray
