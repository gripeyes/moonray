// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kMappedNormalDials = (kExtraFeatures & EXTRA_MAPPED_NORMAL_DIALS) != 0;

// The scalar map multiplies the user dial by the mean of the three channels.
inline float normalDial(const device Frame& frame, const device Tile* tiles,
                        const device Slot& slot, thread const GraphContext& ctx, bool mapped, float fallback)
{
    if (!kMappedNormalDials || !mapped) return fallback;
    if (abs(slot.value.x) < kLightEpsilon) return slot.value.x;
    return average(evaluate(frame, tiles, slot, ctx));
}

inline float normalBlendDial(bool mapped, float dial)
{
    if (!kMappedNormalDials || !mapped) return dial;
    return abs(dial) < kLightEpsilon ? 0.f : saturate(dial);
}

inline float mappedNormalBlend(const device Frame& frame, const device Tile* tiles,
                               const device Slot& map, const device Slot& slot, thread const GraphContext& ctx,
                               bool mapped)
{
    return normalBlendDial(mapped, normalDial(frame, tiles, slot, ctx, mapped, map.value.x));
}

inline float normalVarianceScale(const device Material& material, float inputDial)
{
    if (!kMappedNormalDials || !(material.mappedNormalDials & MATERIAL_NORMAL_MAP)) return material.normalVarianceDial;
    return material.normalVarianceDial * inputDial * inputDial;
}
