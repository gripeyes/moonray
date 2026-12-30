// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>

namespace moonray::rndr {

inline const char*
nativeFilterLimits(unsigned depth, unsigned live, native::LightFilter& group, const char*& phaseGate)
{
    if (depth >= 512) return "more than 512 nested filter groups";
    if (group.children > 1 && live >= native::kWideFilterRegisters)
        return "too many live light filter results";

    // Retain the renderer refusal until the extended limits pass CPU comparisons.
    if (!phaseGate && depth >= 128) phaseGate = "more than 128 nested filter groups";
    if (group.children > 1 && live >= native::kFilterRegisters) {
        if (!phaseGate) phaseGate = "too many live light filter results";
        group.flags |= native::LIGHTFILTER_WIDE_STACK;
    }
    return nullptr;
}

} // namespace moonray::rndr
