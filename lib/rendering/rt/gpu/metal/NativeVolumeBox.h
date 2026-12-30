// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace moonray {
namespace rt {

struct NativeVolumeBox
{
    float toLocal[12];              // render to box space, three rows of four
    float halfSize[3];
    int assignment;
    uint32_t visibility;            // unshifted RDL2 visibility mask
};

} // namespace rt
} // namespace moonray
