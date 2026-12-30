// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray::native {

// Density and light filter grids use separate atlases. Density grids are
// affine and use these spare transform slots for motion and topology.
enum {
    kVolumeMotionX = 13,
    kVolumeMotionY = 14,
    kVolumeTopology = 15,
    kVolumeMotionZ = 16,
};

} // namespace moonray::native
