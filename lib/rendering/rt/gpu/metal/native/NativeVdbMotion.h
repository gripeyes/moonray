// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kVdbMedium = kExtraFeatures & EXTRA_VDB_MEDIUM;

inline float3 vdbMotion(const device Frame& frame, const device Medium& medium)
{
    const device float* grid = frame.volumeGrids + medium.grid;
    return float3(grid[kVolumeMotionX], grid[kVolumeMotionY], grid[kVolumeMotionZ]);
}

inline bool movingVdb(const device Frame& frame)
{
    for (uint i = 0; i < frame.mediumCount; ++i) {
        const device Medium& medium = frame.media[i];
        if (medium.grid >= 0 && any(vdbMotion(frame, medium) != 0.f)) return true;
    }
    return false;
}

inline float3 vdbRayOrigin(const device Frame& frame, const device Medium& medium, float3 p, float time)
{
    // The CPU interpolates the shutter endpoints of the affine transform.
    // For pure translation this is equivalent to translating the ray back
    // to the open-shutter grid while retaining distances in render space.
    return p - time * vdbMotion(frame, medium);
}
