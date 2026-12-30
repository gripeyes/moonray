// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A camera recorder uses metric ray distances and unassociated sample radiance.
// Segment extinction is constant on [begin, end]. The reported transmittance
// includes all earlier media on the camera ray, but excludes hard surfaces.
struct NullVolumeEvents
{
    static constexpr bool enabled = false;
};
