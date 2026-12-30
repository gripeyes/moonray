// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included inside moonray::native after Slot is defined.
enum : uint {
    kGlitterTableSize = 16384,
    kGlitterStyleTableSize = 10000,
    kGlitterProbabilityCount = 9,
    kGlitterMaxFlakes = 1500
};

struct GlitterData
{
    uint tables;
    int seed, space, layeringMode, debugMode;
    uint deformReference, approximateSecondary;
    float lodQuality, orientationRandomness, flakeRandomness;
    Slot mask, density, jitter;
    Slot frequency[2], size[2], color[2], hsv[3];
    float roughness[2], textureCdf[2];
    int texture[2];
};
