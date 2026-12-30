// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included after Slot in the shared scene ABI.
enum HairScatteringFlags
{
    HAIR_SCATTER_R = 1u << 0,
    HAIR_SCATTER_TRT = 1u << 1,
    HAIR_SCATTER_TT = 1u << 2,
    HAIR_SCATTER_TRRT = 1u << 3,
    HAIR_INDEPENDENT_TRT = 1u << 4,
    HAIR_INDEPENDENT_TT = 1u << 5,
    HAIR_SCATTER_GLINT = 1u << 6,
    HAIR_SCATTER_SEPARATE = 1u << 7,
    HAIR_SCATTER_RESOLVED_RADIUS = 1u << 8
};

enum HairOrder : uint
{
    HAIR_ORDER_MIXTURE, HAIR_ORDER_R, HAIR_ORDER_TRT, HAIR_ORDER_TT, HAIR_ORDER_TRRT
};

struct HairScatteringSlots
{
    Slot secondaryTint, secondaryShift, secondaryRoughness;
    Slot transmissionTint, transmissionShift, transmissionRoughness;
    Slot transmissionAzimuthalRoughness, transmissionSaturation;
    Slot cuticleThickness;
    Slot glintRoughness, glintMinTwists, glintMaxTwists, glintEccentricity, glintSaturation, glintTag;
    uint flags;
};
