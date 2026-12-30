// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Resolved once per shaded surface. Optimized hair is a single BSDF lobe
// that samples a mixture of R, TRT and TT and evaluates all scattering orders.
struct HairScattering
{
    float3 longitudinalVariance, shift;
    float3 tints[3];
    float3 absorption;
    float3 color;
    float ttAzimuthalVariance, ttSaturation, ttAzimuthalRoughness, cuticleLayers;
    float glintRoughness, glintEccentricity, glintSaturation;
    float3 glintNormal;
    uint flags;
};
