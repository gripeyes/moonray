// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by NativeSurface.h after shadowTerminator.
inline float3 evalToonDiffuse(const device Frame& frame, thread const Surface& surface,
                              thread const Lobe& lobe, float3 wi, thread float& pdf)
{
    const device ToonData& toon = frame.toonData[lobe.toonIndex - 1];
    const float cosTheta = dot(lobe.normal, wi);
    pdf = max(cosTheta, 1.e-6f) * kInvPi;
    const float3 ramp = evaluateRampSpan(frame.curves + toon.rampOffset, int(toon.rampCount),
                                         (1.f - cosTheta) / toon.inputScale);
    const float norm = toon.version == 1u ? .5f * kInvPi : kInvPi;
    const float fix = shadowTerminator(surface.shadowFix, surface.ng, lobe.normal, wi);
    return saturate(ramp * lobe.color) * lobe.weight * lobe.under * (fix * norm);
}
