// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool noiseReferenceMissing(float3 position)
{
    // MAP_PRIMVAR returns the positive-infinity fallback for an absent ref_P.
    return as_type<uint>(position.x) == 0x7f800000u;
}

inline float3 noiseReferenceFallback(const device Frame& frame, const device MapInstruction& op)
{
    const int channels = op.flags & MAP_NOISE_RGB ? 3 : 1;
    return noiseTableVector(frame.curves + op.input.texture + NOISE_FIRST_TABLE +
                            channels * kNoiseTableSize * kNoiseEntry);
}
