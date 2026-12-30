// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

inline float3 evaluateInstanceObjectMap(const device Frame& frame, thread const Hit* hit,
                                       const device MapInstruction& op, float3 input)
{
    const device float* m = hit ? instanceValue(frame, *hit, op.colorA, 16) : nullptr;
    if (!m) return input;
    float3 value = input.x * float3(m[0], m[1], m[2]) +
                   input.y * float3(m[4], m[5], m[6]) +
                   input.z * float3(m[8], m[9], m[10]);
    if (op.lowerInput == 0) value += float3(m[12], m[13], m[14]);
    return value;
}
