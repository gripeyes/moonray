// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float3x3 noiseRotation(float3 degrees, int order)
{
    const float3 angles = degrees * kPi / 180.f;
    const float3 c = precise::cos(angles), s = precise::sin(angles);
    const float3 diagonal = (1.f - c) + c;
    const float3x3 x(float3(diagonal.x, 0.f, 0.f), float3(0.f, c.x, s.x), float3(0.f, -s.x, c.x));
    const float3x3 y(float3(c.y, 0.f, -s.y), float3(0.f, diagonal.y, 0.f), float3(s.y, 0.f, c.y));
    const float3x3 z(float3(c.z, s.z, 0.f), float3(-s.z, c.z, 0.f), float3(0.f, 0.f, diagonal.z));
    switch (order) {
    case 0: return z * (y * x); // XYZ
    case 1: return y * (z * x); // XZY
    case 2: return z * (x * y); // YXZ
    case 3: return x * (z * y); // YZX
    case 4: return y * (x * z); // ZXY
    default: return x * (y * z); // ZYX
    }
}

inline float3 evaluateNoiseTransform(const device MapInstruction& op, thread const GraphContext& ctx,
                                     thread const float3* results)
{
    float3 p = ctx.position;
    if (op.lowerInput == NOISE_TEXTURE) p = float3(ctx.st, 0.f);
    if (op.amountInput >= 0) p = results[op.amountInput];
    if ((kExtraFeatures & EXTRA_NOISE_REFERENCE) && op.lowerInput == NOISE_REFERENCE && noiseReferenceMissing(p))
        return p;

    p *= op.noiseTransformDomainInput < 0 ? op.thresholdMax : results[op.noiseTransformDomainInput].x;
    const float3 t = results[op.colorA];
    const float3 s = results[op.noiseScaleInput];
    const float3x3 r = noiseRotation(results[op.colorB], op.upperInput % 6);
    const float3x3 sr(r[0] * s.x, r[1] * s.y, r[2] * s.z);
    const float3x3 rs(s * r[0], s * r[1], s * r[2]);
    switch (op.upperInput / 6) {
    case 0: return sr * p + t; // SRT
    case 1: return sr * p + r * t; // STR
    case 2: return rs * p + t; // RST
    case 3: return rs * p + s * t; // RTS
    case 4: return sr * p + r * (s * t); // TSR
    default: return rs * p + s * (r * t); // TRS
    }
}
