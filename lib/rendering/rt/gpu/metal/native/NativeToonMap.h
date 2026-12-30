// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool toonMapMark(thread const GraphContext& ctx, float threshold, float scale, bool outline)
{
    const float3 dx = ctx.hit->dnds * (ctx.signedDx.x * scale) + ctx.hit->dndt * (ctx.signedDx.y * scale);
    const float3 dy = ctx.hit->dnds * (ctx.signedDy.x * scale) + ctx.hit->dndt * (ctx.signedDy.y * scale);
    const float3 offsets[] = {dx + dy, dx - dy, dx, dy};
    const float3 view = outline ? normalize(ctx.position) : float3(0.f);
    for (uint i = 0; i < 4; ++i) {
        const float3 a = normalize(ctx.normal - offsets[i]);
        const float3 b = normalize(ctx.normal + offsets[i]);
        const float check = outline ? dot(view, a) * dot(view, b) : dot(a, b);
        if (check <= threshold) return true;
    }
    return false;
}

inline float3 toonMapFeature(const device MapInstruction& op, thread const GraphContext& ctx,
                             thread const float3* values)
{
    if (!ctx.hit || !ctx.hit->polygon) return 0.f;
    const int mode = int(op.amount);
    if (mode != 1 && toonMapMark(ctx, values[op.colorA].x, values[op.colorB].x, true)) return 1.f;
    if (mode != 0 && toonMapMark(ctx, cos(values[op.lowerInput].x * (kPi / 180.f)),
                                values[op.upperInput].x, false)) return 2.f;
    return 0.f;
}
