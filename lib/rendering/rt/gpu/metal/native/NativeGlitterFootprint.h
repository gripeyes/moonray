// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included inside moonray::native after GraphContext and readPrimvar.
inline void glitterReferencePartials(const device Frame& frame, thread const Hit& hit, uint offset,
                                     thread float3& ds, thread float3& dt)
{
    ds = dt = 0.f;
    const device Mesh& mesh = frame.meshes[hit.mesh];
    const uint stride = mesh.attributeStride;
    if (!stride || instanceValue(frame, hit, offset, 3)) return;

    const float2 b = hit.stEdge1, c = hit.stEdge2;
    const float det = b.x * c.y - b.y * c.x;
    if (abs(det) <= 1.e-20f) return;
    const device float* data = frame.attributes + mesh.firstAttribute + offset +
                               (hit.corner - mesh.firstCorner) * stride;
    float3 points[3];
    for (uint i = 0; i < 3; ++i) {
        const device float* p = data + i * stride;
        points[i] = float3(p[0], p[1], p[2]);
        if (mesh.attributeStep) {
            const device float* q = p + mesh.attributeStep;
            const float3 close(q[0], q[1], q[2]);
            points[i] = select(mix(points[i], close, hit.time), points[i], points[i] == close);
        }
    }
    const float3 ab = points[1] - points[0], ac = points[2] - points[0];
    ds = (ab * c.y - ac * b.y) / det;
    dt = (ac * b.x - ab * c.x) / det;
}

inline bool makeGlitterSurfaceFootprint(const device Frame& frame, const device GlitterData& data,
                                        thread const GraphContext& ctx, float3 smooth,
                                        float density, thread GlitterFootprint& footprint)
{
    if (!ctx.hit || !ctx.hit->polygon) return false;
    const thread Hit& hit = *ctx.hit;
    float3 point, normal, ds, dt;
    if (data.space == 5 && frame.glitterRefP >= 0) {
        point = readPrimvar(frame, hit, frame.glitterRefP, 3);
        if (!all(isfinite(point))) return false;
        glitterReferencePartials(frame, hit, frame.glitterRefP, ds, dt);
        normal = readPrimvar(frame, hit, frame.glitterRefN, 3);
        if (!all(isfinite(normal))) {
            if (length_squared(ds) < kGlitterEpsilon) return false;
            if (length_squared(dt) < kGlitterEpsilon) {
                const float3 s = normalize(ds);
                normal = cross(s, cross(s, normalize(ctx.wo)));
                normal = cross(s, normal);
            } else {
                normal = cross(normalize(ds), normalize(dt));
            }
        }
        if (!hit.entering) normal = -normal;
    } else if (data.space == 4 && frame.meshes[hit.mesh].glitterObjectTransform) {
        const device float* rows = frame.attributes + frame.meshes[hit.mesh].glitterObjectTransform - 1;
        InstanceTransform renderToObject;
        for (uint i = 0; i < 12; ++i) renderToObject.rows[i] = rows[i];
        point = transformPoint(renderToObject, ctx.position);
        normal = transformNormal(renderToObject, smooth);
        ds = transformVector(renderToObject, ctx.dpds);
        dt = transformVector(renderToObject, ctx.dpdt);
    } else {
        return false;
    }
    if (!all(isfinite(normal)) || length_squared(normal) < kGlitterEpsilon) return false;
    footprint = makeGlitterFootprint(point, normal, ds, dt, ctx.signedDx, ctx.signedDy,
                                     density, .25f, data.lodQuality);
    if (data.deformReference && data.space == 5) {
        footprint.deformation = glitterDeformation(ctx.dpds, ctx.dpdt, ds, dt);
    }
    return true;
}
