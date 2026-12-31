// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// The native Metal renderer. Included by MetalGPUPrograms.metal, because the
// intersection functions there have to be linked into these kernels.
//
// nativeBegin makes one camera path per pixel. nativeStep takes every live path
// to its next surface, adds the light found there and queues what goes on.
// nativePrepare turns the queue length into the size of the next dispatch.

#pragma once

#include "NativeTypes.h"
#include "NativeVolumeGridLayout.h"
#include "NativeMath.h"
#include "NativeSurface.h"
#include "NativeLight.h"
#include "NativeShadowFalloff.metal.h"
#include "NativeOutputSampling.metal.h"
#include "NativeOutputPreview.metal.h"
#include "NativeOutputRoughness.metal.h"
#include "NativeOutputHeatMap.metal.h"

namespace moonray {
namespace native {

#include "NativeUsdNormal.h"

// Ray masks of MoonRay
constant uint kCameraRay = 1u << 0;
constant uint kDiffuseRay = 1u << 2;
constant uint kGlossyRay = 1u << 4;
constant uint kMirrorRay = 1u << 6;

inline GraphContext graphContext(thread const Hit& hit)
{
    return {hit.st, hit.footprint, hit.position, hit.n, hit.ng, hit.dpds, hit.dpdt, hit.wo, &hit, hit.signedDx, hit.signedDy};
}

struct AutobumpInstance
{
    float3x3 localToRender;
    float width;
};

// Mesh::computeAutobumpNormal samples three points on the undisplaced
// triangle. Use the native ray footprint for the fade to tessellated detail.
inline void autobump(const device Frame& frame, const device Tile* tiles,
                     const device HitGroupData* records, const device Assignment& a,
                     thread const AutobumpInstance& instance, thread Hit& hit)
{
    const device Mesh& mesh = frame.meshes[hit.mesh];
    if (!mesh.bumpStart) return;
    const device auto* index = records[hit.mesh].mMeshIndices + (hit.corner - mesh.firstCorner);
    float3 p[3], n[3];
    float2 st[3];
    for (uint j = 0; j < 3; ++j) {
        const device float* v = frame.attributes + (mesh.bumpStart - 1) + 6 * index[j];
        const device float* end = v + mesh.bumpStep;
        p[j] = mix(float3(v[0], v[1], v[2]), float3(end[0], end[1], end[2]), hit.time);
        n[j] = mix(float3(v[3], v[4], v[5]), float3(end[3], end[4], end[5]), hit.time);
        const device Corner& c = frame.corners[hit.corner + j];
        st[j] = float2(c.s, c.t);
        if (mesh.cornerStride) {
            const device Corner& last = frame.corners[hit.corner + mesh.cornerStride + j];
            st[j] = mix(st[j], float2(last.s, last.t), hit.time);
        }
    }
    const float3 e1 = p[1] - p[0], e2 = p[2] - p[0];
    const float size = sqrt(length(cross(e1, e2)));
    const float width = mesh.bumpReference ? instance.width :
        sqrt(hit.footprint.x * hit.footprint.y * length(hit.dpds) * length(hit.dpdt));
    if (!(width < size)) return;
    const float stepSize = max(width, 1.e-4f * size);
    float2 d = min(float2(.5f), stepSize / float2(length(e1), length(e2)));
    d = select(d, -d, hit.weights.x < d);
    const float2 s = st[1] - st[0], t = st[2] - st[0];
    const float det = s.x * t.y - s.y * t.x;
    const float3 smooth = normalize(n[0] * hit.weights.x + n[1] * hit.weights.y + n[2] * hit.weights.z);
    Hit sample = hit;
    sample.dpds = abs(det) > 1.e-20f ? (e1 * t.y - e2 * s.y) / det : basisAround(smooth).x;
    sample.dpdt = abs(det) > 1.e-20f ? (e2 * s.x - e1 * t.x) / det : cross(smooth, sample.dpds);
    sample.footprint = max(abs(d.x * s), abs(d.y * t));
    InstanceTransform worldToRender, renderToWorld;
    if (mesh.bumpReference) {
        // MeshDisplacement evaluates the reference in render space before placement.
        for (uint c = 0; c < 12; ++c) {
            worldToRender.rows[c] = frame.worldToRender[c];
            renderToWorld.rows[c] = frame.cameraToWorld[c];
        }
        sample.dpds = transformVector(worldToRender, sample.dpds);
        sample.dpdt = transformVector(worldToRender, sample.dpdt);
        sample.overrideCount = 0;
        sample.wo = 0.f;
    }
    float3 offset[3];
    for (uint j = 0; j < 3; ++j) {
        const float3 w = hit.weights + (j == 0 ? float3(0.f) : j == 1 ? float3(-d.x, d.x, 0.f) : float3(-d.y, 0.f, d.y));
        sample.weights = w;
        sample.position = p[0] + w.y * e1 + w.z * e2;
        sample.st = st[0] + w.y * s + w.z * t;
        sample.n = normalize(w.x * n[0] + w.y * n[1] + w.z * n[2]);
        if (mesh.bumpReference) {
            sample.position = transformPoint(worldToRender, sample.position);
            sample.n = normalize(transformNormal(worldToRender, sample.n));
        }
        sample.ng = sample.n;
        const GraphContext ctx = graphContext(sample);
        offset[j] = evaluate(frame, tiles, a.displacement, ctx);
        if (mesh.bumpReference) offset[j] = transformVector(renderToWorld, offset[j]);
    }
    const float3 x = e1 - dot(e1, smooth) * smooth + (offset[1] - offset[0]) / d.x;
    const float3 y = e2 - dot(e2, smooth) * smooth + (offset[2] - offset[0]) / d.y;
    float3 bumped = cross(x, y);
    if (mesh.bumpReference) {
        const float3 a = instance.localToRender[0], b = instance.localToRender[1], c = instance.localToRender[2];
        const float3 cof0 = cross(b, c);
        bumped = cof0 * bumped.x + cross(c, a) * bumped.y + cross(a, b) * bumped.z;
        // Cofactors include the determinant sign. Match finishHit before facing the ray.
        if (dot(a, cof0) < 0.f) bumped = -bumped;
        if (!hit.entering) bumped = -bumped;
    } else if (dot(cross(hit.dpds, hit.dpdt) * sign(det), hit.ng) < 0.f) {
        bumped = -bumped;
    }
    bumped = normalize(bumped);
    const float3 result = normalize(mix(hit.n, bumped, min(1.f, 2.f * (1.f - width / size))));
    if (all(isfinite(result))) hit.n = result;
}

inline uint rayMask(uint flags)
{
    const uint mask = flags & PATH_FROM_DIFFUSE ? kDiffuseRay : flags & PATH_FROM_GLOSSY ? kGlossyRay
                    : flags & PATH_FROM_MIRROR ? kMirrorRay : kCameraRay;
    return flags & PATH_TRANSMITTED ? mask << 1 : mask;
}

template <typename Accel, typename Table, typename Intersector, bool moving>
struct Tracer
{
    Accel accel;
    Table table;
    float time;

    typename Intersector::result_type
    trace(metal::raytracing::ray r, uint mask, bool any, thread PerRayData& prd) const
    {
        prd.pointTime = time;
        Intersector query;
        query.assume_geometry_type(geometry_type::curve | geometry_type::triangle | geometry_type::bounding_box);
        if (any && !moving) query.accept_any_intersection(true);
        else query.force_opacity(forced_opacity::non_opaque);
        if constexpr (moving) return query.intersect(r, accel, mask, time, table, prd);
        else return query.intersect(r, accel, mask, table, prd);
    }
};

// Evaluate shutter keys in the same interval as the IAS. The centred
// motion derivative extrapolates the first and last segment at the ends.
inline InstanceTransform instanceAt(const device Frame& frame, uint index, float time)
{
    InstanceTransform m = frame.instances[index];
    if (m.keyCount) {
        const float key = time * float(m.keyCount - 1);
        const uint i = min(uint(max(0.f, key)), m.keyCount - 2);
        const device float* a = frame.attributes + m.motion + 12 * i;
        for (uint c = 0; c < 12; ++c) m.rows[c] = mix(a[c], a[12 + c], key - float(i));
    }
    return m;
}

// Instance overrides, transformed derivatives and sidedness are common to
// both baked triangle corners and the analytic intersection callbacks.
template <typename Found>
inline void finishHit(const device Frame& frame, thread const Found& found, const device HitGroupData& record,
                      float time, float startWidth, float spread, float3 direction,
                      float3 dpds, float3 dpdt, thread Hit& hit,
                      thread AutobumpInstance* bump = nullptr)
{
    float3 localDs, localDt;
    if (bump) {
        bump->localToRender = float3x3(1.f);
        localDs = dpds;
        localDt = dpdt;
        if (length_squared(localDs) == 0.f || length_squared(localDt) == 0.f) {
            const Basis basis = basisAround(normalize(hit.ng));
            localDs = basis.x;
            localDt = basis.y;
        }
    }
    hit.shadowEpsilon = -1.f;
    hit.overrideCount = 0;
    for (int level = int(found.instance_count) - 2; level >= 0; --level) {
        const InstanceTransform m = instanceAt(frame, found.user_instance_id[level], time);
        // CPU getInstanceAttr searches from the innermost instance out.
        if (hit.shadowEpsilon < 0.f) hit.shadowEpsilon = m.shadowEpsilon;
        // Ordinary attribute overrides run from child to parent (geom/prim/Util.cc).
        if (m.firstOverride) hit.overrides[hit.overrideCount++] = m.firstOverride - 1;
        hit.position = transformPoint(m, hit.position);
        hit.ng = transformNormal(m, hit.ng);
        hit.n = normalize(transformNormal(m, hit.n));
        if (kGlitter || (kFeatures & FEATURE_CURVATURE)) {
            hit.dnds = transformNormal(m, hit.dnds);
            hit.dndt = transformNormal(m, hit.dndt);
        }
        dpds = transformVector(m, dpds);
        dpdt = transformVector(m, dpdt);
        if (bump) {
            for (uint c = 0; c < 3; ++c) {
                bump->localToRender[c] = transformVector(m, bump->localToRender[c]);
            }
        }
    }
    hit.ng = normalize(hit.ng);
    hit.dpds = dpds;
    hit.dpdt = dpdt;
    hit.wo = -direction;
    hit.side = dot(cross(hit.n, dpds), dpdt) < 0.f ? -1.f : 1.f;
    hit.entering = dot(hit.ng, direction) < 0.f;
    if (!hit.entering) {
        hit.ng = -hit.ng;
        hit.n = -hit.n;
        hit.side = -hit.side;
    }
    hit.distance = found.distance;
    hit.assignment = record.mAssignmentIds[found.primitive_id];
    const float width = frame.textureScale *
        (startWidth + spread * hit.distance * (startWidth == 0.f ? frame.primaryTextureScale : 1.f));
    hit.footprint = width / sqrt(max(float2(length_squared(dpds), length_squared(dpdt)), 1e-20f));
    if (bump) {
        // Native ray cones supply a render-space width. Measure it along both
        // surface directions in the space of the undisplaced triangle.
        const float scaleS = length(localDs) / length(bump->localToRender * localDs);
        const float scaleT = length(localDt) / length(bump->localToRender * localDt);
        bump->width = width * sqrt(scaleS * scaleT);
    }
}

inline float3 analyticNormal(const device MetalGPUXform& inverse, float3 n)
{
    return normalize(float3(inverse.m[0][0], inverse.m[0][1], inverse.m[0][2]) * n.x +
                     float3(inverse.m[1][0], inverse.m[1][1], inverse.m[1][2]) * n.y +
                     float3(inverse.m[2][0], inverse.m[2][1], inverse.m[2][2]) * n.z);
}

// Match geom/prim/Util.cc computePrimitiveMotion. The CPU state output
// uses the outer instance even when the primitive is nested.
template <typename Found>
inline float3 primitiveMotion(const device Frame& frame, thread const Found& found, float time,
                              float3 position, float3 delta)
{
    if (found.instance_count <= 1) return delta;
    const uint outer = found.user_instance_id[0];
    const InstanceTransform start = instanceAt(frame, outer, time - .01f);
    const InstanceTransform end = instanceAt(frame, outer, time + .01f);
    return (transformPoint(end, position + .01f * delta) -
            transformPoint(start, position - .01f * delta)) / .02f;
}

#include "NativeCurves.h"

template <typename Found>
inline bool describeAnalytic(const device Frame& frame, thread const Found& found, const device HitGroupData* records,
                             thread const PerRayData& prd, float time, float width, float spread,
                             float3 origin, float3 direction, thread Hit& hit)
{
    const uint leaf = found.user_instance_id[found.instance_count - 1];
    if (!prd.hasCustomHit || prd.customLeaf != leaf || prd.customPrimitive != found.primitive_id ||
        prd.customDistance != found.distance || leaf >= frame.hitGroupCount) return false;
    const device auto& record = records[leaf];
    if ((kExtraFeatures & EXTRA_CURVES) && record.mSurface == SURFACE_CURVE)
        return describeCurve(frame, found, record, prd, time, width, spread, origin, direction, hit);
    const float3 p = prd.customNormal;
    float3 ds = 0.f, dt = 0.f;
    hit = {};
    hit.time = time;
    hit.mesh = leaf;
    hit.edgeDistance2 = kInfinity;
    if (record.mSurface == SURFACE_POINTS) {
        const device Mesh& mesh = frame.meshes[leaf];
        hit.corner = mesh.firstCorner + 3 * found.primitive_id;
        hit.ng = normalize(p);
        hit.st = 1.f;
        if (mesh.cornerStride) {
            const device Corner& uv = frame.corners[mesh.firstCorner + found.primitive_id];
            hit.st = float2(uv.s, uv.t);
            if (mesh.cornerStride > 1) {
                const device Corner& end = frame.corners[mesh.firstCorner + found.primitive_id + mesh.cornerStride - 1];
                hit.st = (1.f - time) * hit.st + time * float2(end.s, end.t);
            }
        }
    } else if (record.mSurface == SURFACE_SPHERE) {
        const device auto& sphere = record.u.sphere;
        const float r = sphere.mRadius;
        const float theta = acos(clamp(p.z / r, -1.f, 1.f));
        const float start = acos(clamp(sphere.mZMin / r, -1.f, 1.f));
        const float span = acos(clamp(sphere.mZMax / r, -1.f, 1.f)) - start;
        hit.st = float2(prd.customUV.x / sphere.mPhiMax, (theta - start) / span);
        hit.ng = analyticNormal(sphere.mP2L, p);
        ds = sphere.mL2P.transformVector(float3(-p.y, p.x, 0.f) * sphere.mPhiMax);
        dt = sphere.mL2P.transformVector(float3(p.z * normalize(p.xy), -r * sin(theta)) * span);
        if (kGlitter || (kFeatures & FEATURE_CURVATURE)) {
            hit.dnds = ds / r;
            hit.dndt = dt / r;
        }
    } else if (record.mSurface == SURFACE_BOX) {
        const device auto& box = record.u.box;
        hit.st = prd.customUV;
        hit.ng = analyticNormal(box.mP2L, p);
        ds = box.mL2P.transformVector(p.x != 0.f ? float3(0, box.mHeight, 0) : float3(box.mLength, 0, 0));
        dt = box.mL2P.transformVector(p.z != 0.f ? float3(0, box.mHeight, 0) : float3(0, 0, box.mWidth));
    } else return false;
    if ((kFeatures & FEATURE_OUTPUTS) && frame.motionOutput && frame.geometryMotion && !prd.closestShadow) {
        float3 position, delta = 0.f;
        if (record.mSurface == SURFACE_POINTS) {
            // Points::postIntersect measures the center, using its first two
            // keys even when more are present for curved motion.
            const device auto& points = record.u.points;
            const uint first = found.primitive_id * points.mMotionSamplesCount;
            position = points.mPoints[first].xyz;
            if (points.mMotionSamplesCount > 1) {
                delta = points.mPoints[first + 1].xyz - position;
                position += time * delta;
            }
        } else if (record.mSurface == SURFACE_SPHERE) {
            position = record.u.sphere.mL2P.transformPoint(p);
        } else {
            // Undo the box callback's face projection before applying the
            // primitive transform. Its UV order is yz, xz, xy respectively.
            const device auto& box = record.u.box;
            const float2 uv = hit.st - .5f;
            const float3 q = p.x != 0.f ? float3(.5f * p.x, uv) :
                             p.y != 0.f ? float3(uv.x, .5f * p.y, uv.y) : float3(uv, .5f * p.z);
            position = box.mL2P.transformPoint(q * float3(box.mLength, box.mHeight, box.mWidth));
        }
        hit.motion = primitiveMotion(frame, found, time, position, delta);
    }
    if (record.mIsNormalReversed) hit.ng = -hit.ng;
    hit.n = hit.ng;
    finishHit(frame, found, record, time, width, spread, direction, ds, dt, hit);
    hit.position = origin + found.distance * direction;
    if (record.mSurface == SURFACE_POINTS) hit.footprint = 0.f;
    return true;
}

// What a ray hit, from its raw intersection
template <typename Found>
inline void describe(const device Frame& frame, thread const Found& found, const device HitGroupData* records,
                     float time, float startWidth, float spread, float3 direction, thread Hit& hit,
                     thread AutobumpInstance* bump = nullptr)
{
    const uint leaf = found.user_instance_id[found.instance_count - 1];
    const device HitGroupData& record = records[leaf];
    const device Mesh& mesh = frame.meshes[leaf];
    const uint first = 3 * found.primitive_id;
    const device auto* index = record.mMeshIndices + first;
    const float2 uv = found.triangle_barycentric_coord;
    hit.time = time;
    hit.curveEpsilon = 0.f;
    hit.curveHit = false;
    hit.weights = float3(1.f - uv.x - uv.y, uv.x, uv.y);
    hit.mesh = leaf;
    hit.corner = mesh.firstCorner + first;
    hit.polygon = true;

    const float3 a = meshVertex(record, index[0], time);
    const float3 ab = meshVertex(record, index[1], time) - a, ac = meshVertex(record, index[2], time) - a;
    const device Corner* corners = frame.corners + hit.corner;
    float2 st[3];
    float3 normals[3];
    for (uint c = 0; c < 3; ++c) {
        st[c] = float2(corners[c].s, corners[c].t);
        normals[c] = unpackNormal(corners[c].normal);
        if (mesh.cornerStride) {
            const device Corner& end = corners[c + mesh.cornerStride];
            normals[c] = mix(normals[c], unpackNormal(end.normal), time);
            st[c] = mix(st[c], float2(end.s, end.t), time);
        }
    }
    const float2 sa = st[0], sb = st[1] - sa, sc = st[2] - sa;
    if (kGlitter && frame.glitterRefP >= 0) {
        hit.stEdge1 = sb;
        hit.stEdge2 = sc;
    }

    hit.position = a + uv.x * ab + uv.y * ac;
    hit.edgeDistance2 = kInfinity;
    if ((kFeatures & FEATURE_OUTPUTS) && frame.wire) {
        // GPU quads are [0,1,3], [1,2,3]. Omit the triangulation diagonal.
        const uint count = record.mQuad ? 4u : 3u;
        const device auto* poly = record.mMeshIndices + (record.mQuad ? first - first % 6u : first);
        float3 relative[4];
        for (uint j = 0; j < count; ++j) {
            const uint corner = record.mQuad && j == 2 ? 4 : j == 3 ? 2 : j;
            relative[j] = meshVertex(record, poly[corner], time) - hit.position;
        }
        for (int level = int(found.instance_count) - 2; level >= 0; --level) {
            const auto instance = instanceAt(frame, found.user_instance_id[level], time);
            for (uint j = 0; j < count; ++j) relative[j] = transformVector(instance, relative[j]);
        }
        for (uint j = 0; j < count; ++j) {
            const float3 edge = relative[(j + 1) % count] - relative[j];
            if (length_squared(edge) > 0.f)
                hit.edgeDistance2 = min(hit.edgeDistance2, length_squared(cross(edge, relative[j])) / length_squared(edge));
        }
    }
    hit.motion = 0.f;
    if ((kFeatures & FEATURE_OUTPUTS) && frame.motionOutput && frame.geometryMotion) {
        float3 delta = 0.f;
        if (record.mMeshVertexKeyStride) {
            for (uint i = 0; i < 3; ++i) {
                const uint v = index[i];
                delta += hit.weights[i] * (record.mMeshVertices[v + record.mMeshVertexKeyStride] -
                                           record.mMeshVertices[v]);
            }
        }
        hit.motion = primitiveMotion(frame, found, time, hit.position, delta);
    }
    hit.ng = cross(ab, ac);
    hit.n = normalize(normals[0] * hit.weights.x + normals[1] * uv.x + normals[2] * uv.y);
    hit.st = sa + uv.x * sb + uv.y * sc;

    const float area = sb.x * sc.y - sb.y * sc.x;
    float3 dpds = abs(area) > 1e-20f ? (ab * sc.y - ac * sb.y) / area : float3(0.f);
    float3 dpdt = abs(area) > 1e-20f ? (ac * sb.x - ab * sc.x) / area : float3(0.f);
    if (kGlitter || (kFeatures & FEATURE_CURVATURE)) {
        const float3 a = normals[1] - normals[0], b = normals[2] - normals[0];
        hit.dnds = abs(area) > 1e-20f ? (a * sc.y - b * sb.y) / area : float3(0.f);
        hit.dndt = abs(area) > 1e-20f ? (b * sb.x - a * sc.x) / area : float3(0.f);
    }
    finishHit(frame, found, record, time, startWidth, spread, direction, dpds, dpdt, hit,
              (kFeatures & FEATURE_AUTOBUMP) && mesh.bumpReference ? bump : nullptr);
}

// False when the path has to end: nothing hit, or something this renderer
// does not know, which the host rules out beforehand.
template <typename Trace>
inline bool findSurface(const device Frame& frame, thread const Trace& tracer, const device HitGroupData* records,
                        uint mask, float nearest, float startWidth, float spread,
                        float3 origin, float3 direction, float farthest, thread Hit& hit,
                        thread AutobumpInstance* bump = nullptr)
{
    PerRayData prd = {};
    prd.regular = true;
    prd.mask = mask;
    prd.hitGroupCount = frame.hitGroupCount;
    const auto found = tracer.trace(metal::raytracing::ray(origin, direction, nearest, farthest),
                                    kMetalRegularRayMask, false, prd);
    if (found.type == intersection_type::none || prd.badInstancePath || !found.instance_count) return false;
    if (((kFeatures & FEATURE_ANALYTIC) || (kExtraFeatures & EXTRA_CURVES)) && found.type == intersection_type::bounding_box) {
        return describeAnalytic(frame, found, records, prd, tracer.time, startWidth, spread, origin, direction, hit);
    }
    if (found.type != intersection_type::triangle) return false;
    describe(frame, found, records, tracer.time, startWidth, spread, direction, hit, bump);
    return true;
}

inline uint materialAt(const device Frame& frame, uint root, bool entering)
{
    const device Material& assigned = frame.materials[root];
    return kMaterialSides && assigned.backMaterial ?
        (entering ? assigned.frontMaterial : assigned.backMaterial) - 1 : root;
}

inline float presenceAt(const device Frame& frame, const device Tile* tiles, thread const Hit& hit)
{
    if (hit.assignment < 0 || frame.assignments[hit.assignment].material < 0) return 1.f;
    const uint root = frame.assignments[hit.assignment].material;
    const device Material& material = frame.materials[materialAt(frame, root, hit.entering)];
    if (!kSurfaceExtras || !(material.flags & MATERIAL_PRESENCE)) return 1.f;
    if (kUsdMappedParameters && material.usdMappedOpacityThreshold) {
        return usdMappedPresence(frame, tiles, material, graphContext(hit));
    }
    float presence = saturate(average(evaluate(frame, tiles, material.presence, graphContext(hit))));
    if (kAdjust && material.adjustment) {
        const device Adjustment& a = frame.adjustments[material.adjustment - 1];
        const float amount = saturate(average(evaluate(frame, tiles, a.amount, graphContext(hit))));
        presence = saturate(adjustmentPair(frame, hit, a.presence, float2(presence), amount, false).x);
    }
    return material.presenceThreshold > 0.f ? (presence >= material.presenceThreshold ? 1.f : 0.f) : presence;
}

// The normal of the surface with its normal map, or the smooth one.
// The length tells how much the image pyramid averaged away.
inline float3 mapNormal(const device Frame& frame, const device Tile* tiles, const device Slot& slot,
                        thread const Hit& hit, float3 ng, float3 wo, float dial, thread float& mapLength, bool unbent = false)
{
    mapLength = 1.f;
    if (kMappedNormalDials && dial == 0.f) return hit.n;
    if (!(dot(hit.dpds, hit.dpds) > 0.f)) return hit.n;
    const device Texture& texture = frame.textures[slot.texture];
    float3 map = sampleTexture(frame, tiles, slot.texture, hit.st, hit.footprint);
    if (!(texture.flags & TEXTURE_DECODED)) map = 2.f * map - 1.f;
    mapLength = length(map);
    if (texture.flags & TEXTURE_ORIENT_NORMAL) {
        // Undo the mirror and rotation in tangent space before applying the mesh handedness.
        const float u = texture.scaleX < 0.f ? -map.x : map.x;
        const float v = texture.scaleY < 0.f ? -map.y : map.y;
        map.xy = float2(texture.rotationCos * u + texture.rotationSin * v,
                       -texture.rotationSin * u + texture.rotationCos * v);
    }
    const float3 x = hit.dpds - dot(hit.dpds, hit.n) * hit.n;
    if (!(map.z >= 0.f && dot(map, map) > 0.f && dot(x, x) > 0.f)) return hit.n;
    const float3 tangent = normalize(x);
    const float3 mapped = normalize(map.x * tangent + map.y * hit.side * cross(hit.n, tangent) + map.z * hit.n);
    const float3 bump = normalize(mix(hit.n, mapped, dial));
    return unbent ? bump : adaptNormal(bump, ng, wo);
}

// How much of the light arrives: 0 or 1, or between them behind cutouts
template <typename Trace>
inline float unshadowed(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                        thread const Trace& tracer, float3 origin, thread const LightSample& sample, float nearest,
                        uint receiver, const device Light& light)
{
    if (light.flags & LIGHT_NO_SHADOW) return 1.f;
    PerRayData prd = {};
    prd.mShadowReceiverId = receiver;
    prd.mLightId = light.id;
    nearest = max(nearest, light.shadowStart);
    float farthest = sample.distance * kShadowEnd;
    if (light.shadowEnd > 0.f) farthest = min(farthest, light.shadowEnd);
    if (nearest >= farthest) return 1.f;
    if (!kSurfaceExtras || !frame.maxPresence || !(light.flags & LIGHT_PRESENCE_SHADOWS)) {
        return tracer.trace(metal::raytracing::ray(origin, sample.direction, nearest, farthest),
                            kMetalShadowRayMask, true, prd).type == intersection_type::none ? 1.f : 0.f;
    }
    float passes = 1.f;
    prd.closestShadow = true;
    for (uint i = 0; i <= frame.maxPresence; ++i) {
        // Distances are measured from the original ray origin. Do not
        // let a nearer hit in the previous segment mask the next one.
        prd.hasCustomHit = false;
        prd.ambiguousCustomHit = false;
        const auto found = tracer.trace(metal::raytracing::ray(origin, sample.direction, nearest, farthest),
                                        kMetalShadowRayMask, false, prd);
        if (found.type == intersection_type::none) return passes;
        if (!found.instance_count) return 0.f;
        Hit hit;
        if (((kFeatures & FEATURE_ANALYTIC) || (kExtraFeatures & EXTRA_CURVES)) && found.type == intersection_type::bounding_box) {
            if (!describeAnalytic(frame, found, records, prd, tracer.time, 0.f, 0.f,
                                  origin, sample.direction, hit)) return 0.f;
        } else if (found.type == intersection_type::triangle) {
            describe(frame, found, records, tracer.time, 0.f, 0.f, sample.direction, hit);
            hit.position = origin + found.distance * sample.direction;
        } else return 0.f;
        passes *= 1.f - presenceAt(frame, tiles, hit);
        if (passes < 1e-3f) return 0.f;
        nearest = hit.distance * (1.f + 1e-5f) + 1e-6f;
        if (nearest >= farthest) return passes;
    }
    return 0.f;
}

// What gets past an occluder, by the clear radius and shadow colour
inline float3 shadowScale(const device Light& light, float distance)
{
    if ((kExtraFeatures & EXTRA_SHADOW_FALLOFF) && light.shadowCurve > 3)
        return unknownShadowFalloff(light, distance);
    const float t = light.maxShadowDistance > light.minShadowDistance
        ? saturate((distance - light.minShadowDistance) / (light.maxShadowDistance - light.minShadowDistance))
        : (distance > light.minShadowDistance ? 1.f : 0.f);
    float weight = t;
    switch (light.shadowCurve) {
    case 1: weight = t * t; break;
    case 2: weight = 1.f - (1.f - t) * (1.f - t); break;
    case 3: weight = t * t * (3.f - 2.f * t); break;
    }
    return mix(float3(1.f), float3(light.shadowColor), weight);
}

inline float powerWeight(float a, float b)
{
    const float r = b / a;
    return 1.f / (1.f + r * r);
}

inline float3 clampSample(const device Frame& frame, uint depth, float3 color)
{
    const float largest = maxOf(color);
    if (!isfinite(largest) || !all(isfinite(color))) return 0.f;
    return frame.clampValue > 0.f && depth >= frame.clampDepth && largest > frame.clampValue
        ? color * (frame.clampValue / largest) : color;
}

// Light that arrived, for the layers whose expression describes the way it took. The last column
// of the table is emission, the others are the lights.
inline void addToLightPaths(const device Frame& frame, device float* values, uint state, uint light,
                            float3 value, float3 beforeShadow)
{
    uint mask = frame.lightLists[frame.lightPathTable + state * frame.lightPathRow + LIGHT_PATH_EVENTS + light];
    if (!mask || !all(isfinite(value))) return;
    value /= float(frame.splits);
    beforeShadow /= float(frame.splits);
    for (uint i = 0; mask && i < frame.layerCount; ++i) {
        const device Layer& layer = frame.layers[i];
        if (layer.source != LAYER_LIGHT_PATH || !(mask >> layer.attribute & 1)) continue;
        mask &= ~(1u << layer.attribute);
        const float3 rgb = (frame.unoccludedMask >> layer.attribute & 1u) ? beforeShadow : value;
        if (all(isfinite(rgb))) for (uint c = 0; c < layer.channels; ++c) values[layer.offset + c] += rgb[c];
    }
}

inline uint nextLightPath(const device Frame& frame, uint state, uint event)
{
    return frame.lightLists[frame.lightPathTable + state * frame.lightPathRow + event];
}

// Count a primary light attempt once per matching visibility expression,
// even if several lobes contribute. The film divides visible by attempted.
inline void addVisibility(const device Frame& frame, device float* values, uint mask, float visible, float attempts)
{
    for (uint i = 0; mask && i < frame.layerCount; ++i) {
        const device Layer& layer = frame.layers[i];
        if (layer.source != LAYER_VISIBILITY || !(mask >> layer.attribute & 1u)) continue;
        mask &= ~(1u << layer.attribute);
        values[layer.offset] += visible;
        values[layer.offset + 1] += attempts;
    }
}

inline uint visibilityLayers(const device Frame& frame, thread const Surface& surface, uint state, uint index,
                             const device Light& light)
{
    uint mask = 0;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        if (lobe.pick <= 0.f || (kLobeLightSets && !inLightSet(frame, lobe.lightSet, index))) continue;
        const uint event = lobe.event();
        const uint ray = lobe.diffuse() ? kDiffuseRay : event % 3 == LIGHT_PATH_MIRROR ? kMirrorRay : kGlossyRay;
        if (!(light.visibility & (ray << uint(lobe.transmits())))) continue;
        const uint next = nextLightPath(frame, state, event);
        mask |= frame.lightLists[frame.lightPathTable + next * frame.lightPathRow + LIGHT_PATH_EVENTS + index];
    }
    return mask & frame.visibilityMask;
}

inline float3 shareOf(float3 part, float3 whole)
{
    return select(float3(0.f), part / whole, whole > 0.f);
}

// Light sampling and lobe sampling use the same component density for MIS.
inline float3 evalLinkedSurface(const device Frame& frame, thread const Surface& surface,
                               const device Light& light, uint index, float3 wi, float lightPdf,
                               thread float3* parts)
{
    if (parts) {
        for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) parts[i] = 0.f;
    }
    float3 f = 0.f;
    const bool below = dot(wi, surface.ng) <= 0.f;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        const uint mask = lobe.diffuse() ? kDiffuseRay : !structured(lobe) && lobe.roughness < kLightEpsilon ? kMirrorRay : kGlossyRay;
        if (lobe.pick <= 0.f || !lobe.matchesSide(below) || !(light.visibility & (mask << uint(lobe.transmits()))) ||
            !inLightSet(frame, lobe.lightSet, index)) continue;
        float pdf;
        const float3 value = evalLobe(frame, surface, lobe, wi, pdf) *
            (lobe.diffuse() ? light.diffuseScale : light.specularScale) *
            (light.flags & LIGHT_SAMPLED_ONLY ? 1.f : powerWeight(lightPdf, lobe.pick * pdf));
        if (parts) parts[lobe.event()] += value;
        f += value;
    }
    return f;
}

// Light of one light by way of a surface, which each kind of lobe takes a share of
inline void addToLightPaths(const device Frame& frame, device float* values, const device Path& path,
                            thread const Surface& surface, bool exit, const device Light& light, uint index,
                            float3 wi, float3 value, float3 beforeShadow, float lightPdf, bool linked)
{
    if (!kLightPaths || !path.lightPath) return;
    value *= float3(path.lightPathScale);
    beforeShadow *= float3(path.lightPathScale);
    if (exit) return addToLightPaths(frame, values, path.lightPath, index, value, beforeShadow);
    float3 parts[LIGHT_PATH_STRAIGHT];
    float3 whole;
    if (kLobeLightSets && linked) {
        whole = evalLinkedSurface(frame, surface, light, index, wi, lightPdf, parts);
    } else {
        splitSurface(frame, surface, wi, light.diffuseScale, light.specularScale, light.visibility, parts);
        whole = 0.f;
        for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) whole += parts[i];
    }
    for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) {
        if (maxOf(parts[i]) <= 0.f) continue;
        addToLightPaths(frame, values, nextLightPath(frame, path.lightPath, i), index,
                        value * shareOf(parts[i], whole), beforeShadow * shareOf(parts[i], whole));
    }
}

inline uint cryptomatteId(const device Frame& frame, thread const Hit& hit)
{
    const device Mesh& mesh = frame.meshes[hit.mesh];
    const device float* attribute = frame.attributes + mesh.firstAttribute + frame.cryptomatteAttribute;
    if (mesh.attributeStride) attribute += (hit.corner - mesh.firstCorner) * mesh.attributeStride;
    const device float* overrideId = instanceValue(frame, hit, frame.cryptomatteAttribute, 1);
    return as_type<uint>(overrideId ? overrideId[0] : attribute[0]);
}

inline void addToCryptomatte(const device Frame& frame, device float* values, thread const Hit& hit)
{
    const uint id = cryptomatteId(frame, hit);
    // Without room left the smallest one makes way
    device float* slot = values + frame.cryptomatteOffset;
    device float* smallest = slot;
    for (uint i = 0; i < kCryptomatteIds; ++i, slot += 2) {
        if (slot[1] == 0.f || as_type<uint>(slot[0]) == id) {
            slot[0] = as_type<float>(id);
            slot[1] += 1.f;
            return;
        }
        if (slot[1] < smallest[1]) smallest = slot;
    }
    smallest[0] = as_type<float>(id);
    smallest[1] = 1.f;
}

constant bool kOutputs = kFeatures & FEATURE_OUTPUTS;
constant bool kMaterialAov = kFeatures & FEATURE_MATERIAL_AOV;

// An independent sample stream keeps the beauty sequence invariant when guides
// are toggled. Invalid draws still count, as in MaterialAovs::computeAlbedo.
inline float3 materialOutput(const device Frame& frame, thread const Surface& surface,
                            const device Layer& layer, uint sample, uint seed)
{
    Random rng = {sample, seed ^ 0xab52c479u, 0};
    float3 value = 0.f;
    uint count = 0;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        if (!(layer.attribute & (lobe.hairSpecular() && lobe.hairOrder() == HAIR_ORDER_MIXTURE ? 3u : lobe.transmits() ? 2u : 1u))) continue;
        const bool mirror = !structured(lobe) && lobe.roughness < kLightEpsilon;
        if (!(layer.attribute & (lobe.diffuse() ? 4u : mirror ? 16u : 8u))) continue;
        ++count;
        if (layer.source == LAYER_LOBE_MATTE) return 1.f;
        if (layer.source == LAYER_LOBE_NORMAL) {
            value += lobe.normal;
            continue;
        }
        if (layer.source == LAYER_LOBE_ROUGHNESS) {
            const bool anisotropic = !lobe.transmits() && (lobe.flags & (LOBE_BRUSHED | LOBE_DIRECTIONAL));
            if (lobe.hairSpecular()) value.xy += float2(lobe.roughness, lobe.hairOrder() == HAIR_ORDER_MIXTURE ?
                surface.hairScattering.ttAzimuthalRoughness : lobe.oneMinusAverage);
            else value.xy += kOutputDiffuseRoughness && lobe.diffuse()
                ? diffuseRoughnessOutput() : anisotropic ? sqrt(float2(lobe.alpha, lobe.alphaV)) : float2(lobe.roughness);
            continue;
        }
        if (layer.source == LAYER_LOBE_COLOR) {
            // BsdfLobe::getProperty uses scale and normal-incidence Fresnel.
            // Lambert and velvet instead expose their intrinsic color.
            if (lobe.hairSpecular()) value += lobe.hairOrder() == HAIR_ORDER_MIXTURE ? surface.hairScattering.color : lobe.color;
            else if (lobe.diffuse() || lobe.kind == LOBE_VELVET || lobe.kind == LOBE_SHEEN ||
                lobe.kind == LOBE_FABRIC) value += lobe.color;
            else if (structured(lobe)) value += lobe.weight;
            else value += lobe.weight * (lobe.transmits() ? glassFresnelTransmission(lobe, 1.f)
                                                          : lobeFresnel(lobe, 1.f));
            continue;
        }
        bool trapped = false;
        float3 f = 0.f;
        float pdf = 0.f;
        const float3 wi = sampleLobe(frame, surface, lobe, rng.pair(), trapped, f, pdf);
        if (!(dot(wi, wi) > .5f) || !lobe.matchesSide(dot(wi, surface.ng) <= 0.f)) continue;
        if ((kGlass && lobe.kind == LOBE_CLEAR) || (kPigment && lobe.kind == LOBE_POLISHED_MIRROR)) {
            value += coatedGlass(lobe) ? coatedGlassAlbedo(surface, lobe) : lobeAlbedo(lobe, surface.wo);
            continue;
        }
        if (!trapped && !lobe.hairSpecular()) f = evalLobe(frame, surface, lobe, wi, pdf);
        if (pdf > 0.f && all(isfinite(f / pdf))) value += f / pdf;
    }
    return layer.source != LAYER_LOBE_COLOR && count ? value / float(count) : value;
}

inline float3 cameraLocal(const device Frame& frame, float3 v)
{
    return float3(dot(v, float3(frame.viewX)), dot(v, float3(frame.viewY)), dot(v, float3(frame.viewZ)));
}

inline float3 cameraRender(const device Frame& frame, float3 v)
{
    return v.x * float3(frame.viewX) + v.y * float3(frame.viewY) + v.z * float3(frame.viewZ);
}

inline float3 cameraRotate(const device Frame& frame, float3 v, float t)
{
    return shutterRotate(v, float3(frame.cameraRotation), frame.cameraCos, t);
}

inline float3 cameraPoint(const device Frame& frame, float3 p, float t)
{
    const float3 v = cameraLocal(frame, p - float3(frame.cameraCenter));
    return frame.cameraFlags ? cameraRotate(frame, v, -t) + t * float3(frame.inverseShift) : v;
}

#include "NativeCameras.metal.h"
#include "NativeBakeCamera.metal.h"

inline float2 screenPoint(const device Frame& frame, float3 p, float t)
{
    const float4 v(cameraPoint(frame, p, t), 1.f);
    float3 screen;
    for (uint i = 0; i < 3; ++i) {
        const device float* r = frame.projection + 4 * i;
        float4 row(r[0], r[1], r[2], r[3]);
        if (frame.animatedProjection) {
            const device float* d = frame.projectionDelta + 4 * i;
            row += t * float4(d[0], d[1], d[2], d[3]);
        }
        screen[i] = dot(v, row);
    }
    return screen.xy / screen.z;
}

inline float3 subsurfaceColor(const device Material& material, thread const Scatter& scatter);

// RayDifferential::scaleDifferentials. Camera rays share a lens sample.
inline void primaryDifferential(const device Frame& frame, thread const Hit& hit, float time, bool vertical, float2 raster,
                                thread float3& delta, thread float3& aux)
{
    float3 step = vertical ? float3(frame.up) : float3(frame.right);
    if (frame.animatedProjection)
        step = mix(step, vertical ? float3(frame.closeUp) : float3(frame.closeRight), time);
    float3 forward = -float3(frame.viewZ);
    if (frame.cameraFlags) {
        step = cameraRender(frame, cameraRotate(frame, cameraLocal(frame, step), time));
        forward = cameraRender(frame, cameraRotate(frame, float3(0,0,-1), time));
    }
    const float3 d = -hit.wo;
    delta = 0.f;
    aux = d;
    if (nonProjectiveCamera(frame)) {
        if (frame.cameraProjection == CAMERA_BAKE) bakePrimaryAux(frame, raster, time, vertical, d, delta, aux);
        else aux = angularPrimaryAux(frame, hit, time, vertical, raster);
    } else if (frame.orthographic) delta = frame.primaryDifferential * step;
    else aux = normalize(mix(d, normalize(d + dot(d, forward) * step), frame.primaryDifferential));
}

#include "NativeSignedDifferentials.h"

inline DifferentialHit transferPathDifferentials(const device Frame& frame, thread Hit& hit,
                                                 const device SignedRayDifferentials& signedRay,
                                                 bool camera, float time, uint2 coordinates, uint sample)
{
    SignedRayDifferentials ray;
    if (camera) {
        float3 px, py, dx, dy;
        Random cameraRandom = {sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))), 0};
        const float2 raster = nonProjectiveCamera(frame) ? float2(coordinates) + filterOffset(frame, cameraRandom.pair()) : float2(0.f);
        primaryDifferential(frame, hit, time, false, raster, px, dx);
        primaryDifferential(frame, hit, time, true, raster, py, dy);
        ray = {px, py, dx, dy, 1};
    } else {
        ray = signedRay;
    }
    const DifferentialHit result = transferDifferentials(hit, ray, frame.differentialScale);
    hit.signedDx = result.stx;
    hit.signedDy = result.sty;
    return result;
}

inline float2 primaryUV(const device Frame& frame, thread const Hit& hit, float time, bool vertical, float2 raster)
{
    float3 delta, aux;
    primaryDifferential(frame, hit, time, vertical, raster, delta, aux);
    const float3 d = -hit.wo;
    const float denom = dot(hit.ng, aux);
    if (denom == 0.f) return 0.f;
    const float3 r = delta - d * hit.distance;
    const float3 dp = r - aux * (dot(hit.ng, r) / denom);
    const float3 s = hit.dpds, t = hit.dpdt;
    float2 uv = 0.f;
    if (abs(dot(s,t)) < 1.e-5f) {
        if (min(dot(s,s), dot(t,t)) > 1.e-5f) uv = float2(dot(dp,s), dot(dp,t)) / float2(dot(s,s), dot(t,t));
    } else {
        const float3 normal = abs(hit.ng);
        const uint axis = normal.x > normal.y && normal.x > normal.z ? 0u : normal.y > normal.z ? 1u : 2u;
        const float det = cross(s,t)[axis];
        if (abs(det) > 1.e-5f) uv = float2(cross(dp,t)[axis], cross(s,dp)[axis]) / det;
    }
    return uv * frame.differentialScale;
}

inline float wireCoverage(thread const Hit& hit, float2 dx, float2 dy)
{
    const float3 n = normalize(hit.position);
    const float3 x = hit.dpds * dx.x + hit.dpdt * dx.y;
    const float3 y = hit.dpds * dy.x + hit.dpdt * dy.y;
    const float width2 = .125f * (length_squared(x - n * dot(n,x)) + length_squared(y - n * dot(n,y)));
    return hit.edgeDistance2 < width2 ? 1.f : 0.f;
}

inline void addToLayers(const device Frame& frame, device Pixel& pixel, device float* values,
                        thread const Hit& hit, thread const Surface& surface, const device Material& material,
                        float time, uint sample, uint2 coordinates, uint seed, float volumeZ)
{
    const bool closest = hit.distance < pixel.depth;
    bool haveUV = false;
    float2 dx = 0.f, dy = 0.f;
    for (uint i = 0; i < frame.layerCount; ++i) {
        const device Layer& layer = frame.layers[i];
        if (layer.filter == FILTER_CLOSEST && !closest) continue;
        if (kOutputSampleCutoff && skipOutputSample(frame, layer, sample)) continue;
        if (layer.assignmentMask) {
            const uint assignment = uint(hit.assignment);
            const uint bits = frame.lightLists[layer.assignmentMask - 1 + assignment / 32];
            if (!(bits & (1u << (assignment % 32)))) continue;
        }
        float3 v = 0.f;
        switch (layer.source) {
        case LAYER_POSITION: v = hit.position; break;
        case LAYER_WORLD_POSITION: {
            const device float* r = frame.cameraToWorld;
            const float4 p(hit.position, 1.f);
            v = float3(dot(p, float4(r[0], r[1], r[2], r[3])), dot(p, float4(r[4], r[5], r[6], r[7])),
                       dot(p, float4(r[8], r[9], r[10], r[11])));
            break;
        }
        case LAYER_NG: v = hit.ng; break;
        case LAYER_N: v = hit.n; break;
        case LAYER_ST: v = float3(hit.st, 0.f); break;
        case LAYER_DEPTH: v = min(-cameraPoint(frame, hit.position, time).z, volumeZ); break;
        case LAYER_DPDS: v = hit.dpds; break;
        case LAYER_DPDT: v = hit.dpdt; break;
        case LAYER_DSDX: case LAYER_DSDY: case LAYER_DTDX: case LAYER_DTDY: case LAYER_WIRE:
            if (!haveUV) {
                Random random = {sample, seed, 0};
                const float2 raster = nonProjectiveCamera(frame) ? float2(coordinates) + filterOffset(frame, random.pair()) : float2(0.f);
                dx = primaryUV(frame, hit, time, false, raster);
                dy = primaryUV(frame, hit, time, true, raster);
                haveUV = true;
            }
            v.x = layer.source == LAYER_DSDX ? dx.x : layer.source == LAYER_DSDY ? dy.x :
                  layer.source == LAYER_DTDX ? dx.y : layer.source == LAYER_DTDY ? dy.y : wireCoverage(hit, dx, dy);
            break;
        case LAYER_MOTION: {
            // Match the CPU state AOV's centred difference in screen units per frame.
            const float3 dp = .01f * hit.motion;
            v = float3((screenPoint(frame, hit.position + dp, time + .01f) -
                        screenPoint(frame, hit.position - dp, time - .01f)) / (.02f * frame.shutterDuration), 0.f);
            break;
        }
        case LAYER_EMISSION: v = surface.emission; break;
        case LAYER_SS_MATTE: v = float(surface.scatter.pick > 0.f); break;
        case LAYER_SS_NORMAL: if (surface.scatter.pick > 0.f) v = surface.n; break;
        case LAYER_SS_COLOR:
            if (surface.scatter.pick > 0.f) v = subsurfaceColor(material, surface.scatter);
            break;
        case LAYER_SS_RADIUS:
            if (surface.scatter.pick > 0.f) {
                v = surface.scatter.distance;
                if (material.flags & MATERIAL_LEGACY_WALK) v = max(3e-5f, v * (material.diffusion ? 1.f : .3333f));
            }
            break;
        case LAYER_LOBE_MATTE:
        case LAYER_LOBE_COLOR:
        case LAYER_LOBE_NORMAL:
        case LAYER_LOBE_ROUGHNESS:
        case LAYER_ALBEDO:
            if (kMaterialAov) v = materialOutput(frame, surface, layer, sample, seed);
            break;
        case LAYER_ATTRIBUTE:
            v = readPrimvar(frame, hit, layer.attribute, layer.channels);
            break;
        default: break;
        }
        device float* out = values + layer.offset;
        for (uint c = 0; c < layer.channels; ++c) {
            switch (layer.filter) {
            case FILTER_MIN: out[c] = min(out[c], v[c]); break;
            case FILTER_MAX: out[c] = max(out[c], v[c]); break;
            case FILTER_CLOSEST: out[c] = v[c]; break;
            default: out[c] += v[c]; break;
            }
        }
    }
    if (closest) pixel.depth = hit.distance;
}

// aovSetStateVarsVolumeOnly: nothing but a volume is there
inline void addVolumeDepth(const device Frame& frame, device float* values, uint sample, float volumeZ)
{
    for (uint i = 0; i < frame.layerCount; ++i) {
        const device Layer& layer = frame.layers[i];
        if (layer.source != LAYER_DEPTH || layer.filter == FILTER_CLOSEST) continue;
        if (kOutputSampleCutoff && skipOutputSample(frame, layer, sample)) continue;
        device float* out = values + layer.offset;
        out[0] = layer.filter == FILTER_MIN ? min(out[0], volumeZ) :
                 layer.filter == FILTER_MAX ? max(out[0], volumeZ) : out[0] + volumeZ;
    }
}

inline void finish(const device Frame& frame, const device Path& path, device Pixel& pixel)
{
    const float share = 1.f / frame.splits;
    const float4 value = float4(float3(path.radiance), path.flags & PATH_ALPHA ? 1.f : 0.f) * share;
    const bool odd = (path.sample / frame.splits) & 1;
    for (int i = 0; i < 4; ++i) {
        pixel.sum[i] += value[i];
        if (odd) pixel.odd[i] += value[i];
    }
    pixel.count += share;
}

} // namespace native
} // namespace moonray

#include "NativeWalk.h"
#include "NativeOutputCryptomatte.metal.h"
#include "NativeOutputDeep.metal.h"
#include "NativeMedia.h"
#include "NativeOutputDeepVolume.h"

namespace moonray {
namespace native {

inline float3 subsurfaceColor(const device Material& material, thread const Scatter& scatter)
{
    if (kDiffusion && material.diffusion == 2) return diffusionProfile(true, scatter.color, scatter.distance).albedo;
    return material.flags & MATERIAL_LEGACY_WALK ? max(.001f, scatter.color) : scatter.color;
}

// Returns true when the path goes on
template <typename Trace>
inline bool stepPath(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                     thread const Trace& tracer, device Path& path, device Walk* walk, device Pixel& pixel,
                     device SignedRayDifferentials* signedRay, device float* layers, uint2 coordinates, device DeepVolumeRay* deepVolume)
{
    if ((kExtraFeatures & EXTRA_CAMERA_PROJECTION) && (path.flags & PATH_INVALID_CAMERA)) return false;
    if (kWalk && (path.flags & PATH_WALKING)) return stepWalk(frame, tiles, records, tracer, path, *walk, coordinates);

    const float3 origin(path.origin), direction(path.direction);
    float3 throughput(path.throughput);
    float3 radiance(path.radiance);
    uint4 depths = (uint4(path.depths) >> uint4(0, 8, 16, 24)) & 255u;
    const bool camera = depths.x == 0;
    const uint nonMirror = depths.y + depths.z;
    const uint mask = rayMask(path.flags);
    const bool useMedia = kMedia && !(path.flags & PATH_IGNORE_MEDIA);

    Hit hit;
    hit.curveEpsilon = 0.f;
    DifferentialHit differential{};
    AutobumpInstance bump;
    Surface surface;
    surface.shadowFix = frame.shadowFix;
    const device Assignment* assignment;
    const bool exit = path.flags & PATH_EXIT;
    if (path.flags & PATH_EXIT) {
        // Light leaves here like from white paper
        const device Material& material = frame.materials[walk->material];
        hit.position = origin;
        hit.ng = hit.n = direction;
        hit.distance = 0.f;
        hit.shadowEpsilon = walk->shadowEpsilon;
        hit.assignment = path.shadowReceiver;
        assignment = frame.assignments + hit.assignment;
        surface.position = origin;
        surface.ng = surface.n = surface.wo = direction;
        surface.scatter = {};
        surface.count = 1;
        thread Lobe& lobe = surface.lobes[0];
        lobe = {};
        lobe.kind = LOBE_LAMBERT;
        lobe.normal = direction;
        lobe.color = lobe.weight = 1.f;
        lobe.under = 1.f;
        lobe.pick = lobe.roughness = 1.f;
        if (kLobeLightSets) lobe.lightSet = material.diffuseLightSet;
        if (material.walkExitIor > 1.f) {
            lobe.reflected = 1.f;
            lobe.reflectedRatio = 1.f / material.walkExitIor;
            lobe.spread = material.walkExitRoughness;
        }
        path.flags &= ~uint(PATH_EXIT);
    } else {
        const float3 backward = camera && frame.cameraFlags ?
            cameraRender(frame, cameraRotate(frame, float3(0, 0, 1), path.time)) : float3(frame.viewZ);
        const float farthest = !camera ? kInfinity : nonProjectiveCamera(frame) ? frame.farPlane : frame.orthographic ? frame.farPlane - frame.nearPlane :
                               frame.farPlane / -dot(direction, backward);
        // PathIntegratorSubsurface preserves the parent origin for legacy
        // indirect rays. BSDF-sampled lights still see the exit point.
        const bool legacyBounce = kLegacyWalk && (path.flags & PATH_LEGACY_BOUNCE);
        const float3 indirectOrigin = legacyBounce ? float3(walk->start) : origin;
        // The CPU starts indirect rays farther out at grazing angles, which clears the far side
        // of a round curve. Rays to lights keep the plain offset, so they are traced on their own.
        const bool curveBounce = (kExtraFeatures & EXTRA_CURVES) && !camera && !legacyBounce &&
                                 path.curveStart > path.tMin && !(path.flags & PATH_ONLY_LIGHTS);
        bool found = findSurface(frame, tracer, records, mask, curveBounce ? path.curveStart : path.tMin, path.width, path.spread,
                                 indirectOrigin, direction, farthest, hit, kOutputPreview ? nullptr : &bump);
        if (kOutputPreview) {
            path.radiance = found ? fastPreviewColor(frame, hit, direction) : float3(0.f);
            return false;
        }
        if (kOutputCryptomatte && frame.cryptomatteSettings && camera && found && path.sample % frame.splits == 0) {
            addCryptomatteFragments(frame, tiles, records, tracer, mask, path, farthest, hit, bump, layers);
        }
        if (kGlitter && found) differential = transferPathDifferentials(frame, hit, *signedRay, camera, path.time, coordinates, path.sample / frame.splits);
        // Cutouts are there or not, by chance. Most lights take them for solid.
        float solidUntil = kInfinity;
        for (uint i = 0; found && frame.maxPresence; ++i) {
            const float presence = presenceAt(frame, tiles, hit);
            const uint noise = mixBits(path.sample + mixBits(as_type<uint>(hit.distance) +
                                       mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber)))));
            if (presence >= 1.f || noise * 0x1p-32f < presence) break;
            solidUntil = min(solidUntil, hit.distance);
            if (kLightPaths && path.lightPath) path.lightPath = nextLightPath(frame, path.lightPath, LIGHT_PATH_STRAIGHT);
            const float next = hit.distance * (1.f + 1e-5f) + 1e-6f +
                ((kExtraFeatures & EXTRA_CURVES) && hit.curveHit ? hit.curveEpsilon : 0.f);
            found = i < frame.maxPresence && next < farthest &&
                    findSurface(frame, tracer, records, mask, next, path.width, path.spread,
                                indirectOrigin, direction, farthest, hit, &bump);
            if (kGlitter && found) differential = transferPathDifferentials(frame, hit, *signedRay, camera, path.time, coordinates, path.sample / frame.splits);
        }
        assignment = found && hit.assignment >= 0 ? frame.assignments + hit.assignment : nullptr;

        float3 segmentT = 1.f;
        float volumeZ = kInfinity;
        if (useMedia && frame.mediumCount && !(path.flags & PATH_ONLY_LIGHTS)) {
            float begin = path.tMin, end = found ? hit.distance : farthest;
            Random volumeRng{path.sample, mixBits(coordinates.x + mixBits(coordinates.y +
                             mixBits(frame.frameNumber))), mixBits(depths.x + 0x64ca1u)};
            bool scattered = (path.flags & PATH_VOLUME) != 0, inside = false;
            if (kDeepVolume && deepVolume && camera) {
                const bool firstSplit = path.sample % frame.splits == 0;
                if (firstSplit) {
                    deepVolume->events = 0;
                    deepVolume->overflow = 0;
                    deepVolume->rayZ = direction.z;
                }
                DeepVolumeRecorder recorder{*deepVolume, firstSplit, 1.f / frame.splits};
                if (kMediaOverlap) {
                    radiance += throughput * integrateOverlap(frame, tiles, records, tracer, indirectOrigin,
                        direction, begin, end, mask, path.time, depths.x, nonMirror, volumeRng, segmentT,
                        scattered, recorder);
                } else if ((inside = mediumInterval(frame, frame.media[0], indirectOrigin, direction, mask, begin, end, path.time))) {
                    radiance += throughput * integrateMedium(frame, tiles, records, tracer, frame.media[0],
                        indirectOrigin, direction, begin, end, path.time, depths.x, nonMirror, volumeRng,
                        segmentT, scattered, recorder);
                }
            } else if (kMediaOverlap) {
                radiance += throughput * integrateOverlap(frame, tiles, records, tracer, indirectOrigin, direction,
                    begin, end, mask, path.time, depths.x, nonMirror, volumeRng, segmentT, scattered);
            } else if ((inside = mediumInterval(frame, frame.media[0], indirectOrigin, direction, mask, begin, end, path.time))) {
                radiance += throughput * integrateMedium(frame, tiles, records, tracer, frame.media[0], indirectOrigin,
                    direction, begin, end, path.time, depths.x, nonMirror, volumeRng, segmentT, scattered);
            }
            if (scattered) path.flags |= PATH_VOLUME;
            if (kOutputs && camera && inside && frame.volumeSurface > 0.f && end - begin > frame.volumeSurface) {
                volumeZ = -(begin + frame.volumeSurface) * direction.z;
            }
        }

        // Lights on the way. MoonRay lets them overlap without hiding each other.
        const float limit = found && !legacyBounce && !curveBounce ? hit.distance : kInfinity;
        const device Assignment* from = camera ? nullptr : frame.assignments + path.shadowReceiver;
        const uint lightCount = camera ? frame.lightCount : from->lightCount;
        const float3 lightN = camera ? float3(0.f) : lightSamplingNormal(path.lightNormal);
        for (uint i = 0; i < lightCount; ++i) {
            const uint which = camera ? i : frame.lightLists[from->firstLight + i];
            const device Light& light = frame.lights[which];
            // Depth-limited transmission sees termination lights through blockers.
            // They only participate in the BSDF proposal (PathIntegratorMultiSampler).
            const bool terminal = light.flags & LIGHT_TERMINATOR;
            if (terminal && (camera || !(path.flags & PATH_ONLY_LIGHTS) ||
                             !(path.flags & PATH_TRANSMITTED))) continue;
            if (camera ? !(light.flags & LIGHT_IN_CAMERA)
                       : !(light.visibility & mask) || (!terminal && (light.flags & LIGHT_SAMPLED_ONLY))) continue;
            if (kLobeLightSets && !camera && (!inLightSet(frame, path.lobeLightSet, which) ||
                                             !inParentLightSets(frame, path, which))) continue;
            // The BSDF proposal can reach a light behind the nearest blocker.
            // Only pre-shadow outputs receive that contribution.
            const bool pre = kLightPaths && frame.unoccludedMask && !camera && path.lightPath;
            LightSample s = lightAlong(frame, tiles, light, origin, direction, (pre || terminal) ? kInfinity : limit,
                                       camera, path.time, lightN);
            if (s.pdf <= 0.f || (camera && s.distance < path.tMin)) continue;
            float3 shadow = !terminal && s.distance > limit ? float3(0.f) : float3(1.f);
            float weight = 1.f;
            if (!camera) {
                if (legacyBounce || (curveBounce && !terminal)) {
                    const float arrives = unshadowed(frame, tiles, records, tracer, origin, s, path.tMin,
                                                     path.shadowReceiver, light);
                    if (arrives < 1.f) shadow = mix(shadowScale(light, s.distance), float3(1.f), arrives);
                } else if (!terminal && s.distance > solidUntil && !(light.flags & (LIGHT_PRESENCE_SHADOWS | LIGHT_NO_SHADOW))) {
                    if (!pre) continue;
                    shadow = 0.f;
                }
                if (from->filtered) {
                    // The segment reaching the emitter was sampled at the previous vertex.
                    const uint diffuse = depths.y - uint(bool(path.flags & PATH_FROM_DIFFUSE));
                    const uint specular = depths.z + depths.w - uint(bool(path.flags & (PATH_FROM_GLOSSY | PATH_FROM_MIRROR)));
                    s.radiance *= filterLight(frame, tiles, frame.lightLists[from->firstLight + lightCount + i],
                                              origin, s, diffuse, specular, light, path.time,
                                              Random{path.sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))),
                                                     mixBits(i + depths.x * 1024u + 0xc001u)});
                }
                weight = powerWeight(path.lastPdf, s.pdf * path.lightChoice) *
                         (path.flags & PATH_FROM_DIFFUSE ? light.diffuseScale : light.specularScale);
            } else if (light.flags & LIGHT_OPAQUE_ALPHA) {
                path.flags |= PATH_ALPHA;
            }
            const float3 direct = throughput * s.radiance * weight;
            if (useMedia) shadow *= camera ? segmentT : shadowMedium(frame, origin, s, path.tMin,
                Random{path.sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))),
                       mixBits(which + depths.x * 1024u + 0xc004u)}, depths.x, path.time);
            const float3 value = clampSample(frame, nonMirror, direct * shadow);
            radiance += value;
            if (kLightPaths && path.lightPath) {
                addToLightPaths(frame, layers, path.lightPath, which, value * float3(path.lightPathScale),
                                clampSample(frame, nonMirror, direct) * float3(path.lightPathScale));
            }
        }
        path.radiance = radiance;

        if (kLightPaths && camera && !found && frame.visibilityMask) {
            const uint attempts = max(1u, (frame.lightSamples + frame.splits - 1) / frame.splits);
            addVisibility(frame, layers, frame.visibilityMask, 0.f, float(attempts * frame.lightCount));
        }
        if (useMedia && camera && (!assignment || assignment->material < 0) && !(path.flags & PATH_ALPHA)) {
            const float alpha = (1.f - (segmentT.x + segmentT.y + segmentT.z) / 3.f) / frame.splits;
            pixel.sum[3] += alpha;
            if ((path.sample / frame.splits) & 1) pixel.odd[3] += alpha;
            if (kOutputs && volumeZ < kInfinity && path.sample % frame.splits == 0) {
                addVolumeDepth(frame, layers, path.sample / frame.splits, volumeZ);
            }
        }
        if (!assignment || assignment->material < 0 || (path.flags & PATH_ONLY_LIGHTS)) return false;
        if (useMedia) throughput *= segmentT;
        if (kLobeLightSets) inheritLobeLightSet(path);

        const device Material& assigned = frame.materials[assignment->material];
        const bool sided = kMaterialSides && assigned.backMaterial;
        const device Material& material = frame.materials[materialAt(frame, assignment->material, hit.entering)];
        const uint flags = sided ? (material.flags & ~uint(kSidedUniformFlags)) | assigned.flags : material.flags;
        if ((kFeatures & FEATURE_AUTOBUMP) && assignment->displacement.texture < -1) {
            autobump(frame, tiles, records, *assignment, bump, hit);
        }
        const bool onlyDiffuse = depths.y > 0 && (material.flags & MATERIAL_NO_CAUSTICS);
        const bool walks = (path.flags >> PATH_WALKS_SHIFT) < frame.maxSubsurface;
        fillNativeSurface(surface, frame, tiles, material, hit, direction, path.minRoughness, onlyDiffuse,
                          walks, flags);

        // DwaBase resolveHairParams keeps this control for State::isHifi hits.
        if ((kExtraFeatures & EXTRA_HAIR_DIFFUSE) && nonMirror) surface.hairScattering.ttSaturation = 1.f;
        if (camera) {
            if (kOutputCryptomatte && frame.deepOffset && path.sample % frame.splits == 0) {
                recordDeepSurface(frame, layers, hit, direction.z);
            }
            path.flags |= PATH_ALPHA;
            if (kOutputs && path.sample % frame.splits == 0) {
                addToLayers(frame, pixel, layers, hit, surface, material, path.time, path.sample / frame.splits, coordinates,
                            mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))), volumeZ);
                if ((!kOutputCryptomatte || !frame.cryptomatteSettings) && frame.cryptomatteAttribute >= 0) {
                    addToCryptomatte(frame, layers, hit);
                }
            }
        }
        // DwaBase disperses only the first interface. Condition both MIS
        // strategies on the same channel, after recording full-RGB guides.
        // Leave lobe picks as the broadband proposal. The channel probability
        // cancels in the MIS ratio and is divided out once in the tint.
        if (kGlass && camera && hit.entering && material.abbeNumber > 0.f) {
            Random spectral = {path.sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))), 0x53504543u};
            const float u = spectral.pair().x;
            const int band = u < .35f ? 0 : (u < .70f ? 1 : 2);
            float3 mask = 0.f;
            mask[band] = 1.f / (band == 2 ? .30f : .35f);
            const float eta = material.glassIor;
            const float blue = eta + (eta - 1.f) / (2.f * material.abbeNumber);
            for (uint j = 0; j < surface.count; ++j) {
                thread Lobe& glass = surface.lobes[j];
                if ((glass.kind != LOBE_GLASS && glass.kind != LOBE_CLEAR) || glass.ratio == 1.f) continue;
                glass.ratio = 1.f / (band == 0 ? 2.f * eta - blue : band == 1 ? eta : blue);
                glass.color *= mask;
            }
        }
        const float3 emitted = clampSample(frame, nonMirror, throughput * surface.emission);
        radiance += emitted;
        if (kLightPaths && path.lightPath && maxOf(emitted) > 0.f) {
            addToLightPaths(frame, layers, path.lightPath, frame.lightPathRow - LIGHT_PATH_EVENTS - 1,
                            emitted * float3(path.lightPathScale), emitted * float3(path.lightPathScale));
        }
        path.radiance = radiance;
    }
    if (!surface.count && surface.scatter.pick <= 0.f) return false;

    Random random = {path.sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))),
                     depths.x * 1024u + 8u + (exit ? 512u : 0u)};
    const float nearest = (kExtraFeatures & EXTRA_CURVES) && hit.curveEpsilon > 0.f ? hit.curveEpsilon :
                          1e-5f * max(path.distance + hit.distance, 1.f);

    const float shadowNear = max(nearest, hit.shadowEpsilon);
    // Light samples: a shadow ray to every light at the first surface. Later on all
    // lights are weighed, and one ray goes to a light picked by what it would add.
    const uint lights = assignment->lightCount;
    const uint repeats = camera ? max(1u, (frame.lightSamples + frame.splits - 1) / frame.splits) : 1u;
    const float choice = float(repeats);
    LightSample kept;
    float3 keptValue = 0.f;
    uint keptLight = 0;
    float total = 0.f, reservoir = camera ? 0.f : random.pair().x;
    bool transmits = false, reflects = false, linked = false;
    for (uint i = 0; i < surface.count; ++i) {
        thread const Lobe& lobe = surface.lobes[i];
        const bool through = lobe.transmits();
        if (kLobeLightSets && lobe.pick > 0.f && lobe.lightSet) linked = true;
        transmits = transmits || lobe.spherical() || (through && lobe.kind != LOBE_CLEAR);
        reflects = reflects || !through;
    }
    // Encode once and use exactly the same normal when the BSDF ray reaches a light.
    const uint packedLightN = transmits ? kNoLightNormal : packLightNormal(surface.n);
    const float3 lightN = lightSamplingNormal(packedLightN);
    for (uint k = 0; k < (surface.count ? lights * repeats : 0u); ++k) {
        const uint order = k / repeats;
        const uint which = frame.lightLists[assignment->firstLight + order];
        if (kLobeLightSets && !inParentLightSets(frame, path, which)) continue;
        const device Light& light = frame.lights[which];
        if (light.flags & LIGHT_TERMINATOR) continue;
        const uint visibility = kLightPaths && camera && frame.visibilityMask ?
            visibilityLayers(frame, surface, path.lightPath, which, light) : 0u;
        if (visibility) addVisibility(frame, layers, visibility, 0.f, 1.f);
        LightSample s = sampleLight(frame, tiles, light, hit.position, random.pair(), path.time, lightN);
        if (s.pdf <= 0.f || !(dot(s.direction, hit.ng) > 0.f ? reflects : transmits)) continue;
        float filterVisibility = 1.f;
        if (assignment->filtered) {
            const float3 filter = filterLight(frame, tiles, frame.lightLists[assignment->firstLight + lights + order],
                                      hit.position, s, depths.y, depths.z + depths.w, light, path.time,
                                      Random{path.sample, random.key, mixBits(k + depths.x * 1024u + 0xc002u)});
            s.radiance *= filter;
            if (visibility) filterVisibility = luma(filter);
        }
        const float lightPdf = s.pdf * choice;
        float3 value;
        if (kLobeLightSets && linked) {
            const float3 f = evalLinkedSurface(frame, surface, light, which, s.direction, lightPdf, nullptr);
            value = throughput * f * s.radiance / lightPdf;
        } else {
            float pdf;
            const float3 f = evalSurface(frame, surface, s.direction, light.diffuseScale, light.specularScale,
                                         light.visibility, pdf);
            value = throughput * f * s.radiance *
                ((light.flags & LIGHT_SAMPLED_ONLY ? 1.f : powerWeight(lightPdf, pdf)) / lightPdf);
        }
        if (maxOf(value) <= 0.f) continue;
        value = clampSample(frame, nonMirror, value);
        if (!camera) {
            const float weight = luma(value);
            if (!(weight > 0.f)) continue;
            total += weight;
            const float chance = weight / total;
            if (reservoir < chance) {
                kept = s;
                keptValue = value / weight;
                keptLight = which;
                reservoir /= chance;
            } else {
                reservoir = (reservoir - chance) / max(1.f - chance, 1e-7f);
            }
            continue;
        }
        const float3 beforeShadow = value;
        const float arrives = unshadowed(frame, tiles, records, tracer, hit.position, s, shadowNear, hit.assignment, light);
        if (visibility) addVisibility(frame, layers, visibility, arrives * filterVisibility, 0.f);
        if (arrives < 1.f) value *= mix(shadowScale(light, s.distance), float3(1.f), arrives);
        if (useMedia) value *= shadowMedium(frame, hit.position, s, shadowNear, random, depths.x + 1u, path.time);
        radiance += value;
        addToLightPaths(frame, layers, path, surface, exit, light, which, s.direction, value, beforeShadow, lightPdf, linked);
    }
    if (total > 0.f) {
        const float keep = nonMirror && frame.rouletteThreshold > 0.f ? min(1.f, total / frame.rouletteThreshold) : 1.f;
        if (random.pair().x < keep) {
            const device Light& light = frame.lights[keptLight];
            float3 value = keptValue * (total / keep);
            const float3 beforeShadow = value;
            const float arrives = unshadowed(frame, tiles, records, tracer, hit.position, kept, shadowNear, hit.assignment, light);
            if (arrives < 1.f) value *= mix(shadowScale(light, kept.distance), float3(1.f), arrives);
            if (useMedia) value *= shadowMedium(frame, hit.position, kept, shadowNear, random, depths.x + 1u, path.time);
            radiance += value;
            addToLightPaths(frame, layers, path, surface, exit, light, keptLight, kept.direction,
                            value, beforeShadow, kept.pdf * choice, linked);
        }
    }
    path.radiance = radiance;

    // One lobe takes the path on, or the light goes below the surface
    if (surface.scatter.pick > 0.f) path.flags += 1u << PATH_WALKS_SHIFT;
    float2 pick = random.pair();
    if (surface.scatter.pick > 0.f && pick.x < surface.scatter.pick) {
        const uint child = materialAt(frame, assignment->material, hit.entering);
        const device Material& material = frame.materials[child];
        const WalkMedium medium = makeMedium(frame, material, surface.scatter.color, surface.scatter.distance);
        const float epsilon = kLegacyWalk && (material.flags & MATERIAL_LEGACY_WALK) ? min(nearest, 1e-5f)
            : min(nearest, max(min(1e-3f, .0001f / maxOf(medium.sigma)), 1e-6f * maxOf(abs(hit.position))));
        throughput *= surface.scatter.weight / (surface.scatter.pick * material.walkExitFlux);
        const float3 start = hit.position - epsilon * hit.ng;
        path.origin = start;
        const float2 entrySample = random.pair();
        const float strength = (kFeatures & FEATURE_CURVATURE) && !material.diffusion ?
            average(evaluate(frame, tiles, material.crease, graphContext(hit))) : 0.f;
        if ((kFeatures & FEATURE_CURVATURE) && (material.flags & MATERIAL_LEGACY_WALK)) walk->creaseY = 0.f;
        if (strength > 0.f) {
            const float4 cap = creaseCap(hit, strength);
            path.direction = creaseDirection(hit.n, cap, entrySample);
            if (material.flags & MATERIAL_LEGACY_WALK) {
                walk->creaseX = cap.xyz;
                walk->creaseY = cap.w;
            }
        } else path.direction = -cosineAround(hit.n, entrySample);
        path.throughput = throughput;
        if (kLightPaths && path.lightPath) path.lightPath = nextLightPath(frame, path.lightPath, LIGHT_PATH_BELOW);
        if (kGlitter) signedRay->valid = 0;
        path.flags = (path.flags & ~uint(PATH_WALK_ENTERED)) | PATH_WALKING |
                     (hit.entering ? PATH_WALK_ENTERED : 0u);
        path.distance += hit.distance;
        path.width += path.spread * hit.distance;
        path.shadowReceiver = hit.assignment;
        if (material.flags & MATERIAL_WALK_SPATIAL) {
            if (frame.walkEntry) {
                static_assert(MLI_MAX_LEVELS_COUNT <= 16, "WalkEntry override capacity");
                device WalkEntry& entry = *reinterpret_cast<device WalkEntry*>(walk + 1);
                entry.ng = hit.ng;
                if (kFeatures & FEATURE_CURVATURE) {
                    entry.dnds = hit.dnds;
                    entry.dndt = hit.dndt;
                }
                entry.dpds = hit.dpds;
                entry.dpdt = hit.dpdt;
                entry.wo = hit.wo;
                entry.mesh = hit.mesh;
                entry.corner = hit.corner;
                entry.weights = hit.weights;
                entry.overrideCount = hit.overrideCount;
                for (uint j = 0; j < hit.overrideCount; ++j) entry.overrides[j] = hit.overrides[j];
            }
            walk->entryS = hit.st.x;
            walk->entryT = hit.st.y;
            walk->entryWidthS = hit.footprint.x;
            walk->entryWidthT = hit.footprint.y;
        } else if (material.flags & MATERIAL_WALK_INTERIOR) {
            walk->interiorColor = evaluate(frame, tiles, material.walkColor, graphContext(hit));
            const float rho = average(evaluate(frame, tiles, material.walkDensity, graphContext(hit)));
            walk->density = isfinite(rho) ? saturate(rho) : 0.f;
            if (material.fiberRoughness > 0.f) {
                walk->fiber = walkAxis(frame, tiles, material, *assignment, graphContext(hit));
            }
        }
        walk->color = surface.scatter.color;
        walk->distance = surface.scatter.distance;
        walk->normal = hit.n;
        // Keep the entry child for the entire walk. Boundary membership
        // uses the assignment root independently of this shading index.
        walk->material = child;
        walk->start = kLegacyWalk && (material.flags & MATERIAL_LEGACY_WALK) ? hit.position : start;
        walk->footprint = path.width;
        walk->epsilon = epsilon;
        walk->shadowEpsilon = hit.shadowEpsilon;
        walk->shell = 1;
        walk->count = 0;
        if (kLegacyWalk) walk->importanceFlight = 0;
        return true;
    }
    if (!surface.count) return false;
    pick.x -= surface.scatter.pick;
    uint chosen = 0;
    for (; chosen + 1 < surface.count && pick.x >= surface.lobes[chosen].pick; ++chosen) {
        pick.x -= surface.lobes[chosen].pick;
    }
    thread const Lobe& lobe = surface.lobes[chosen];
    if (lobe.pick <= 0.f) return false;
    bool trapped;
    float3 f;
    float pdf;
    const float3 next = sampleLobe(frame, surface, lobe, random.pair(), trapped, f, pdf);
    if (!(dot(next, next) > .5f) || !lobe.matchesSide(dot(next, hit.ng) <= 0.f)) return false;
    if ((kGlass && lobe.kind == LOBE_CLEAR) || (kPigment && lobe.kind == LOBE_POLISHED_MIRROR)) {
        // No other lobe or light sample can find this direction
        throughput *= (coatedGlass(lobe) ? coatedGlassAlbedo(surface, lobe) : lobeAlbedo(lobe, surface.wo)) / lobe.pick;
        pdf = 1e18f;
    } else {
        if (kLobeLightSets && linked) {
            if (!trapped && !lobe.hairSpecular()) f = evalLobe(frame, surface, lobe, next, pdf);
            pdf *= lobe.pick;
        } else if (trapped || lobe.hairSpecular()) {
            pdf *= lobe.pick;
            if (lobe.hairOrder() != HAIR_ORDER_MIXTURE) {
                for (uint i = 0; i < surface.count; ++i) {
                    thread const Lobe& other = surface.lobes[i];
                    if (i == chosen || other.pick <= 0.f) continue;
                    float otherPdf;
                    f += evalLobe(frame, surface, other, next, otherPdf);
                    pdf += other.pick * otherPdf;
                }
            }
        } else f = evalSurface(frame, surface, next, 1.f, 1.f, ~0u, pdf);
        if (pdf <= 0.f || !all(isfinite(f)) || maxOf(f) <= 0.f) return false;
        throughput *= f / pdf;
    }
    if (kLightPaths && path.lightPath && !exit) {
        // The throughput is that of all lobes. The path stands for one kind of them, by chance.
        uint event = lobe.event();
        float3 parts[LIGHT_PATH_STRAIGHT];
        if (!linked && lobe.kind != LOBE_CLEAR && !trapped && !lobe.hairSpecular() &&
            splitSurface(frame, surface, next, 1.f, 1.f, ~0u, parts)) {
            float weights[LIGHT_PATH_STRAIGHT], sum = 0.f;
            for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) sum += weights[i] = max(luma(parts[i]), 0.f);
            float at = mixBits(path.sample * 251u + depths.x + mixBits(coordinates.x + mixBits(coordinates.y))) *
                       0x1p-32f * sum;
            uint kind = event;
            for (uint i = 0; i < LIGHT_PATH_STRAIGHT; ++i) {
                if (weights[i] <= 0.f) continue;
                kind = i;
                if (at < weights[i]) break;
                at -= weights[i];
            }
            if (weights[kind] > 0.f) {
                event = kind;
                path.lightPathScale = float3(path.lightPathScale) * shareOf(parts[kind], f) * (sum / weights[kind]);
            }
        }
        path.lightPath = nextLightPath(frame, path.lightPath, event);
    }

    const bool mirror = !lobe.diffuse() && !structured(lobe) && lobe.roughness < kLightEpsilon;
    const uint kind = lobe.diffuse() ? 1 : mirror ? 3 : 2;
    const uint limits[4] = {frame.maxDepthOrPreviewMode, frame.maxDiffuse, frame.maxGlossy, frame.maxMirror};
    const bool goesOn = depths.x < limits[0] &&
        (depths[kind] < limits[kind] || (lobe.spherical() && path.hairDepth < frame.maxHair));
    if (lobe.spherical()) ++path.hairDepth;
    depths.x++;
    depths[kind]++;
    if (goesOn && depths.y + depths.z > 0 && frame.rouletteThreshold > 0.f) {
        const float keep = min(1.f, max(.05f, luma(throughput) / max(frame.rouletteThreshold, .05f)));
        if (random.pair().x >= keep) return false;
        throughput /= keep;
    }

    if (kGlitter) scatterDifferentials(frame, hit, lobe, next, differential, *signedRay);
    path.origin = hit.position;
    path.direction = next;
    path.throughput = throughput;
    path.lastPdf = linked && trapped ? 1e18f : pdf;
    if (kLobeLightSets) path.lobeLightSet = lobe.lightSet;
    path.lightChoice = choice;
    path.lightNormal = packedLightN;
    path.depths = depths.x | depths.y << 8 | depths.z << 16 | depths.w << 24;
    path.flags = (path.flags & (PATH_ALPHA | PATH_VOLUME | PATH_IGNORE_MEDIA | (255u << PATH_WALKS_SHIFT))) | (goesOn ? 0u : uint(PATH_ONLY_LIGHTS)) |
                 (lobe.transmits() ? PATH_TRANSMITTED : 0u) |
                 (kind == 1 ? PATH_FROM_DIFFUSE : kind == 2 ? PATH_FROM_GLOSSY : PATH_FROM_MIRROR);
    path.distance += hit.distance;
    path.width += path.spread * hit.distance;
    path.spread = max(path.spread, lobe.diffuse() ? .15f : .25f * lobe.alpha);
    path.minRoughness = max(path.minRoughness, min(1.f, frame.roughnessClamp * lobe.roughness));
    path.shadowReceiver = hit.assignment;
    path.tMin = nearest;
    if (kExtraFeatures & EXTRA_CURVES) {
        const float grazing = abs(dot(hit.ng, next));
        path.curveStart = hit.curveHit && grazing > kLightEpsilon ? nearest / grazing : 0.f;
    }
    if (kLegacyWalk && exit && (frame.materials[walk->material].flags & MATERIAL_LEGACY_WALK)) {
        path.flags |= PATH_LEGACY_BOUNCE;
    }
    return true;
}

} // namespace native
} // namespace moonray

kernel void nativeClear(const device moonray::native::Frame& frame [[buffer(0)]],
                        device moonray::native::Pixel* pixels [[buffer(1)]],
                        device float* layers [[buffer(2)]],
                        uint index [[thread_position_in_grid]])
{
    using namespace moonray::native;
    pixels[index] = {};
    pixels[index].depth = kInfinity;
    device float* values = layers + index * frame.layerFloats;
    for (uint i = 0; i < frame.layerCount; ++i) {
        for (uint c = 0; c < frame.layers[i].channels; ++c) {
            values[frame.layers[i].offset + c] = frame.layers[i].fallback;
        }
    }
    if (frame.cryptomatteAttribute >= 0) {
        const uint end = frame.cryptomatteOffset + (kOutputCryptomatte && frame.cryptomatteSettings
            ? kCryptomatteFragmentBufferFloats : 2 * kCryptomatteIds);
        for (uint i = frame.cryptomatteOffset; i < end; ++i) values[i] = 0.f;
    }
    if (kOutputCryptomatte && frame.deepOffset) values[frame.deepOffset - 1] = -1.f;
}

kernel void nativeBegin(const device moonray::native::Frame& frame [[buffer(0)]],
                        constant moonray::native::Wave& wave [[buffer(1)]],
                        const device uint2* pixelList [[buffer(2)]],
                        device moonray::native::Path* paths [[buffer(3)]],
                        device uint* live [[buffer(4)]],
                        device uint* counts [[buffer(5)]],
                        device float* layers [[buffer(6)]],
                        uint index [[thread_position_in_grid]])
{
    using namespace moonray::native;
    if (index == 0) {
        counts[0] = wave.pixelCount;
        counts[1] = 0;
    }
    const uint slot = wave.firstPixel + index;
    if (kOutputHeatMap && frame.heatMapOffset) resetNativeHeatMap(frame, layers, slot);
    const uint2 pixel(pixelList[slot].x & 0xffffu, pixelList[slot].x >> 16);
    const uint sample = pixelList[slot].y + wave.sample;
    // The camera ray belongs to the sample, so its splits share it
    Random random = {sample, mixBits(pixel.x + mixBits(pixel.y + mixBits(frame.frameNumber))), 0};
    const float2 jitter = random.pair();
    const float2 raster = float2(pixel) + (kOutputCryptomatte && frame.deepOffset &&
                                          (frame.layers[frame.layerCount].filter || (kDeepVolume && frame.deepVolumeEnabled))
        ? deepRaster(frame, layers, slot) : filterOffset(frame, jitter));

    const float2 lens = frame.lensRadius > 0.f ? aperturePoint(frame, random.pair()) * frame.lensRadius : float2(0.f);
    device Path& path = paths[index];
    path = {};
    if (frame.cameraFlags || frame.geometryMotion || frame.lightMotion || frame.animatedProjection ||
        (kVdbMedium && movingVdb(frame))) {
        const float u = random.pair().x, bias = frame.shutterBias;
        path.time = bias == 0.f ? u : bias > 0.f ? pow(u, 1.f / (1.f + bias)) :
                                                  1.f - pow(1.f - u, 1.f / (1.f - bias));
    }
    const float t = path.time;
    const float3 center(frame.cameraCenter), forward = -float3(frame.viewZ);
    float3 origin(frame.eye);
    float3 direction = float3(frame.through) + raster.x * float3(frame.right) + raster.y * float3(frame.up);
    float footprint = frame.pixelAngle;
    if (nonProjectiveCamera(frame)) {
        if (frame.cameraProjection == CAMERA_BAKE) initializeBakeCamera(frame, raster, t, path, origin, direction);
        else initializeAngularCamera(frame, raster, t, path, origin, direction);
    } else {
        if (frame.animatedProjection) {
            const float3 end = float3(frame.closeThrough) + raster.x * float3(frame.closeRight) +
                               raster.y * float3(frame.closeUp);
            direction = mix(direction, end, t);
            footprint = mix(footprint, frame.closePixelAngle, t);
        }
        if (frame.orthographic) {
            origin += direction;
            direction = forward;
            path.width = footprint;
        } else path.spread = footprint;
        if (frame.lensRadius > 0.f) {
            const float3 offset = lens.x * float3(frame.viewX) + lens.y * float3(frame.viewY);
            if (frame.orthographic) {
                const float z = dot(origin - center, forward);
                direction = normalize(forward * frame.focusDistance - offset);
                origin += offset - z * forward + direction * (dot(direction, forward) * z);
            } else {
                const float3 focus = origin + direction * (frame.focusDistance / dot(direction, forward));
                origin += offset;
                direction = focus - origin;
            }
        }
        direction = normalize(direction);
        path.tMin = frame.orthographic ? 0.f : frame.nearPlane / dot(direction, forward);
        if (frame.cameraFlags) {
            origin = center + cameraRender(frame,
                cameraRotate(frame, cameraLocal(frame, origin - center), t) + t * float3(frame.cameraShift));
            direction = cameraRender(frame, cameraRotate(frame, cameraLocal(frame, direction), t));
        }
        // OrthographicCamera transforms its direction as a homogeneous point.
        if (frame.orthographic) direction = normalize(direction + center + cameraRender(frame, t * float3(frame.cameraShift)));
    }
    path.origin = origin;
    path.direction = direction;
    path.throughput = float3(1.f);
    path.lightPathScale = float3(1.f);
    path.lightPath = frame.lightPathStart;
    path.pixel = slot;
    if (kDeepVolume && frame.deepVolumeEnabled && (wave.split & kDeepVolumeReplay)) {
        path.flags |= PATH_IGNORE_MEDIA;
    }
    path.sample = sample * frame.splits + (wave.split & ~kDeepVolumeReplay);
    live[index] = index;
}

// The queue that was filled becomes the next dispatch
kernel void nativePrepare(device uint* counts [[buffer(0)]],
                          device uint* arguments [[buffer(1)]],
                          constant uint& filled [[buffer(2)]],
                          uint index [[thread_position_in_grid]])
{
    // The last argument is set by the CPU to drop a picture that is out of date
    const uint count = *(volatile device uint*)(arguments + 3) ? 0 : counts[filled];
    arguments[0] = (count + 63) / 64;
    arguments[1] = arguments[2] = 1;
    counts[2] = count;
    counts[1 - filled] = 0;
}

#define NATIVE_STEP(suffix, moving, table_type, query_type, ...)                                        \
kernel void nativeStep##suffix(const device moonray::native::Frame& frame [[buffer(0)]],                \
                 acceleration_structure<instancing __VA_ARGS__> accel [[buffer(1)]],                    \
                 table_type table [[buffer(2)]],                                                        \
                 const device void* recordData [[buffer(3)]],                                           \
                 const device moonray::native::Tile* tiles [[buffer(4)]],                               \
                 device moonray::native::Path* paths [[buffer(5)]],                                     \
                 const device uint* live [[buffer(6)]],                                                 \
                 device uint* nextLive [[buffer(7)]],                                                   \
                 device atomic_uint* counts [[buffer(8)]],                                              \
                 constant uint& filling [[buffer(9)]],                                                  \
                 device moonray::native::Pixel* pixels [[buffer(10)]],                                  \
                 device float* layers [[buffer(11)]],                                                   \
                 const device uint2* pixelList [[buffer(12)]],                                          \
                 device moonray::native::Walk* walks [[buffer(13)]],                                    \
                 device moonray::native::SignedRayDifferentials* signedRays [[buffer(14)]],              \
                 device moonray::native::DeepVolumeRay* deepVolume [[buffer(15), function_constant(moonray::native::kDeepVolume)]], \
                 uint index [[thread_position_in_grid]])                                                \
{                                                                                                       \
    using namespace moonray::native;                                                                    \
    if (index >= atomic_load_explicit(counts + 2, memory_order_relaxed)) return;                        \
    const device auto* records = static_cast<const device HitGroupData*>(recordData);                   \
    const uint slot = live[index];                                                                      \
    device Path& path = paths[slot];                                                                    \
    const Tracer<acceleration_structure<instancing __VA_ARGS__>, table_type, query_type, moving>        \
        tracer = {accel, table, path.time};                                                                        \
    device Pixel& pixel = pixels[path.pixel];                                                           \
    if (kOutputHeatMap && frame.heatMapOffset) countNativeHeatMapRay(frame, layers, path.pixel); \
    const uint packed = pixelList[path.pixel].x;                                                        \
    const uint stride = sizeof(Walk) + (kSpatialGraph && frame.walkEntry ? sizeof(WalkEntry) : 0);      \
    device uchar* base = reinterpret_cast<device uchar*>(walks);                                        \
    device Walk* walk = reinterpret_cast<device Walk*>(base + slot * stride);                           \
    if (stepPath(frame, tiles, records, tracer, path, walk, pixel, kGlitter ? signedRays + slot : nullptr, \
                 layers + path.pixel * frame.layerFloats,                                               \
                 uint2(packed & 0xffffu, packed >> 16),                                             \
                 kDeepVolume && frame.deepVolumeEnabled ? deepVolume + slot : nullptr)) {                                              \
        nextLive[atomic_fetch_add_explicit(counts + filling, 1, memory_order_relaxed)] = slot;          \
    } else {                                                                                            \
        finish(frame, path, pixel);                                                                     \
    }                                                                                                   \
}

NATIVE_STEP(, false, ift_type_base, intersector_type_base)
NATIVE_STEP(_im, true, ift_type_im, intersector_type_im, , instance_motion)
NATIVE_STEP(_pm, true, ift_type_pm, intersector_type_pm, , primitive_motion)
NATIVE_STEP(_im_pm, true, ift_type_im_pm, intersector_type_im_pm, , instance_motion, primitive_motion)
