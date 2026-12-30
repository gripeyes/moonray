// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline bool meshBounds(const device float* node, float3 p, float3 wi, float limit)
{
    float first = kLightEpsilon, last = limit;
    for (uint axis = 0; axis < 3; ++axis) {
        const float lower = node[axis];
        const float upper = node[axis + 3];
        if (wi[axis] == 0.f) {
            if (p[axis] < lower || p[axis] > upper) return false;
        } else {
            const float a = (lower - p[axis]) / wi[axis];
            const float b = (upper - p[axis]) / wi[axis];
            first = max(first, min(a, b));
            last = min(last, max(a, b));
        }
    }
    return first <= last;
}

template<bool moving>
inline int meshStride() { return moving ? 25 : 10; }

template<bool moving>
inline float3 emitterVertex(const device float* data, float time)
{
    const float3 open = meshVector(data);
    if (moving) return mix(open, meshVector(data + 10), time);
    return open;
}

template<bool moving>
inline LightSample meshEmission(const device Frame& frame, const device Tile* tiles,
                                const device Light& light, const device float* table, uint index,
                                float3 direction, float distance, float3 normal, float omega, float2 bary)
{
    const float cosine = -dot(normalize(normal), direction);
    if (!(cosine >= 1.e-5f && distance > kLightEpsilon)) return {};
    const device float* row = table + meshStride<moving>() * index;
    const float area = .5f * length(normal);
    const float prob = (row[9] - (index ? row[9 - meshStride<moving>()] : 0.f)) / light.area;
    const float pdf = omega > 0.f ? prob / omega : prob * distance * distance / (area * cosine);
    float3 radiance = float3(light.radiance);
    if (moving && kMapPrograms && light.meshMap < -1) {
        const float2 a(row[19], row[20]), b(row[21], row[22]), c(row[23], row[24]);
        GraphContext ctx = {};
        ctx.st = (1.f - bary.x - bary.y) * a + bary.x * b + bary.y * c;
        radiance *= evaluateMap(frame, tiles, -2 - light.meshMap, ctx);
    }
    return {direction, distance, radiance, pdf};
}

template<bool moving = false>
inline LightSample sampleMesh(const device Frame& frame, const device Tile* tiles, const device Light& light, float3 p, float2 random, float time = 0.f)
{
    const device float* table = frame.curves + light.meshStart;
    const float pick = random.x * light.area;
    uint left = 0, right = light.meshCount - 1;
    while (left < right) {
        const uint mid = (left + right) >> 1;
        if (pick < table[mid * meshStride<moving>() + 9]) right = mid;
        else left = mid + 1;
    }
    const device float* row = table + left * meshStride<moving>();
    const float prior = left ? row[9 - meshStride<moving>()] : 0.f;
    const float t = saturate((pick - prior) / (row[9] - prior));
    const float3 a = emitterVertex<moving>(row, time) - p;
    const float3 u = emitterVertex<moving>(row + 3, time), v = emitterVertex<moving>(row + 6, time);
    const float omega = meshAngle(a, u, v);
    float b, c;
    if (omega > 0.f) {
        pbr::sphericalTriangleSample(a, a + u, a + v, omega, t, random.y, b, c);
    } else {
        const float r = sqrt(t);
        b = r * (1.f - random.y);
        c = r * random.y;
    }
    const float3 segment = a + b * u + c * v;
    const float d = length(segment);
    if (!(d > kLightEpsilon)) return {};
    return meshEmission<moving>(frame, tiles, light, table, left, segment / d, d, cross(u, v), omega, float2(b, c));
}

template<bool moving = false>
inline void hitMeshTriangle(const device Frame& frame, const device Tile* tiles,
                            const device Light& light, const device float* table, uint i,
                            float3 p, float3 wi, thread float& limit, thread LightSample& best, float time = 0.f)
{
    const device float* row = table + i * meshStride<moving>();
    const float3 a = emitterVertex<moving>(row, time) - p;
    const float3 u = emitterVertex<moving>(row + 3, time), v = emitterVertex<moving>(row + 6, time);
    const float3 normal = cross(u, v);
    const float det = dot(normal, wi);
    if (det == 0.f) return;
    const float t = dot(normal, a) / det;
    if (!(t > kLightEpsilon && t < limit)) return;
    const float3 q = cross(a, wi);
    const float b = dot(q, v) / det, c = -dot(q, u) / det;
    if (b < 0.f || c < 0.f || b + c > 1.f) return;
    best = meshEmission<moving>(frame, tiles, light, table, i, wi, t, normal, meshAngle(a, u, v), float2(b, c));
    limit = t;
}

template<bool moving = false>
inline LightSample hitMeshTree(const device Frame& frame, const device Tile* tiles, const device Light& light,
                               float3 p, float3 wi, float limit, float time = 0.f)
{
    const device float* table = frame.curves + light.meshStart;
    const device float* nodes = table + meshStride<moving>() * light.meshCount;
    const uint end = uint(nodes[6]);
    LightSample best = {};
    for (uint i = 0; i < end;) {
        const device float* node = nodes + 9 * i;
        if (!meshBounds(node, p, wi, limit)) {
            i = uint(node[6]);
            continue;
        }
        const uint first = uint(node[7]), count = uint(node[8]);
        for (uint j = first; j < first + count; ++j) {
            hitMeshTriangle<moving>(frame, tiles, light, table, j, p, wi, limit, best, time);
        }
        ++i;
    }
    return best;
}

inline LightSample hitMesh(const device Frame& frame, const device Tile* tiles, const device Light& light, float3 p, float3 wi, float limit)
{
    if ((kExtraFeatures & EXTRA_MESH_LIGHT_TREE) && (light.flags & LIGHT_MESH_TREE))
        return hitMeshTree(frame, tiles, light, p, wi, limit);
    const device float* table = frame.curves + light.meshStart;
    LightSample best = {};
    for (uint i = 0; i < light.meshCount; ++i) {
        hitMeshTriangle(frame, tiles, light, table, i, p, wi, limit, best);
    }
    return best;
}
