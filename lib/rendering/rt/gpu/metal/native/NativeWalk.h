// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Random walk below a surface, as in PathIntegratorSubsurface.cc. A walk takes
// several dispatches, so that long ones do not hold up short ones.

#pragma once

#include "NativeTypes.h"
#include "NativeMath.h"

namespace moonray {
namespace native {

constant uint kWalkFlights = 4096;              // most flights, as on the CPU
constant uint kWalkFirstFlights = 16;           // in one dispatch, then it doubles

struct Medium
{
    float3 sigma, albedo;
};

inline float walkCubic(float p0, float p1, float p2, float p3, float t)
{
    const float a = p1 - p0, b = p2 - p1, c = p3 - p2;
    return p0 + t * (a + (t - 1.f) * (.5f * (b - a) + (t - 2.f) * (a - 2.f * b + c) / 6.f));
}

inline float walkAlbedo(const device float* table, float color, float g)
{
    if (color <= 0.f) return 0.f;
    if (color >= 1.f) return 1.f;
    const float u = 32.f * sqrt(color), v = clamp(10.f * g + 5.f, 0.f, 13.f);
    const int i = clamp(int(u) - 1, 0, 29), j = clamp(int(v) - 1, 0, 10);
    float q[4];
    for (int k = 0; k < 4; ++k) {
        const device float* p = table + (j + k) * 33 + i;
        q[k] = walkCubic(p[0], p[1], p[2], p[3], u - i);
    }
    const float x = saturate(walkCubic(q[0], q[1], q[2], q[3], v - j));
    return 1.f - x * x;
}

inline float walkAnisotropy(const device Material& material)
{
    return abs(material.walkAnisotropy) <= .001f ? 0.f : clamp(material.walkAnisotropy, -.5f, .8f);
}

inline Medium makeMedium(const device Frame& frame, const device Material& material, float3 color, float3 millimeters)
{
    Medium m;
    const float g = walkAnisotropy(material);
    const bool single = material.flags & MATERIAL_WALK_SINGLE_ALBEDO;
    const float3 a = saturate(color);
    m.albedo = a;
    if (!single) {
        for (int c = 0; c < 3; ++c) m.albedo[c] = walkAlbedo(frame.tables + TABLE_WALK, a[c], g);
    }
    const float3 shape = single ? float3(1.f)
                                : (1.9f - a + 3.5f * (a - .8f) * (a - .8f)) * (1.f - m.albedo * g);
    m.sigma = 1000.f * material.meters / (clamp(millimeters, .0001f, 1e8f) * shape);
    return m;
}

inline float3 walkAxis(const device Frame& frame, const device Tile* tiles,
                       const device Material& material, const device Assignment& assignment,
                       thread const GraphContext& ctx)
{
    const float3 axis = evaluate(frame, tiles, material.fiberDirection, ctx);
    const device float* t = frame.curves + assignment.fiberTransform;
    const float3 v = axis.x * float3(t[0], t[1], t[2]) + axis.y * float3(t[3], t[4], t[5])
                   + axis.z * float3(t[6], t[7], t[8]);
    const float len = length(v);
    return isfinite(len) && len > 1e-12f ? v / len : float3(0.f, 1.f, 0.f);
}

inline Random walkRandom(const device Path& path, uint2 coordinates, const device Frame& frame, uint flight)
{
    const uint depth = path.depths & 255u;
    return {path.sample, mixBits(coordinates.x + mixBits(coordinates.y + mixBits(frame.frameNumber))),
            ((depth + 1u) << 20) + 4u * flight};
}

inline float3 cosineAround(float3 n, float2 u)
{
    const float2 p = toDisk(u);
    return basisAround(n).toGlobal(float3(p, sqrt(max(0.f, 1.f - dot(p, p)))));
}

// Returns true when the path goes on, below the surface or from its way out
template <typename Trace>
inline bool stepWalk(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                     thread const Trace& tracer, device Path& path, device Walk& walk, uint2 coordinates)
{
    const device Material& material = frame.materials[walk.material];
    const bool overlaps = material.flags & MATERIAL_WALK_OVERLAPS;
    Medium medium = makeMedium(frame, material, float3(walk.color), float3(walk.distance));
    const bool interior = material.flags & MATERIAL_WALK_INTERIOR;
    const bool aligned = material.fiberRoughness > 0.f;
    shading::Microflake fibers;
    const bool spatial = kSpatialGraph && (material.flags & MATERIAL_WALK_SPATIAL);
    if (aligned) medium.sigma *= material.fiberExtinction;
    if (interior && !spatial) {
        // Extinction uses the entry colour. Only a real collision sees the
        // interior albedo. A null collision keeps its direction and weight.
        medium.albedo = makeMedium(frame, material, float3(walk.color) * float3(walk.interiorColor),
                                   float3(walk.distance)).albedo;
        if (aligned) {
            shading::microflakeInit(fibers, true, walk.fiber.x, walk.fiber.y, walk.fiber.z,
                                    material.fiberRoughness, 0.f);
        }
    }
    const float g = walkAnisotropy(material);

    float3 position(path.origin), direction(path.direction), throughput(path.throughput);
    const bool entered = path.flags & PATH_WALK_ENTERED;
    int shell = int(walk.shell);
    const uint end = min(kWalkFlights, max(2u * walk.count, kWalkFirstFlights));

    for (uint count = walk.count; count < end; ++count) {
        const float sum = throughput.x + throughput.y + throughput.z;
        if (!(sum > 0.f) || !isfinite(sum)) return false;
        const float3 share = throughput / sum;
        Random random = walkRandom(path, coordinates, frame, count);
        const float2 u = random.pair();
        const int channel = u.x < share.x ? 0 : u.x < share.x + share.y ? 1 : 2;
        const float distance = -log(1.f - u.y) / medium.sigma[channel];

        // The first surface of this material that ends the walk
        Hit hit;
        bool out = false;
        float near = 0.f;
        for (uint crossing = 0; crossing < 64; ++crossing) {
            if (!findSurface(frame, tracer, records, kDiffuseRay, near, walk.footprint, 0.f,
                             position, direction, distance, hit)) break;
            near = hit.distance + walk.epsilon;
            const int found = hit.assignment >= 0 ? frame.assignments[hit.assignment].material : -1;
            if (found != int(walk.material)) continue;
            if (overlaps) {
                shell += hit.entering == entered ? 1 : -1;
                if (shell > 0) continue;
            }
            out = true;
            break;
        }

        if (out) {
            const float3 left = exp(-medium.sigma * hit.distance);
            const float chance = dot(share, left);
            if (!(chance > 0.f)) return false;
            throughput *= left / chance;

            float3 normal = -hit.n;
            if ((material.flags & MATERIAL_WALK_NORMAL_MAP) && (material.flags & MATERIAL_NORMAL_MAP)) {
                hit.n = normal;
                hit.side = -hit.side;
                float unused;
                normal = mapNormal(frame, tiles, material.normal, hit, -hit.ng, direction, unused);
            }
            path.origin = hit.position;
            path.direction = normal;
            path.throughput = throughput;
            path.flags = (path.flags & ~uint(PATH_WALKING | PATH_WALK_ENTERED)) |
                         PATH_EXIT;
            return true;
        }

        position += distance * direction;
        const float3 density = medium.sigma * exp(-medium.sigma * distance);
        const float pdf = dot(share, density);
        if (!(pdf > 0.f)) return false;
        if (interior) {
            throughput *= density / pdf;
            GraphContext collision = {};
            float local;
            if (spatial) {
                collision.position = position;
                collision.st = float2(walk.entryS, walk.entryT);
                collision.footprint = float2(walk.entryWidthS, walk.entryWidthT);
                const float rho = average(evaluate(frame, tiles, material.walkDensity, collision));
                local = isfinite(rho) ? saturate(rho) : 0.f;
                if (aligned) {
                    const float3 v = walkAxis(frame, tiles, material, frame.assignments[path.shadowReceiver], collision);
                    shading::microflakeInit(fibers, true, v.x, v.y, v.z, material.fiberRoughness, 0.f);
                }
            } else {
                local = walk.density;
            }
            if (aligned) local *= shading::microflakeArea(fibers, direction.x, direction.y, direction.z);
            if (random.pair().x >= local) continue;
            if (spatial) {
                const float3 tint = evaluate(frame, tiles, material.walkColor, collision);
                throughput *= makeMedium(frame, material, float3(walk.color) * tint, float3(walk.distance)).albedo;
            } else {
                throughput *= medium.albedo;
            }
            if (aligned) {
                const float2 phase = random.pair();
                float x, y, z;
                shading::microflakeSample(fibers, -direction.x, -direction.y, -direction.z, phase.x, phase.y, x, y, z);
                direction = normalize(float3(x, y, z));
                continue;
            }
        } else {
            throughput *= density * medium.albedo / pdf;
        }

        // The phase function of Henyey and Greenstein
        const float2 v = random.pair();
        float c = 1.f - 2.f * v.x;
        if (g != 0.f) {
            const float t = (1.f - g * g) / (1.f - g + 2.f * g * max(v.x, 1e-6f));
            c = (1.f + g * g - t * t) / (2.f * g);
        }
        const float s = sqrt(max(0.f, 1.f - c * c)), phi = 2.f * kPi * v.y;
        direction = normalize(basisAround(direction).toGlobal(float3(s * cos(phi), s * sin(phi), c)));
    }

    if (end == kWalkFlights) {
        // What is still inside leaves where it came in
        path.origin = walk.start;
        path.direction = walk.normal;
        path.throughput = throughput;
        path.flags = (path.flags & ~uint(PATH_WALKING | PATH_WALK_ENTERED)) |
                     PATH_EXIT;
        return true;
    }
    path.origin = position;
    path.direction = direction;
    path.throughput = throughput;
    walk.count = end;
    walk.shell = uint(shell);
    return true;
}

} // namespace native
} // namespace moonray
