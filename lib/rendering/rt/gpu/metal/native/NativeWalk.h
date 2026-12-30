// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Random walk below a surface, as in PathIntegratorSubsurface.cc. A walk takes
// several dispatches, so that long ones do not hold up short ones.

#pragma once

#include "NativeTypes.h"
#include "NativeMath.h"
#include "../../../../shading/bsdf/PrincipalCurvature.h"

namespace moonray {
namespace native {

constant uint kWalkFlights = 4096;              // most flights, as on the CPU
constant uint kWalkFirstFlights = 16;           // in one dispatch, then it doubles

struct WalkMedium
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

inline WalkMedium makeMedium(const device Frame& frame, const device Material& material, float3 color, float3 millimeters)
{
    WalkMedium m;
    const float g = walkAnisotropy(material);
    if (kLegacyWalk && (material.flags & MATERIAL_LEGACY_WALK)) {
        // VolumeSubsurface_init uses the original scene-space Burley fit.
        const float3 a = max(color, .001f);
        const float3 radius = max(.00003f, .3333f * millimeters);
        m.albedo = 1.f - exp(((-3.25172f * a + 1.2166f) * a - 4.75914f) * a);
        m.sigma = 1.f / (radius * (1.9f - a + 3.5f * (a - .8f) * (a - .8f)));
        return m;
    }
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

// Use the same symmetric form and principal frame as Intersection.
inline float4 creaseCap(thread const Hit& hit, float amount)
{
    const float3 u = hit.dpds, v = hit.dpdt;
    const auto k = shading::principalCurvature(dot(u,u), dot(u,v), dot(v,v), dot(u, hit.dnds),
        .5f * (dot(u, hit.dndt) + dot(v, hit.dnds)), dot(v, hit.dndt));
    const float2 radius = 1.f / (1.f + .01f * amount * max(float2(k.first, k.second), 0.f));
    const float3 t = u - dot(hit.n, u) * hit.n;
    const float3 x = length_squared(t) > 1.e-24f ? normalize(t) : basisAround(hit.n).x;
    const float3 y = cross(hit.n, x);
    return float4(radius.x * (k.x * x + (dot(y, v) < 0.f ? -k.y : k.y) * y), radius.y);
}

inline float3 creaseDirection(float3 n, float4 cap, float2 u)
{
    const float phi = 2.f * kPi * u.y;
    const float2 disk = sqrt(1.f - u.x) * float2(cos(phi), sin(phi));
    const float3 y = normalize(cross(n, cap.xyz));
    const float3 xy = cap.xyz * disk.x + y * (cap.w * disk.y);
    return -xy - n * sqrt(max(0.f, 1.f - length_squared(xy)));
}

inline bool walkMember(const device Frame& frame, uint receiver, int candidate)
{
    if (candidate < 0) return false;
    const device Assignment& a = frame.assignments[receiver];
    if (!a.traceSet) return a.root == frame.assignments[candidate].root;
    return (frame.lightLists[a.traceSet - 1 + uint(candidate) / 32] & (1u << (uint(candidate) % 32))) != 0;
}

#include "NativeDiffusion.h"

// Returns true when the path goes on, below the surface or from its way out
template <typename Trace>
inline bool stepWalk(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                     thread const Trace& tracer, device Path& path, device Walk& walk, uint2 coordinates)
{
    const device Material& material = frame.materials[walk.material];
    if (kDiffusion && material.diffusion)
        return diffuseBelow(frame, tiles, records, tracer, path, walk, coordinates);
    const bool overlaps = material.flags & MATERIAL_WALK_OVERLAPS;
    WalkMedium medium = makeMedium(frame, material, float3(walk.color), float3(walk.distance));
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
    const bool legacy = kLegacyWalk && (material.flags & MATERIAL_LEGACY_WALK);
    const uint limit = legacy ? 256u : kWalkFlights;
    const uint end = min(limit, max(2u * walk.count, kWalkFirstFlights));
    float3 zeroSigma = 0.f, v0 = 0.f, norm = 0.f;
    bool biased = legacy && walk.importanceFlight;
    if (legacy) {
        const float3 a = max(float3(walk.color), .001f);
        zeroSigma = -log(a - 1e-6f) / max(.00003f, .3333f * float3(walk.distance));
        const float3 q = 1.f - medium.albedo;
        v0 = 1.f / (sqrt(3.f * q) * (1.f - q * (.4f + q * (12.f/175.f + q * (.016f + q * (166.f/67375.f))))));
        norm = 1.f / log((v0 + 1.f) / (v0 - 1.f));
    }
    for (uint count = walk.count; count < end; ++count) {
        const float sum = throughput.x + throughput.y + throughput.z;
        if (!(sum > 0.f) || !isfinite(sum)) return false;
        const float3 share = throughput / sum;
        Random random = walkRandom(path, coordinates, frame, count);
        const bool first = legacy && count == 0;
        const float phaseWeight = legacy && count > 1 ? .1f : 1.f;
        const float3 prime = legacy ? medium.sigma * (1.f - dot(direction, float3(walk.normal)) / v0) : medium.sigma;
        Hit hit;
        bool out = false;
        int channel = 0;
        float distance = 0.f;
        // CPU renormalizes by the number of accepted first flights. For
        // exchangeable trials, taking the first accepted one has that same
        // conditional expectation, including zero when all attempts fail.
        const uint trials = first && !(path.depths & 0x00ffff00u) ? frame.legacyTrials : 1u;
        for (uint attempt = 0; attempt < trials; ++attempt) {
            if (attempt) {
                random = walkRandom(path, coordinates, frame, 8192u + attempt);
                const float2 trial = random.pair();
                direction = (kFeatures & FEATURE_CURVATURE) && walk.creaseY > 0.f ?
                    creaseDirection(float3(walk.normal), float4(float3(walk.creaseX), walk.creaseY), trial) :
                    -cosineAround(float3(walk.normal), trial);
                shell = 1;
            }
            const float2 u = random.pair();
            channel = u.x < share.x ? 0 : u.x < share.x + share.y ? 1 : 2;
            distance = -log(1.f - u.y) / (biased ? prime[channel] : medium.sigma[channel]);
            float direct = 0.f;
            if (first) {
                const float2 z = random.pair();
                const int c = z.x < share.x ? 0 : z.x < share.x + share.y ? 1 : 2;
                direct = -log(1.f - z.y) / zeroSigma[c];
            }
            float near = 0.f;
            out = false;
            int atDistance = shell;
            for (uint crossing = 0; crossing < 64; ++crossing) {
                if (!findSurface(frame, tracer, records, kDiffuseRay, near, walk.footprint, 0.f,
                                 position, direction, max(distance, direct), hit)) break;
                near = hit.distance + walk.epsilon;
                if (!walkMember(frame, path.shadowReceiver, hit.assignment)) continue;
                if (overlaps) {
                    shell += hit.entering == entered ? 1 : -1;
                    if (hit.distance < distance) atDistance = shell;
                    if (shell > 0) continue;
                }
                out = true;
                break;
            }
            if (!out || !first || hit.distance < direct) {
                if (!out) shell = atDistance;
                break;
            }
            // The zero-scatter law owns direct transmission. A second exit
            // before a real collision is excluded from the legacy average.
            if (attempt + 1 == trials) return false;
        }

        if (out) {
            const float3 left = exp(-(first ? zeroSigma : medium.sigma) * hit.distance);
            const float3 survival = phaseWeight == 1.f ? left : mix(exp(-prime * hit.distance), left, phaseWeight);
            const float chance = dot(share, survival);
            if (!(chance > 0.f)) return false;
            throughput *= left / chance;

            float3 normal = -hit.n;
            if ((material.flags & MATERIAL_WALK_NORMAL_MAP) && (material.flags & MATERIAL_NORMAL_MAP)) {
                hit.n = normal;
                hit.side = -hit.side;
                float unused;
                const float dial = mappedNormalBlend(frame, tiles, material.normal, material.inputNormalDial,
                                                     graphContext(hit), material.mappedNormalDials & MATERIAL_NORMAL_MAP);
                normal = mapNormal(frame, tiles, material.normal, hit, -hit.ng, direction, dial, unused);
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
        if (legacy) {
            const float2 uDir = random.pair();
            const bool backwards = random.pair().x < .9f;
            biased = uDir.x >= phaseWeight;
            float cosine;
            if (biased) {
                const float r = (uDir.x - phaseWeight) / (1.f - phaseWeight);
                cosine = v0[channel] - (v0[channel] + 1.f) * exp(-r / norm[channel]);
            } else {
                cosine = 1.f - 2.f * uDir.x / phaseWeight;
            }
            cosine = clamp(cosine, -1.f, 1.f);
            const float azimuth = 2.f * kPi * uDir.y;
            const float sine = sqrt(max(0.f, 1.f - cosine * cosine));
            direction = basisAround(float3(walk.normal)).toGlobal(float3(sine * cos(azimuth), sine * sin(azimuth), cosine));
            if (!backwards && biased) direction = -direction;
            if (!backwards && !biased) cosine = -cosine;
            // Divide both the isotropic phase and joint proposal by 1/(4 pi).
            const float3 tilted = prime * exp(-prime * distance) * 2.f * norm / (v0 - cosine);
            const float pdf = dot(share, mix(tilted, density, phaseWeight));
            if (!(pdf > 0.f)) return false;
            throughput *= density * medium.albedo / pdf;
            continue;
        }
        const float pdf = dot(share, density);
        if (!(pdf > 0.f)) return false;
        if (interior) {
            throughput *= density / pdf;
            GraphContext collision = {};
            Hit entryHit; // survives density, fiber and color evaluation at this event
            float local;
            if (spatial) {
                if (frame.walkEntry) {
                    const device WalkEntry& entry = *reinterpret_cast<const device WalkEntry*>(&walk + 1);
                    entryHit.time = path.time;
                    if (kFeatures & FEATURE_CURVATURE) {
                        entryHit.dnds = entry.dnds;
                        entryHit.dndt = entry.dndt;
                    }
                    entryHit.mesh = entry.mesh;
                    entryHit.corner = entry.corner;
                    entryHit.weights = entry.weights;
                    entryHit.overrideCount = entry.overrideCount;
                    for (uint j = 0; j < entry.overrideCount; ++j) entryHit.overrides[j] = entry.overrides[j];
                    collision.hit = &entryHit;
                    collision.normal = walk.normal;
                    collision.geometric = entry.ng;
                    collision.dpds = entry.dpds;
                    collision.dpdt = entry.dpdt;
                    collision.wo = entry.wo;
                }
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

    if (legacy && end == limit) return false;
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
    if (legacy) walk.importanceFlight = uint(biased);
    walk.count = end;
    walk.shell = uint(shell);
    return true;
}

} // namespace native
} // namespace moonray
