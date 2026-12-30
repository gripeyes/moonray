// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline LightSample portalResult(LightSample source, LightSample portal, bool distant)
{
    if (source.pdf <= 0.f || portal.pdf <= 0.f) return {};
    source.radiance *= portal.radiance;
    if (!distant) source.pdf = portal.pdf;
    return source;
}

inline LightSample lightAlong(const device Frame& frame, const device Tile* tiles,
                              const device Light& light, float3 p, float3 direction,
                              float limit, bool camera, float time, float3 n)
{
    if ((kExtraFeatures & EXTRA_PORTAL_LIGHT) && (light.flags & LIGHT_PORTAL)) {
        const device Light& reference = frame.lights[light.portalReference];
        const LightSample portal = componentLightAlong(frame, tiles, light, p, direction, limit, camera, n, time);
        if (portal.pdf <= 0.f) return {};
        const LightSample source = componentLightAlong(frame, tiles, reference, p, direction, limit, camera, n, time);
        return portalResult(source, portal, reference.type == LIGHT_DISTANT);
    }
    return componentLightAlong(frame, tiles, light, p, direction, limit, camera, n, time);
}

inline LightSample sampleLight(const device Frame& frame, const device Tile* tiles,
                               const device Light& light, float3 p, float2 u, float time, float3 n)
{
    if ((kExtraFeatures & EXTRA_PORTAL_LIGHT) && (light.flags & LIGHT_PORTAL)) {
        const device Light& reference = frame.lights[light.portalReference];
        const float3 open = (light.flags & LIGHT_MOVING) ? lightOpenPoint(light, p, time) : p;
        if (dot(open - float3(light.position), float3(light.z)) <= 0.f) return {};

        if (reference.type == LIGHT_DISTANT) {
            const LightSample source = sampleComponentLight(frame, tiles, reference, p, u, time, n);
            if (source.pdf <= 0.f) return {};
            const LightSample portal = componentLightAlong(frame, tiles, light, p, source.direction,
                                                           kInfinity, false, n, time);
            return portalResult(source, portal, true);
        }
        const LightSample portal = sampleComponentLight(frame, tiles, light, p, u, time, n);
        if (portal.pdf <= 0.f) return {};
        const LightSample source = componentLightAlong(frame, tiles, reference, p, portal.direction,
                                                       kInfinity, false, n, time);
        return portalResult(source, portal, false);
    }
    return sampleComponentLight(frame, tiles, light, p, u, time, n);
}

inline float portalFilterDistance(const device Light& light, float3 p, float3 direction, float time)
{
    if (light.flags & LIGHT_MOVING) {
        p = lightOpenPoint(light, p, time);
        direction = shutterRotate(direction, float3(light.rotation), light.motionCos, -time);
    }
    const float3 z(light.z);
    return dot(float3(light.position) - p, z) / dot(direction, z);
}
