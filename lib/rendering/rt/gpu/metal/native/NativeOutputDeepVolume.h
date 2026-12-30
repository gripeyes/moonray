// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeTypes.h"

namespace moonray::native {

enum : uint { kDeepVolumeEventLimit = 256, kDeepVolumeReplay = 1u << 31 };

enum DeepVolumeEventType : uint { DEEP_VOLUME_SEGMENT, DEEP_VOLUME_SAMPLE };

struct DeepVolumeEvent
{
    uint type;
    float begin, end;
    NativeVec3 value, transmittance;
};

struct DeepVolumeRay
{
    uint events, overflow;
    float rayZ;
    DeepVolumeEvent records[kDeepVolumeEventLimit];
};

#ifdef __METAL_VERSION__
constant bool kDeepVolume = kOutputCryptomatte && kMedia;

struct DeepVolumeRecorder
{
    enum { enabled = true };

    device DeepVolumeRay& ray;
    bool segments;
    float scale;

    void segment(float begin, float end, float3 sigma, float3) thread
    {
        if (segments) append(DEEP_VOLUME_SEGMENT, begin, end, sigma, float3(1.f));
    }

    void sample(float distance, float3 transmittance, float3 radiance) thread
    {
        append(DEEP_VOLUME_SAMPLE, distance, distance, radiance * scale, transmittance);
    }

    void append(uint type, float begin, float end, float3 value, float3 transmittance) thread
    {
        if (ray.events == kDeepVolumeEventLimit) {
            ray.overflow = 1;
            return;
        }
        device DeepVolumeEvent& event = ray.records[ray.events++];
        event.type = type;
        event.begin = begin;
        event.end = end;
        event.value = value;
        event.transmittance = transmittance;
    }
};
#endif

} // namespace moonray::native
