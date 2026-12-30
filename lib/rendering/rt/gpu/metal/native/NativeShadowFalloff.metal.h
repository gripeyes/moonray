// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray::native {

// PathIntegratorUtil returns fully shadowed colour for an unknown interpolation
// as soon as the light is outside the clear radius.
inline float3 unknownShadowFalloff(const device Light& light, float distance)
{
    return distance <= light.minShadowDistance ? float3(1.f) : float3(light.shadowColor);
}

} // namespace moonray::native
