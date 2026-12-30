// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/geom/prim/BVHUserData.h>
#include <moonray/rendering/geom/prim/NamedPrimitive.h>

#include <cstdint>
#include <vector>

namespace moonray::native {

inline const geom::internal::NamedPrimitive* analyticAttributesSource(intptr_t data)
{
    const auto* user = reinterpret_cast<const geom::internal::BVHUserData*>(data);
    return user ? dynamic_cast<const geom::internal::NamedPrimitive*>(user->mPrimitive) : nullptr;
}

inline bool supportsAnalyticAttributes(const geom::internal::NamedPrimitive* primitive,
                                       const std::vector<int>& keys, bool points)
{
    if (!primitive) return false;
    const auto* attrs = primitive->getAttributes();
    if (!attrs) return true;
    for (int index : keys) {
        const shading::AttributeKey key(index);
        if (!attrs->hasAttribute(key)) continue;
        const auto samples = attrs->getTimeSampleCount(index);
        if (samples < 1 || samples > 2 ||
            (samples > 1 && key.getType() == scene_rdl2::rdl2::TYPE_INT)) return false;
        switch (attrs->getRate(key)) {
        case shading::RATE_CONSTANT:
        case shading::RATE_PART:
        case shading::RATE_UNIFORM:
            break;
        case shading::RATE_VARYING:
        case shading::RATE_VERTEX:
            if (points) break;
            [[fallthrough]];
        default:
            return false;
        }
    }
    return true;
}

} // namespace moonray::native
