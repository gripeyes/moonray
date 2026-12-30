// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/pbr/light/PortalLight.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>

#include <algorithm>
#include <map>
#include <vector>

namespace moonray::rndr {

inline bool
resolveNativePortals(const std::map<const pbr::Light*, uint32_t>& indices,
                     std::vector<native::Light>& lights)
{
    if (std::none_of(lights.begin(), lights.end(),
                     [](const native::Light& light) { return light.flags & native::LIGHT_PORTAL; })) {
        return true;
    }

    std::map<const scene_rdl2::rdl2::Light*, uint32_t> byObject;
    for (const auto& [light, index] : indices) {
        if (light->isEnv() || light->isDistant()) byObject.emplace(light->getRdlLight(), index);
    }
    for (const auto& [light, index] : indices) {
        if (!(lights[index].flags & native::LIGHT_PORTAL)) continue;
        const auto* portal = static_cast<const pbr::PortalLight*>(light);
        const auto reference = byObject.find(portal->getRefRdlLight());
        if (reference == byObject.end()) return false;
        lights[index].portalReference = reference->second;
    }
    return true;
}

} // namespace moonray::rndr
