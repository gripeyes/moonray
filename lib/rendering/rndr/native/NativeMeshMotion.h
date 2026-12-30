// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeMeshLights.h"

namespace moonray::rndr {

struct NativeMovingEmitterTriangle
{
    using Point = NativeEmitterTriangle::Point;
    NativeEmitterTriangle open, close;
    Point lower() const { return min(open.lower(), close.lower()); }
    Point upper() const { return max(open.upper(), close.upper()); }
    float center(int axis) const { return lower()[axis] * .5f + upper()[axis] * .5f; }
};

inline const char*
packNativeMovingEmitter(const std::vector<NativeEmitterTriangle::Point>& open,
                        const std::vector<NativeEmitterTriangle::Point>& close,
                        native::Light& light, std::vector<float>& curves)
{
    std::vector<NativeMovingEmitterTriangle> triangles;
    triangles.reserve(open.size() / 3);
    for (size_t i = 0; i < open.size(); i += 3) {
        triangles.push_back({{{open[i], open[i + 1], open[i + 2]}},
                             {{close[i], close[i + 1], close[i + 2]}}});
        for (size_t j = i; j < i + 3; ++j) {
            for (int axis = 0; axis < 3; ++axis) {
                if (!std::isfinite(open[j][axis]) || !std::isfinite(close[j][axis]))
                    return "mesh emitter has unrepresentable area intervals";
            }
        }
    }
    std::vector<float> nodes;
    buildEmitterTree(triangles, 0, triangles.size(), nodes);
    const size_t maxWords = std::numeric_limits<uint32_t>::max() / sizeof(float);
    const size_t words = triangles.size() * 19 + nodes.size();
    if (curves.size() > maxWords || words > maxWords - curves.size())
        return "mesh emitter storage budget";

    const size_t start = curves.size();
    float total = 0.f;
    for (const auto& triangle : triangles) {
        const auto a = triangle.open.vertices[0], b = triangle.close.vertices[0];
        const auto u = triangle.open.vertices[1] - a, v = triangle.open.vertices[2] - a;
        const auto s = triangle.close.vertices[1] - b, t = triangle.close.vertices[2] - b;
        // A fixed proposal gives the hit and sample the same triangle probability
        // at any shutter time. The actual area or solid angle enters the PDF.
        const float openArea = length(cross(u, v));
        const float closeArea = length(cross(s, t));
        const float middleArea = length(cross(.5f * (u + s), .5f * (v + t)));
        const float weight = .5f * std::max({openArea, closeArea, middleArea});
        const float next = total + weight;
        if (!std::isfinite(next) || !(next > total)) {
            curves.resize(start);
            return "mesh emitter has unrepresentable area intervals";
        }
        total = next;
        curves.insert(curves.end(), {a.x,a.y,a.z, u.x,u.y,u.z, v.x,v.y,v.z, total,
                                    b.x,b.y,b.z, s.x,s.y,s.z, t.x,t.y,t.z});
    }
    light.meshStart = uint32_t(start);
    light.meshCount = uint32_t(triangles.size());
    light.area = total;
    light.flags |= native::LIGHT_MESH_TREE | native::LIGHT_DEFORMING_MESH;
    curves.insert(curves.end(), nodes.begin(), nodes.end());
    return nullptr;
}

} // namespace moonray::rndr
