// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <moonray/rendering/rt/gpu/metal/native/NativeTypes.h>
#include <scene_rdl2/common/math/Vec3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace moonray::rndr {

inline constexpr size_t kNativeMeshTriangleLimit = 262144;

struct NativeEmitterTriangle
{
    using Point = scene_rdl2::math::Vec3f;

    std::array<Point, 3> vertices;

    Point lower() const { return min(vertices[0], min(vertices[1], vertices[2])); }
    Point upper() const { return max(vertices[0], max(vertices[1], vertices[2])); }
    float center(int axis) const { return lower()[axis] * .5f + upper()[axis] * .5f; }
};

template <class Triangle>
inline void
buildEmitterTree(std::vector<Triangle>& triangles, size_t first, size_t end,
                 std::vector<float>& nodes)
{
    using Point = NativeEmitterTriangle::Point;
    Point lower = triangles[first].lower();
    Point upper = triangles[first].upper();
    for (size_t i = first + 1; i < end; ++i) {
        lower = min(lower, triangles[i].lower());
        upper = max(upper, triangles[i].upper());
    }
    const size_t node = nodes.size();
    // Pad the bounds by one representable step to keep edge ray tests conservative.
    const float inf = std::numeric_limits<float>::infinity();
    nodes.insert(nodes.end(), {std::nextafter(lower.x, -inf), std::nextafter(lower.y, -inf),
                               std::nextafter(lower.z, -inf), std::nextafter(upper.x, inf),
                               std::nextafter(upper.y, inf), std::nextafter(upper.z, inf), 0.f, 0.f, 0.f});
    if (end - first <= 8) {
        nodes[node + 7] = float(first);
        nodes[node + 8] = float(end - first);
    } else {
        const Point size = upper - lower;
        int axis = size.x > size.y ? 0 : 1;
        if (size.z > size[axis]) axis = 2;
        const size_t middle = first + (end - first) / 2;
        std::nth_element(triangles.begin() + first, triangles.begin() + middle, triangles.begin() + end,
                         [axis](const auto& a, const auto& b) { return a.center(axis) < b.center(axis); });
        buildEmitterTree(triangles, first, middle, nodes);
        buildEmitterTree(triangles, middle, end, nodes);
    }
    nodes[node + 6] = float(nodes.size() / 9);
}

inline const char*
packNativeMeshEmitter(const std::vector<NativeEmitterTriangle::Point>& vertices, bool extended,
                      native::Light& light, std::vector<float>& curves)
{
    std::vector<NativeEmitterTriangle> triangles;
    triangles.reserve(vertices.size() / 3);
    for (size_t i = 0; i < vertices.size(); i += 3) {
        const auto& a = vertices[i];
        const auto& b = vertices[i + 1];
        const auto& c = vertices[i + 2];
        const float area = .5f * length(cross(b - a, c - a));
        if (area == 0.f) continue;
        if (!std::isfinite(area)) return "mesh emitter has unrepresentable area intervals";
        triangles.push_back({{a, b, c}});
    }
    if (triangles.empty()) return "mesh emitter without finite area";

    std::vector<float> nodes;
    if (extended) buildEmitterTree(triangles, 0, triangles.size(), nodes);
    const size_t maxWords = std::numeric_limits<uint32_t>::max() / sizeof(float);
    const size_t words = triangles.size() * 10 + nodes.size();
    if (curves.size() > maxWords || words > maxWords - curves.size())
        return "mesh emitter storage budget";

    float total = 0.f;
    for (const auto& triangle : triangles) {
        const auto& a = triangle.vertices[0];
        const auto u = triangle.vertices[1] - a;
        const auto v = triangle.vertices[2] - a;
        const float next = total + .5f * length(cross(u, v));
        if (!std::isfinite(next) || !(next > total)) return "mesh emitter has unrepresentable area intervals";
        total = next;
    }

    light.meshStart = uint32_t(curves.size());
    light.meshCount = uint32_t(triangles.size());
    light.area = total;
    total = 0.f;
    for (const auto& triangle : triangles) {
        const auto& a = triangle.vertices[0];
        const auto u = triangle.vertices[1] - a;
        const auto v = triangle.vertices[2] - a;
        total += .5f * length(cross(u, v));
        curves.insert(curves.end(), {a.x,a.y,a.z, u.x,u.y,u.z, v.x,v.y,v.z, total});
    }
    if (extended) {
        light.flags |= native::LIGHT_MESH_TREE;
        curves.insert(curves.end(), nodes.begin(), nodes.end());
    }
    return nullptr;
}

} // namespace moonray::rndr
