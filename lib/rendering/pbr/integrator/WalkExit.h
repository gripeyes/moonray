// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace moonray { namespace pbr {

// Finds where a random walk segment leaves the subsurface object.
//
// When resolving self intersections, surfaces of the object may overlap or be nested. shellDepth counts how
// many of them enclose the walk, so that only the outermost surface is an exit: a point on an inner surface is
// still buried in the object, where no light reaches it. Facing is measured against the surface the walk started
// from, which makes the result independent of the winding of the mesh.
template<class SceneType, class TLS, class Segment, class Hit>
inline bool
intersectSubsurfaceExit(const SceneType& scene, TLS* tls, Segment& ray, Hit& isect,
        int lobeType, bool resolveSelfIntersections, bool startIsEntering, float rayEpsilon, int& shellDepth)
{
    // guard against degenerate geometry
    constexpr int maxCrossings = 64;
    const float tfar = ray.tfar;

    for (int i = 0; i < maxCrossings; ++i) {
        if (!scene.intersectRay(tls, ray, isect, lobeType) || isect.getMaterial() == nullptr) {
            return false;
        }
        if (!resolveSelfIntersections) {
            return true;
        }
        shellDepth += (isect.isEntering() == startIsEntering) ? 1 : -1;
        if (shellDepth <= 0) {
            return true;
        }
        // still inside, continue behind this surface
        ray.tnear = ray.tfar + rayEpsilon;
        ray.tfar = tfar;
        ray.geomID = -1;
    }
    return false;
}

}} // namespace moonray::pbr
