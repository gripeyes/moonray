// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <scene_rdl2/common/math/Vec2.h>
#include <scene_rdl2/common/math/Vec3.h>
#include <scene_rdl2/scene/rdl2/Layer.h>

namespace moonray {

namespace shading { class Intersection; }

namespace mcrt_common {
    class ThreadLocalState;
    class Ray;
    class RayDifferential;
}

namespace geom {

/// Initialize the geometry properties of an intersection.
/// The ray and resulting intersection are in render space.
void initIntersectionPhase1(shading::Intersection &isect,
                            mcrt_common::ThreadLocalState *tls,
                            const mcrt_common::Ray &ray,
                            const scene_rdl2::rdl2::Layer *pRdlLayer);


/// Initialize the type of path we are on for an intersection
void initIntersectionPhase2(shading::Intersection &isect,
                            mcrt_common::ThreadLocalState *tls,
                            int mirrorDepth,
                            int glossyDepth,
                            int diffuseDepth,
                            bool isSubsurfaceAllowed,
                            const scene_rdl2::math::Vec2f &minRoughness,
                            const scene_rdl2::math::Vec3f &wo);

/// Does the primitive that was hit shade displacement detail that is finer
/// than its mesh ?
bool hasAutobump(const mcrt_common::Ray &hit);

/// Replace the shading normal with the one of the displaced surface, for
/// detail that is finer than the mesh. Call this after
/// Intersection::transferAndComputeDerivatives().
/// @param hit the ray that found the intersection
/// @param ray the ray transferred to the intersection, for its footprint
void applyAutobump(shading::Intersection &isect,
                   mcrt_common::ThreadLocalState *tls,
                   const mcrt_common::Ray &hit,
                   const mcrt_common::RayDifferential &ray,
                   float textureDiffScale);

/// Fully initialize an intersection. The ray and resulting
/// intersection are in render space.
void initIntersectionFull(shading::Intersection &isect,
                          mcrt_common::ThreadLocalState *tls,
                          const mcrt_common::Ray &ray,
                          const scene_rdl2::rdl2::Layer *pRdlLayer,
                          int mirrorDepth,
                          int glossyDepth,
                          int diffuseDepth,
                          bool isSubsurfaceAllowed,
                          const scene_rdl2::math::Vec2f &minRoughness,
                          const scene_rdl2::math::Vec3f &wo);

} // namespace geom
} // namespace moonray

