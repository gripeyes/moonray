// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

///
/// @file MeshDisplacement.h
///

#pragma once

#include <moonray/rendering/mcrt_common/ThreadLocalState.h>
#include <moonray/rendering/shading/EvalShader.h>
#include <moonray/rendering/shading/Intersection.h>
#include <moonray/rendering/shading/RootShader.h>
#include <moonray/rendering/shading/State.h>
#include <scene_rdl2/common/math/Mat4.h>
#include <scene_rdl2/scene/rdl2/Displacement.h>
#include <scene_rdl2/scene/rdl2/Layer.h>

namespace moonray {
namespace geom {
namespace internal {

/// A point on the surface before displacement, in the space of the mesh vertices.
struct DisplacementPoint
{
    scene_rdl2::math::Vec3f mP, mN, mdPds, mdPdt;
    scene_rdl2::math::Vec2f mSt, mdSt0, mdSt1;
};

/// Run the displacement shader at a point and return the offset in the space
/// of the mesh vertices. An instanced mesh is kept in local space, so its
/// points go to render space for the shader and the offset comes back.
/// @param world2render null unless the mesh is instanced
/// @param setAttributes fills in the primitive attributes the shader asks for
template <typename SetAttributes>
scene_rdl2::math::Vec3f
evalMeshDisplacement(mcrt_common::ThreadLocalState* tls,
                     const scene_rdl2::rdl2::Displacement* displacement,
                     const scene_rdl2::rdl2::Layer* layer,
                     int assignmentId,
                     DisplacementPoint pt,
                     const scene_rdl2::math::Mat4d* world2render,
                     const scene_rdl2::math::Mat4d* render2world,
                     const SetAttributes& setAttributes)
{
    if (world2render) {
        pt.mP = transformPoint(*world2render, pt.mP);
        pt.mN = normalize(transformNormal(*render2world, pt.mN));
        pt.mdPds = transformVector(*world2render, pt.mdPds);
        pt.mdPdt = transformVector(*world2render, pt.mdPdt);
    }

    const shading::AttributeTable* table = displacement->hasExtension() ?
        displacement->get<shading::RootShader>().getAttributeTable() : nullptr;

    shading::Intersection isect;
    isect.initDisplacement(tls, table,
                           layer->lookupGeomAndPart(assignmentId).first,
                           layer, assignmentId,
                           pt.mP, pt.mN, pt.mdPds, pt.mdPdt, pt.mSt,
                           pt.mdSt0[0], pt.mdSt1[0], pt.mdSt0[1], pt.mdSt1[1]);
    if (table) {
        setAttributes(isect);
        // the mesh may carry its own shading normal, the shader needs the smooth one
        isect.setN(pt.mN);
        isect.setdPds(pt.mdPds);
        isect.setdPdt(pt.mdPdt);
    }

    scene_rdl2::math::Vec3f offset;
    shading::displace(displacement, MNRY_VERIFY(tls->mShadingTls.get()), shading::State(&isect), &offset);
    if (render2world) {
        offset = transformVector(*render2world, offset);
    }
    return offset;
}

} // namespace internal
} // namespace geom
} // namespace moonray
