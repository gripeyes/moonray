// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Included within moonray::pbr by MeshLight.cc.
bool
MeshLight::getEmitterVertexData(std::vector<scene_rdl2::math::Vec3f>& open,
                               std::vector<scene_rdl2::math::Vec3f>& close, size_t limit,
                               std::vector<scene_rdl2::math::Vec2f>* st) const
{
    if ((!mDeformationMb && !st) || mMbSteps > 2 || bool(mMapShader) != bool(st) ||
        mFaces.empty() || mFaces.size() > limit) return false;
    for (const Face& face : mFaces) {
        if (!(face.mInvArea > 0.f)) continue;
        const auto append = [&](size_t i, size_t j, size_t k) {
            for (size_t corner : {i, j, k}) {
                // The shader applies the light's own rigid motion separately.
                open.push_back(xformPointLocal2Render(getFaceVertex(face, corner, 0.f), 0.f));
                close.push_back(xformPointLocal2Render(getFaceVertex(face, corner, 1.f), 0.f));
            }
        };
        if (getFaceVertexCount(face) == 3) {
            append(0, 1, 2);
            if (st) {
                const auto* mesh = mGeomMeshes[face.mGeomID];
                using scene_rdl2::math::Vec2f;
                for (const auto& bary : {Vec2f(0.f, 0.f), Vec2f(1.f, 0.f), Vec2f(0.f, 1.f)}) {
                    st->emplace_back(0.f, 0.f);
                    mesh->getST(face.mPrimID, bary.x, bary.y, st->back());
                }
            }
        } else {
            if (st) return false;
            append(0, 1, 3);
            if (getFaceVertex(face, 2, 0.f) != getFaceVertex(face, 3, 0.f) ||
                getFaceVertex(face, 2, 1.f) != getFaceVertex(face, 3, 1.f)) append(2, 3, 1);
        }
        if (open.size() > limit * 3) return false;
    }
    return !open.empty();
}
