// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

// Included within moonray::pbr by MeshLight.cc.
bool
MeshLight::getEmitterMotionTriangles(std::vector<scene_rdl2::math::Vec3f>& open,
                                     std::vector<scene_rdl2::math::Vec3f>& close,
                                     size_t limit) const
{
    if (!mDeformationMb || mMbSteps != 2 || mMapShader || mFaces.empty() || mFaces.size() > limit)
        return false;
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
        } else {
            append(0, 1, 3);
            if (getFaceVertex(face, 2, 0.f) != getFaceVertex(face, 3, 0.f) ||
                getFaceVertex(face, 2, 1.f) != getFaceVertex(face, 3, 1.f)) append(2, 3, 1);
        }
        if (open.size() > limit * 3) return false;
    }
    return !open.empty();
}
