// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "MetalGPUPrimitive.h"
#include "MetalGPUInstance.h"

#include <cstring>
#include <map>
#include <mutex>

namespace moonray {
namespace rt {

namespace {
std::mutex sStructureMutex;
std::map<MetalGPUTriangleStructure::Key, std::weak_ptr<MetalGPUTriangleStructure>> sStructures;

uint64_t
hashOf(const void* data, size_t bytes)
{
    // Four independent lanes run at the speed of memory
    uint64_t lanes[4] = {1, 2, 3, 4};
    const auto mix = [](uint64_t h, uint64_t v) {
        h = (h ^ v) * 0x9e3779b97f4a7c15ull;
        return h ^ (h >> 32);
    };
    const char* p = static_cast<const char*>(data);
    for (; bytes >= 32; bytes -= 32, p += 32) {
        uint64_t v[4];
        std::memcpy(v, p, 32);
        for (int i = 0; i < 4; ++i) lanes[i] = mix(lanes[i], v[i]);
    }
    uint64_t rest[4] = {};
    std::memcpy(rest, p, bytes);
    uint64_t h = 0;
    for (int i = 0; i < 4; ++i) h = mix(mix(h, lanes[i]), rest[i]);
    return h;
}
} // anonymous namespace

std::shared_ptr<MetalGPUTriangleStructure>
MetalGPUTriangleStructure::find(const Key& key)
{
    std::lock_guard<std::mutex> lock(sStructureMutex);
    const auto it = sStructures.find(key);
    return it == sStructures.end() ? nullptr : it->second.lock();
}

std::shared_ptr<MetalGPUTriangleStructure>
MetalGPUTriangleStructure::findShape(const Key& key)
{
    std::lock_guard<std::mutex> lock(sStructureMutex);
    std::shared_ptr<MetalGPUTriangleStructure> found;
    for (const auto& entry : sStructures) {
        if (entry.first[0] != key[0] || entry.first[1] != key[1] || entry.first[3] != key[3]) continue;
        const auto structure = entry.second.lock();
        if (structure && (!found || !structure->mPoints.empty())) found = structure;
    }
    return found;
}

std::vector<float3>
MetalGPUTriangleStructure::samplePoints(const float3* vertices, size_t count)
{
    std::vector<float3> points;
    const size_t step = std::max<size_t>(1, count / 256);
    for (size_t i = 0; i < count; i += step) points.push_back(vertices[i]);
    return points;
}

bool
MetalGPUTriangleStructure::canMoveTo(const std::vector<float3>& points) const
{
    if (mPoints.size() < 2 || points.size() != mPoints.size()) return false;
    for (size_t i = 1; i < points.size(); ++i) {
        const float3 was = mPoints[i] - mPoints[0], is = points[i] - points[0], change = is - was;
        if (!(dot(change, change) <= .0025f * dot(was, was) + 1e-12f)) return false;
    }
    return true;
}

void
MetalGPUTriangleStructure::add(const Key& key, const std::shared_ptr<MetalGPUTriangleStructure>& structure)
{
    std::lock_guard<std::mutex> lock(sStructureMutex);
    for (auto it = sStructures.begin(); it != sStructures.end();) {
        it = it->second.expired() ? sStructures.erase(it) : std::next(it);
    }
    sStructures[key] = structure;
}

MetalGPUTriangleStructure::Key
MetalGPUTriMesh::getKey() const
{
    return {mNumVertices, mNumFaces,
            hashOf(mVertices.cpu_ptr(), mNumVertices * sizeof(*mVertices.cpu_ptr())),
            hashOf(mIndices.cpu_ptr(), mNumFaces * 3 * sizeof(unsigned int))};
}

template <typename T>
void clearMemory(std::vector<T>& v)
{
    std::vector<T>{}.swap(v);
}

void
MetalGPUBox::getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const
{
    OptixAabb localAabb = {-mLength / 2.f, -mHeight / 2.f, -mWidth / 2.f,
                            mLength / 2.f, mHeight / 2.f, mWidth / 2.f};
    aabbs->push_back(mL2P.transformAabb(localAabb));
}

int
MetalGPUBox::getFuncTableOffset() const
{
    return 1;
}

void
MetalGPUCurve::getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const
{
    aabbs->resize(mHostIndices.size());

    int cpPerCurve = (mBasis == CURVE_LINEAR) ? 2 : 4;

    for (size_t i = 0; i < mHostIndices.size(); i++) {
        OptixAabb &bb = (*aabbs)[i];
        bb = emptyAabb();
        for (int ms = 0; ms < mMotionSamplesCount; ms++) {
            int idx = ms * mNumControlPoints + mHostIndices[i];
            for (int j = 0; j < cpPerCurve; j++) {
                float4 p = mHostControlPoints[idx + j];
                float3 center = make_float3(p);
                float radius = p.w;
                bb = expandAabb(bb, center - radius);
                bb = expandAabb(bb, center + radius);
            }
        }
    }
}

int
MetalGPUCurve::getFuncTableOffset() const
{
    switch (mBasis) {
    case CURVE_BEZIER:
        return 2;
    case CURVE_BSPLINE:
        return 3;
    case CURVE_LINEAR:
        return 4;
    }
}

void
MetalGPUCurve::freeHostMemory()
{
    clearMemory(mHostIndices);
    clearMemory(mHostControlPoints);
}

void
MetalGPUPoints::getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const
{
    aabbs->resize(mHostPoints.size() / mMotionSamplesCount);

    for (size_t i = 0; i < mHostPoints.size() / mMotionSamplesCount; i++) {
        OptixAabb &bb = (*aabbs)[i];
        bb = emptyAabb();
        for (int ms = 0; ms < mMotionSamplesCount; ms++) {
            size_t idx = i * mMotionSamplesCount + ms;
            float3 point = make_float3(mHostPoints[idx]);
            float radius = mHostPoints[idx].w;
            OptixAabb sampleBB = {point.x - radius, point.y - radius, point.z - radius,
                                  point.x + radius, point.y + radius, point.z + radius};
            bb = combineAabbs(bb, sampleBB);
        }
    }
}

int
MetalGPUPoints::getFuncTableOffset() const
{
    return 2;
}

void
MetalGPUPoints::freeHostMemory()
{
    clearMemory(mHostPoints);
}

void
MetalGPUSphere::getPrimitiveAabbs(std::vector<OptixAabb>* aabbs) const
{
    OptixAabb localAabb = {-mRadius, -mRadius, mZMin,
                            mRadius, mRadius, mZMax};
    // TODO: This will create a poor bounding box if the transform has any
    // rotation.  CPU-side Sphere::computeAABB() does the same thing but it's
    // even worse because it doesn't consider z-clipping of the sphere.
    aabbs->push_back(mL2P.transformAabb(localAabb));
}

int
MetalGPUSphere::getFuncTableOffset() const
{
    return 3;
}


} // namespace rt
} // namespace moonray

