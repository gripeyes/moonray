// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeScene.h"
#include <moonray/rendering/rt/gpu/metal/MetalGPUAccelerator.h>
#include <moonray/rendering/rt/gpu/metal/native/NativeAnalyticAttributes.h>

#include <algorithm>
#include <limits>

namespace moonray::rndr {

template <typename T>
T getAnalyticPrimvar(const shading::Attributes* attrs, shading::AttributeKey key, size_t point, float missing)
{
    if (!attrs || !attrs->hasAttribute(key)) return T(missing);
    const shading::TypedAttributeKey<T> typed(key);
    // Both CPU interpolators use part and coarse face 0. Points' varying
    // and vertex rates take the sample at the hit's primitive ID.
    switch (attrs->getRate(key)) {
    case shading::RATE_PART: return attrs->getPart(typed, 0);
    case shading::RATE_UNIFORM: return attrs->getUniform(typed, 0);
    case shading::RATE_VARYING: return attrs->getVarying(typed, point);
    case shading::RATE_VERTEX: return attrs->getVertex(typed, point);
    default: return attrs->getConstant(typed);
    }
}

inline const char* packNativeAnalyticPrimvars(NativeScene& scene, const rt::MetalGPUAccelerator& accelerator)
{
    using namespace scene_rdl2;
    if (scene.mAttributeKeys.empty() || !scene.mFrame.analytic) return nullptr;

    const auto* records = accelerator.getNativeHitRecords();
    constexpr size_t maxFloats = (64u * 1024u * 1024u) / sizeof(float);
    const size_t start = scene.mAttributes.size();
    const auto append = [&](const shading::Attributes* attrs, size_t point, std::vector<float>& row) {
        for (size_t i = 0; i < scene.mAttributeKeys.size(); ++i) {
            const shading::AttributeKey key(scene.mAttributeKeys[i]);
            const float missing = scene.mAttributeMissing[i];
            switch (key.getType()) {
            case rdl2::TYPE_INT:
                row.push_back(attrs && attrs->hasAttribute(key)
                                  ? float(getAnalyticPrimvar<int>(attrs, key, point, 0.f))
                                  : missing);
                break;
            case rdl2::TYPE_FLOAT:
                row.push_back(getAnalyticPrimvar<float>(attrs, key, point, missing));
                break;
            case rdl2::TYPE_VEC2F: {
                const auto v = getAnalyticPrimvar<math::Vec2f>(attrs, key, point, missing);
                row.insert(row.end(), {v.x, v.y});
                break;
            }
            case rdl2::TYPE_VEC3F: {
                const auto v = getAnalyticPrimvar<math::Vec3f>(attrs, key, point, missing);
                row.insert(row.end(), {v.x, v.y, v.z});
                break;
            }
            default: {
                const auto v = getAnalyticPrimvar<rdl2::Rgb>(attrs, key, point, missing);
                row.insert(row.end(), {v.r, v.g, v.b});
                break;
            }
            }
        }
    };

    std::vector<float> row;
    for (size_t i = 0; i < scene.mMeshes.size(); ++i) {
        const auto& record = records[i].mData;
        const bool points = record.mSurface == rt::SURFACE_POINTS;
        if (!points && record.mSurface != rt::SURFACE_SPHERE && record.mSurface != rt::SURFACE_BOX) continue;
        const auto* primitive = native::analyticAttributesSource(record.mUserData);
        if (!native::supportsAnalyticAttributes(primitive, scene.mAttributeKeys, points)) {
            return "unsupported authored analytic attribute rate or time samples";
        }
        const auto* attrs = primitive->getAttributes();
        const bool varies = points && attrs &&
            std::any_of(scene.mAttributeKeys.begin(), scene.mAttributeKeys.end(), [attrs](int index) {
                const shading::AttributeKey key(index);
                if (!attrs->hasAttribute(key)) return false;
                const auto rate = attrs->getRate(key);
                return rate == shading::RATE_VERTEX || rate == shading::RATE_VARYING;
            });
        const size_t count = varies ? primitive->getSubPrimitiveCount() : 1;
        if (count == 0) continue;
        row.clear();
        append(attrs, 0, row);
        const size_t pointSize = varies ? 3 * row.size() : row.size();
        if (count > (maxFloats - (scene.mAttributes.size() - start)) / pointSize ||
            count > (std::numeric_limits<uint32_t>::max() - scene.mAttributes.size()) / pointSize) {
            return "more than 64 MiB of analytic attributes or scene address space";
        }

        auto& mesh = scene.mMeshes[i];
        mesh.firstAttribute = scene.mAttributes.size();
        mesh.attributeStride = varies ? row.size() : 0;
        for (size_t p = 0; p < count; ++p) {
            if (p) {
                row.clear();
                append(attrs, p, row);
            }
            // Use the ordinary zero-stride row or reuse its three-corner
            // lookup for points by giving each corner the same point value.
            for (int c = 0; c < (varies ? 3 : 1); ++c) {
                scene.mAttributes.insert(scene.mAttributes.end(), row.begin(), row.end());
            }
        }
    }
    return nullptr;
}

} // namespace moonray::rndr
