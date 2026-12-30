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
T getAnalyticPrimvar(const shading::Attributes* attrs, shading::AttributeKey key, size_t point, float missing, int time = 0)
{
    if (!attrs || !attrs->hasAttribute(key)) return T(missing);
    const shading::TypedAttributeKey<T> typed(key);
    if (attrs->getTimeSampleCount(key.getIndex()) == 1) time = 0;
    // Both CPU interpolators use part and coarse face 0. Points' varying
    // and vertex rates take the sample at the hit's primitive ID.
    switch (attrs->getRate(key)) {
    case shading::RATE_PART: return attrs->getPart(typed, 0, time);
    case shading::RATE_UNIFORM: return attrs->getUniform(typed, 0, time);
    case shading::RATE_VARYING: return attrs->getVarying(typed, point, time);
    case shading::RATE_VERTEX: return attrs->getVertex(typed, point, time);
    default: return attrs->getConstant(typed, time);
    }
}

inline const char* packNativeAnalyticPrimvars(NativeScene& scene, const rt::MetalGPUAccelerator& accelerator)
{
    using namespace scene_rdl2;
    if (scene.mAttributeKeys.empty() || !scene.mFrame.analytic) return nullptr;

    const auto* records = accelerator.getNativeHitRecords();
    constexpr size_t maxFloats = (64u * 1024u * 1024u) / sizeof(float);
    const size_t start = scene.mAttributes.size();
    const auto append = [&](const shading::Attributes* attrs, size_t point, int time, std::vector<float>& row) {
        for (size_t i = 0; i < scene.mAttributeKeys.size(); ++i) {
            const shading::AttributeKey key(scene.mAttributeKeys[i]);
            const float missing = scene.mAttributeMissing[i];
            if (time && int(row.size()) == scene.mFrame.cryptomatteAttribute &&
                attrs->hasAttribute(key) && attrs->getTimeSampleCount(key.getIndex()) > 1) {
                return false;
            }
            switch (key.getType()) {
            case rdl2::TYPE_INT:
                row.push_back(attrs && attrs->hasAttribute(key)
                                  ? float(getAnalyticPrimvar<int>(attrs, key, point, 0.f, time))
                                  : missing);
                break;
            case rdl2::TYPE_FLOAT:
                row.push_back(getAnalyticPrimvar<float>(attrs, key, point, missing, time));
                break;
            case rdl2::TYPE_VEC2F: {
                const auto v = getAnalyticPrimvar<math::Vec2f>(attrs, key, point, missing, time);
                row.insert(row.end(), {v.x, v.y});
                break;
            }
            case rdl2::TYPE_VEC3F: {
                const auto v = getAnalyticPrimvar<math::Vec3f>(attrs, key, point, missing, time);
                row.insert(row.end(), {v.x, v.y, v.z});
                break;
            }
            default: {
                const auto v = getAnalyticPrimvar<rdl2::Rgb>(attrs, key, point, missing, time);
                row.insert(row.end(), {v.r, v.g, v.b});
                break;
            }
            }
        }
        return true;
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
        const bool animated = attrs &&
            std::any_of(scene.mAttributeKeys.begin(), scene.mAttributeKeys.end(), [attrs](int index) {
                return attrs->hasAttribute(index) && attrs->getTimeSampleCount(index) > 1;
            });
        const size_t count = varies ? primitive->getSubPrimitiveCount() : 1;
        if (count == 0) continue;
        row.clear();
        append(attrs, 0, 0, row);
        const size_t pointSize = varies ? 3 * row.size() : row.size();
        const size_t samples = animated ? 2 : 1;
        if (count > (maxFloats - (scene.mAttributes.size() - start)) / pointSize / samples ||
            count > (std::numeric_limits<uint32_t>::max() - scene.mAttributes.size()) / pointSize / samples) {
            return "more than 64 MiB of analytic attributes or scene address space";
        }

        auto& mesh = scene.mMeshes[i];
        mesh.firstAttribute = scene.mAttributes.size();
        mesh.attributeStride = varies ? row.size() : 0;
        mesh.attributeStep = animated ? count * pointSize : 0;
        for (size_t sample = 0; sample < samples; ++sample) {
            for (size_t p = 0; p < count; ++p) {
                if (p || sample) {
                    row.clear();
                    if (!append(attrs, p, int(sample), row)) return "animated analytic Cryptomatte IDs";
                }
                // Varying points reuse the three-corner lookup with identical corner values.
                for (int c = 0; c < (varies ? 3 : 1); ++c) {
                    scene.mAttributes.insert(scene.mAttributes.end(), row.begin(), row.end());
                }
            }
        }
    }
    return nullptr;
}

} // namespace moonray::rndr
