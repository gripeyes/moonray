// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The curve interpolators use linear weights for varying and face-varying
// attributes, and the geometric basis only for vertex attributes.
inline bool uploadCurveScatterTag(const geom::internal::Curves& source,
                                  MetalGPUCurve& curve, const unsigned int* indices)
{
    using namespace shading;
    const auto key = StandardAttributes::sScatterTag;
    const auto& attrs = *source.getAttributes();
    if (!attrs.isSupported(key)) return true;

    const AttributeRate rate = attrs.getRate(key);
    const unsigned samples = attrs.getTimeSampleCount(key);
    const unsigned spanCount = curve.mHostIndices.size();
    curve.mScatterSamples = samples;
    curve.mScatterBasis = rate == RATE_VERTEX ? curve.mBasis : CURVE_LINEAR;
    std::vector<float4> values(spanCount * samples);
    for (unsigned time = 0; time < samples; ++time) {
        for (unsigned i = 0; i < spanCount; ++i) {
            const unsigned vert = indices[3*i];
            const unsigned chain = indices[3*i + 1];
            const unsigned span = indices[3*i + 2];
            const unsigned varying = curve.mBasis == CURVE_LINEAR ? vert : chain + i;
            const unsigned faceVarying = curve.mBasis == CURVE_LINEAR ? vert : span;
            float4 value = {};
            switch (rate) {
            case RATE_CONSTANT:
                value.x = value.y = attrs.getConstant(key, int(time));
                break;
            case RATE_PART:
                value.x = value.y = attrs.getPart(key, 0, int(time));
                break;
            case RATE_UNIFORM:
                value.x = value.y = attrs.getUniform(key, chain, int(time));
                break;
            case RATE_VARYING:
                value.x = attrs.getVarying(key, varying, int(time));
                value.y = attrs.getVarying(key, varying + 1, int(time));
                break;
            case RATE_FACE_VARYING:
                value.x = attrs.getFaceVarying(key, chain, faceVarying, int(time));
                value.y = attrs.getFaceVarying(key, chain, faceVarying + 1, int(time));
                break;
            case RATE_VERTEX:
                value.x = attrs.getVertex(key, vert, int(time));
                value.y = attrs.getVertex(key, vert + 1, int(time));
                if (curve.mBasis != CURVE_LINEAR) {
                    value.z = attrs.getVertex(key, vert + 2, int(time));
                    value.w = attrs.getVertex(key, vert + 3, int(time));
                }
                break;
            default:
                return false;
            }
            values[i + time*spanCount] = value;
        }
    }
    return curve.mScatterTag.allocAndUpload(values) == cudaSuccess;
}
