// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

inline float4 curveWeights(uint basis, float u)
{
    const float v = 1.f - u;
    if (basis == CURVE_LINEAR) return float4(v, u, 0.f, 0.f);
    if (basis == CURVE_BEZIER) return float4(v*v*v, 3.f*v*v*u, 3.f*v*u*u, u*u*u);
    return float4(v*v*v, 4.f + u*u*(3.f*u - 6.f),
                  4.f + v*v*(3.f*v - 6.f), u*u*u) / 6.f;
}

inline float4 curveDerivativeWeights(uint basis, float u)
{
    const float v = 1.f - u;
    if (basis == CURVE_LINEAR) return float4(-1.f, 1.f, 0.f, 0.f);
    if (basis == CURVE_BEZIER) return 3.f * float4(-v*v, v*(v - 2.f*u), u*(2.f*v - u), u*u);
    return 0.5f * float4(-v*v, u*(3.f*u - 4.f), v*(4.f - 3.f*v), u*u);
}

inline float4 evaluateCurve(thread const float4* points, float4 w)
{
    return points[0]*w.x + points[1]*w.y + points[2]*w.z + points[3]*w.w;
}

template <typename Curve>
inline float4 curveControlPoint(const device Curve& curve, uint index, float time)
{
    const float4 first = curve.mControlPoints[index];
    if (curve.mMotionSamplesCount < 2) return first;
    const float4 second = curve.mControlPoints[curve.mNumControlPoints + index];
    return first * (1.f - time) + second * time;
}

template <typename Curve>
inline void curveControlPoints(const device Curve& curve, uint index, float time, thread float4* points)
{
    points[0] = curveControlPoint(curve, index, time);
    points[1] = curveControlPoint(curve, index + 1, time);
    if (curve.mBasis == CURVE_LINEAR) {
        points[2] = points[3] = 0.f;
    } else {
        points[2] = curveControlPoint(curve, index + 2, time);
        points[3] = curveControlPoint(curve, index + 3, time);
    }
}
