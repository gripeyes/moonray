// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeAnalyticAttributes.h"

namespace moonray::native {

inline shading::AttributeKey pointCoordinateKey(const shading::Attributes& attrs)
{
    using shading::StandardAttributes;
    if (attrs.isSupported(StandardAttributes::sSt)) return StandardAttributes::sSt;
    if (attrs.isSupported(StandardAttributes::sUv)) return StandardAttributes::sUv;
    return shading::AttributeKey(-1);
}

inline bool supportsNativePointCoordinates(const geom::internal::NamedPrimitive* primitive)
{
    if (!primitive) return false;
    const auto* attrs = primitive->getAttributes();
    if (!attrs) return true;
    if (attrs->isSupported(shading::StandardAttributes::sExplicitShading)) return false;
    const auto key = pointCoordinateKey(*attrs);
    return key.getIndex() < 0 || supportsAnalyticAttributes(primitive, {key.getIndex()}, true);
}

} // namespace moonray::native
