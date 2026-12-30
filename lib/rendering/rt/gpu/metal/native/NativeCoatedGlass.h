// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

constant bool kCoatedGlass = (kExtraFeatures & EXTRA_COATED_GLASS) != 0;

inline bool coatedGlass(thread const Lobe& lobe)
{
    return kCoatedGlass && kCoat && kGlass && (lobe.flags & LOBE_COATED) &&
           (lobe.kind == LOBE_GLASS || lobe.kind == LOBE_CLEAR);
}

// UnderClearcoatTransmissionBsdfLobe refracts the view through the coat.
// The sampled transmission heads into the base and crosses no coat on exit.
inline float3 evalCoatedGlass(const device Frame& frame, thread const Surface& surface,
                              thread const Lobe& lobe, float3 wi, thread float& pdf)
{
    thread const Coat& coat = surface.coat;
    if (coat.cosine <= 0.f) return 0.f;
    const float3 value = evalWithFacets(frame, surface, lobe, coat.wo, wi, pdf);
    return value * coat.through * coatAbsorption(coat, coat.cosine, 0.f);
}

inline float3 coatedGlassAlbedo(thread const Surface& surface, thread const Lobe& lobe)
{
    thread const Coat& coat = surface.coat;
    if (coat.ratio == 1.f) {
        return lobeAlbedo(lobe, surface.wo) * coat.through *
               coatAbsorption(coat, max(dot(coat.normal, surface.wo), 0.f), 0.f);
    }
    if (coat.cosine <= 0.f) return 0.f;
    return lobeAlbedo(lobe, coat.wo) * coat.through * coatAbsorption(coat, coat.cosine, 0.f);
}
