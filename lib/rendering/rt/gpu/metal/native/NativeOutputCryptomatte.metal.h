// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace moonray {
namespace native {

constant bool kOutputCryptomatte = kExtraFeatures & EXTRA_OUTPUT_CRYPTOMATTE;

inline void fillNativeSurface(thread Surface& surface, const device Frame& frame,
                              const device Tile* tiles, const device Material& material,
                              thread const Hit& hit, float3 direction, float minRoughness,
                              bool onlyDiffuse, bool walks, uint flags)
{
    surface.position = hit.position;
    surface.ng = hit.ng;
    surface.wo = -direction;
    surface.tangent = hit.dpds;
    surface.n = surface.coatN = surface.fuzzN = hit.n;
    surface.normalLength = 1.f;
    float unused;
    const bool facets = kFacets && (material.flags & MATERIAL_FACETS);
    const GraphContext ctx = graphContext(hit);
    const bool mappedNormal = material.mappedNormalDials & MATERIAL_NORMAL_MAP;
    surface.inputNormalDial = normalDial(frame, tiles, material.inputNormalDial, ctx, mappedNormal,
                                         material.normal.value.x);
    if (material.flags & MATERIAL_NORMAL_MAP) {
        const float dial = normalBlendDial(mappedNormal, surface.inputNormalDial);
        surface.n = kUsdConstantNormal && material.normal.texture == -1
            ? usdConstantNormal(hit, material.normal.value)
            : mapNormal(frame, tiles, material.normal, hit, hit.ng, surface.wo, dial, surface.normalLength, facets);
    }
    if (material.flags & MATERIAL_COAT_NORMAL) {
        const float dial = mappedNormalBlend(frame, tiles, material.coatNormal, material.coatNormalDial, ctx,
                                              material.mappedNormalDials & MATERIAL_COAT_NORMAL);
        surface.coatN = mapNormal(frame, tiles, material.coatNormal, hit, hit.ng, surface.wo, dial, unused, facets);
    }
    if (material.flags & MATERIAL_FUZZ_NORMAL) {
        const float dial = mappedNormalBlend(frame, tiles, material.fuzzNormal, material.fuzzNormalDial, ctx,
                                              material.mappedNormalDials & MATERIAL_FUZZ_NORMAL);
        surface.fuzzN = mapNormal(frame, tiles, material.fuzzNormal, hit, hit.ng, surface.wo, dial, unused);
    }
    buildSurface(surface, frame, tiles, material, ctx, hit.n, hit.side, hit.entering, minRoughness,
                 onlyDiffuse, walks, flags);
}

inline bool addCryptomatteFragment(const device Frame& frame, device float* pixel,
                                  thread const Hit& hit, float weight, uint depth)
{
    uint id = cryptomatteId(frame, hit);
    // The corner table uses +infinity for absent values. The CPU uses ID 0.
    if (id == 0x7f800000u || id == 0x80000000u) id = 0u;
    if ((id & 0x7f800000u) == 0x7f800000u) {
        pixel[0] = CRYPTO_NONFINITE_ID;
        return false;
    }

    // ID, coverage, depth and sample count followed by unweighted P and N sums.
    device float* slot = pixel + 1;
    for (uint i = 0; i < kCryptomatteIds; ++i, slot += kCryptomatteFragmentFloats) {
        if (slot[3] == 0.f || (as_type<uint>(slot[0]) == id && slot[2] == float(depth))) {
            slot[0] = as_type<float>(id);
            slot[1] += weight;
            slot[2] = float(depth);
            slot[3] += 1.f;
            for (uint axis = 0; axis < 3; ++axis) {
                slot[4 + axis] += hit.position[axis];
                slot[7 + axis] += hit.n[axis];
            }
            return true;
        }
    }
    pixel[0] = CRYPTO_FRAGMENT_CAPACITY;
    return false;
}

template <typename Trace>
inline void addCryptomatteFragments(const device Frame& frame, const device Tile* tiles,
                                    const device HitGroupData* records, thread const Trace& tracer,
                                    uint mask, const device Path& path, float farthest,
                                    thread const Hit& first, thread const AutobumpInstance& firstBump,
                                    device float* layers)
{
    device float* pixel = layers + frame.cryptomatteOffset;
    if (pixel[0] != 0.f) return;
    const device float* settings = frame.curves + (frame.cryptomatteSettings - 1);
    const int maxDepth = int(settings[0]);
    const bool multiPresence = settings[3] != 0.f;
    float remaining = 1.f;
    float totalPresence = 0.f;
    Hit hit = first;
    AutobumpInstance bump = {};
    if (kFeatures & FEATURE_AUTOBUMP) bump = firstBump;
    for (int depth = 0; ; ++depth) {
        if (hit.assignment < 0) return;
        const device Assignment& assignment = frame.assignments[hit.assignment];
        if (assignment.material < 0) return;
        if ((kFeatures & FEATURE_AUTOBUMP) && assignment.displacement.texture < -1) {
            autobump(frame, tiles, records, assignment, bump, hit);
        }
        const float presence = presenceAt(frame, tiles, hit);
        if (presence > 0.f && presence < 1.f && remaining < settings[2]) {
            pixel[0] = CRYPTO_STOCHASTIC_PRESENCE;
            return;
        }
        // Same discrete limit and weights as PathIntegrator::computeRadiancePresence.
        const bool partial = presence < 1.f - 0x1p-23f;
        const float weight = partial ? remaining * presence : remaining;
        if (presence > 0x1p-23f) {
            const device Material& assigned = frame.materials[assignment.material];
            const device Material& material = frame.materials[materialAt(frame, assignment.material, hit.entering)];
            const uint flags = kMaterialSides && assigned.backMaterial ?
                (material.flags & ~uint(kSidedUniformFlags)) | assigned.flags : material.flags;
            Surface surface;
            surface.shadowFix = frame.shadowFix;
            fillNativeSurface(surface, frame, tiles, material, hit, float3(path.direction), path.minRoughness,
                              false, frame.maxSubsurface > 0u, flags);
            // The scalar CPU exits before recording Cryptomatte when shading returned no lobes.
            if (surface.count && !addCryptomatteFragment(frame, pixel, hit, weight,
                                                          multiPresence ? uint(depth) : 0u)) return;
        }
        totalPresence = (1.f - totalPresence) * presence;
        if (!partial || totalPresence >= settings[1] || depth >= maxDepth) return;
        remaining *= 1.f - presence;
        // The CPU moves the origin to the hit and advances tnear by the automatic bias.
        const float nearest = hit.distance + 1e-5f * max(hit.distance, 1.f);
        if (nearest >= farthest ||
            !findSurface(frame, tracer, records, mask, nearest, path.width, path.spread,
                         float3(path.origin), float3(path.direction), farthest, hit, &bump)) return;
    }
}

} // namespace native
} // namespace moonray
