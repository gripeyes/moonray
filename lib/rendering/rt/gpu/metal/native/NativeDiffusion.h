// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included inside moonray::native. Match NormalizedDiffusionBssrdf and
// DipoleBssrdf, including their channel selection and finite search radii.
constant bool kDiffusion = kFeatures & FEATURE_DIFFUSION;

struct DiffusionProfile
{
    bool dipole;
    float3 d, albedo, probability;
    float3 alpha, zr, zv, ratio;
    float extent;
};

inline float diffusionRadius(float u, float d)
{
    const float z = 2.f * (1.f - u);
    const float e = pow(z + sqrt(1.f + z * z), 1.f / 3.f);
    return -3.f * d * log((e * e - 1.f) / e);
}

inline DiffusionProfile diffusionProfile(bool dipole, float3 color, float3 radius)
{
    DiffusionProfile p = {};
    p.dipole = dipole;
    const float3 r = max(radius, 3e-5f);
    if (dipole) {
        // DipoleBssrdf_init uses diffuseFresnelReflectance(1).
        const float f = -1.4399f + .7099f + .6681f + .0636f;
        const float boundary = (4.f / 3.f) * (1.f + f) / (1.f - f);
        float3 lo = 0.f, hi = 1.f;
        for (int i = 0; i < 16; ++i) {
            const float3 mid = .5f * (lo + hi);
            const float3 e = sqrt(3.f * (1.f - mid));
            const bool3 below = .5f * mid * (1.f + exp(-boundary * e)) * exp(-e) < color;
            lo = select(lo, mid, below);
            hi = select(mid, hi, below);
        }
        p.alpha = .5f * (lo + hi);
        p.d = 1.f / r;
        p.zr = sqrt(3.f * (1.f - p.alpha)) * r;
        p.zv = p.zr * (1.f + boundary);
        const float3 real = exp(-p.d * p.zr);
        const float3 sum = real + exp(-p.d * p.zv);
        p.ratio = real / sum;
        p.albedo = .5f * p.alpha * sum;
        p.extent = 3.f * maxOf(r);
    } else {
        p.albedo = max(color, .001f);
        const float3 t = p.albedo - .33f;
        p.d = r / (3.5f + 100.f * t * t * t * t);
        p.extent = diffusionRadius(.995f, maxOf(p.d));
    }
    const float3 weight = max(p.albedo, 1e-6f);
    p.probability = weight / (weight.r + weight.g + weight.b);
    return p;
}

inline float3 diffusionValue(thread const DiffusionProfile& p, float r)
{
    if (p.dipole) {
        const float3 dr = sqrt(r * r + p.zr * p.zr);
        const float3 dv = sqrt(r * r + p.zv * p.zv);
        return (p.alpha * (.25f * kInvPi)) *
            (p.zr * (dr * p.d + 1.f) * exp(-p.d * dr) / (dr * dr * dr) +
             p.zv * (dv * p.d + 1.f) * exp(-p.d * dv) / (dv * dv * dv));
    }
    r = max(.001f, r);
    const float3 e = exp(-r / (3.f * p.d));
    return p.albedo * (e * e * e + e) / (8.f * kPi * p.d * r);
}

inline float projectionPdf(thread const DiffusionProfile& p, float r)
{
    return dot(p.probability, diffusionValue(p, r) / p.albedo);
}

inline float sampleRadius(thread const DiffusionProfile& p, float u, int channel)
{
    if (!p.dipole) return diffusionRadius(.005f + .99f * u, p.d[channel]);
    const float prob = p.ratio[channel];
    const bool real = u < prob;
    const float z = real ? p.zr[channel] : p.zv[channel];
    const float a = p.d[channel] * z;
    const float b = log(max(1e-7f, 1.f - (real ? u / prob : (u - prob) / (1.f - prob))));
    float x = 1.f;
    for (int i = 0; i < 10; ++i) {
        const float residual = a * (x - 1.f) + log(x) + b;
        x -= residual / (a + 1.f / x);
        if (abs(residual) < .001f) break;
    }
    return z * sqrt(max(0.f, x * x - 1.f));
}

// Keep one exit per path. Selection weights and area compensation are
// separate so the estimator retains the CPU sum over all local samples.
struct DiffusionExit
{
    float3 position, normal, weight;
    float mass;
    void add(float3 pt, float3 n, float3 value, float random)
    {
        const float w = luma(value);
        if (!(w > 0.f) || !isfinite(w)) return;
        mass += w;
        if (random * mass < w) {
            position = pt;
            normal = n;
            weight = value / w;
        }
    }
};

template <typename Trace>
inline bool diffuseBelow(const device Frame& frame, const device Tile* tiles, const device HitGroupData* records,
                         thread const Trace& tracer, device Path& path, device Walk& walk, uint2 coordinates)
{
    const device Material& material = frame.materials[walk.material];
    const DiffusionProfile p = diffusionProfile(material.diffusion == 2, float3(walk.color), float3(walk.distance));
    const Basis axes = basisAround(float3(walk.normal));
    const float3 origin = float3(walk.start);
    const bool small = square(walk.footprint) > .85f * square(p.extent);
    const uint count = small ? 1u : (path.depths & 0x00ffff00u) ? 2u : frame.legacyTrials;
    Random rng = walkRandom(path, coordinates, frame, 4096);
    DiffusionExit local = {}, forward = {};
    float3 measured = 0.f;
    if (small) local.add(origin, axes.z, p.albedo, 0.f);
    for (uint j = 0; j < count * 2; ++j) {
        const bool back = j >= count;
        if (small && !back) continue;
        const float2 u = rng.pair();
        float3 rayOrigin = origin, dir;
        float near = walk.epsilon, far = p.extent;
        const float cap = .087155743f; // cos(85 degrees)
        if (back) {
            const float z = 1.f - u.x * (1.f - cap);
            const float t = sqrt(max(0.f, 1.f - z * z));
            dir = -axes.toGlobal(float3(t * cos(2.f*kPi*u.y), t * sin(2.f*kPi*u.y), z));
        } else {
            // PathIntegratorUtil picks -N with 3/4 probability and each
            // signed tangent with 1/16. Remap both dimensions before sampling.
            const int axis = u.x < .75f ? 0 : min(4, 1 + int((u.x - .75f) * 16.f));
            const int c = u.y < p.probability.x ? 0 : u.y < p.probability.x + p.probability.y ? 1 : 2;
            const float az = 2.f * kPi * (u.y - (c == 0 ? 0.f : c == 1 ? p.probability.x :
                                         p.probability.x + p.probability.y)) / p.probability[c];
            const float radius = sampleRadius(p, axis ? fract(u.x * 16.f) : u.x / .75f, c);
            const float2 disk = radius * float2(cos(az), sin(az));
            const float3 offset = !axis ? float3(disk, 0.f) : axis < 3 ? float3(0.f, disk) : float3(disk.y, 0.f, disk.x);
            dir = !axis ? -axes.z : (axis < 3 ? axes.x : axes.y) * (axis & 1 ? -1.f : 1.f);
            const float search = clamp(radius, .1f * p.extent, p.extent);
            rayOrigin += axes.toGlobal(offset) - search * dir;
            near = 0.f;
            far = 2.f * search;
        }
        Hit hit;
        bool found = false;
        for (uint step = 0; step < 64 && near < far; ++step) {
            if (!findSurface(frame, tracer, records, kDiffuseRay, near, walk.footprint, 0.f,
                             rayOrigin, dir, far, hit)) break;
            if (walkMember(frame, path.shadowReceiver, hit.assignment)) {
                found = true;
                break;
            }
            near = hit.distance + walk.epsilon;
        }
        if (!found) continue;
        const float3 delta = hit.position - origin;
        const float r = length(delta);
        if (r > p.extent) continue;
        const float3 n = back ? -hit.n : hit.n;
        if (back ? dot(n, axes.z) >= -1e-6f : dot(n, dir) >= -1e-6f) continue;
        float3 shade = hit.n;
        if ((material.flags & MATERIAL_WALK_NORMAL_MAP) && (material.flags & MATERIAL_NORMAL_MAP)) {
            float unused;
            const float dial = mappedNormalBlend(frame, tiles, material.normal, material.inputNormalDial,
                                                 graphContext(hit), material.mappedNormalDials & MATERIAL_NORMAL_MAP);
            shade = mapNormal(frame, tiles, material.normal, hit, hit.ng, -dir, dial, unused);
        }
        const float3 response = diffusionValue(p, r);
        const float random = rng.pair().x;
        if (back) {
            const float jacobian = r * r / max(abs(dot(n, dir)), .05f);
            forward.add(hit.position, -shade, response * (jacobian * 2.f * kPi * (1.f - cap)), random);
        } else {
            const float3 d = axes.toLocal(delta), cosine = abs(axes.toLocal(n));
            const float pdf = .75f * cosine.z * projectionPdf(p, length(d.xy)) +
                              .125f * (cosine.x * projectionPdf(p, length(d.yz)) +
                                       cosine.y * projectionPdf(p, length(d.zx)));
            const float3 value = response / (pdf > 1e-6f ? pdf : 1.f);
            measured += value;
            local.add(hit.position, shade, value, random);
        }
    }
    measured /= float(count);
    const float3 correction = select(float3(1.f), p.albedo / max(measured, .01f), measured > .01f);
    local.weight *= local.mass * correction;
    forward.weight *= forward.mass;
    const float sum = luma(local.weight + forward.weight);
    if (!(sum > 0.f) || !isfinite(sum)) return false;
    const DiffusionExit chosen = rng.pair().x * sum < luma(local.weight) ? local : forward;
    path.origin = chosen.position;
    path.direction = chosen.normal;
    path.throughput = float3(path.throughput) * chosen.weight * (sum / (luma(chosen.weight) * count));
    path.flags = (path.flags & ~uint(PATH_WALKING | PATH_WALK_ENTERED)) | PATH_EXIT;
    return true;
}
