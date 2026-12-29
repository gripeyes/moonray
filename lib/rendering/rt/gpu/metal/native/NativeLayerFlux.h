// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Included by NativeSurface.h inside moonray::native. Interactive transport
// from DwaBase/LayerFlux.h. Base optical tables also apply at the refracted angle.

// ReflectionDraws, rounded once from double as on the CPU. For j = 0..127,
// l = -log((j + .5)/128), phi = 2*pi*fract((j + .5)*.61803398875),
// store (sqrt(l)*cos(phi), sqrt(l)*sin(phi), l).
constant float3 kLayerDraws[128] = {
    float3(-0.853327632f, 2.19476867f, 5.54517746f), float3(1.89103520f, -0.933033228f, 4.44656515f),
    float3(-1.90480196f, -0.554499090f, 3.93573952f), float3(0.984972000f, 1.62144923f, 3.59926724f),
    float3(0.355870426f, -1.79480052f, 3.34795284f), float3(-1.42989731f, 1.05008364f, 3.14728212f),
    float3(1.71623778f, 0.186428964f, 2.98022819f), float3(-1.11187363f, -1.26525259f, 2.83712721f),
    float3(-0.0340284519f, 1.64645255f, 2.71196413f), float3(1.11368906f, -1.16637695f, 2.60073853f),
    float3(-1.57781136f, 0.105670050f, 2.50065494f), float3(1.21213937f, 0.969742894f, 2.40968323f),
    float3(-0.234575003f, -1.50707543f, 2.32630157f), float3(-0.830950558f, 1.24854386f, 2.24934053f),
    float3(1.43278039f, -0.353584379f, 2.17788172f), float3(-1.27534342f, -0.696196437f, 2.11119032f),
    float3(0.463111222f, 1.35432565f, 2.04866982f), float3(0.565056324f, -1.29249394f, 1.98982942f),
    float3(-1.27158558f, 0.563320160f, 1.93425953f), float3(1.30008364f, 0.437491119f, 1.88161576f),
    float3(-0.654248476f, -1.18472123f, 1.83160543f), float3(-0.313685447f, 1.29829836f, 1.78397727f),
    float3(1.09407711f, -0.735873878f, 1.73851490f), float3(-1.28740478f, -0.193955794f, 1.69502985f),
    float3(0.808155596f, 1.00012088f, 1.65335715f), float3(0.0786934718f, -1.26773787f, 1.61335182f),
    float3(-0.903404534f, 0.871060193f, 1.57488549f), float3(1.23969400f, -0.0316725038f, 1.53784430f),
    float3(-0.924578309f, -0.804537833f, 1.50212622f), float3(0.136701033f, 1.20372462f, 1.46764004f),
    float3(0.704168975f, -0.968736112f, 1.43430352f), float3(-1.16033053f, 0.235957339f, 1.40204275f),
    float3(1.00360239f, 0.602969587f, 1.37079012f), float3(-0.329026610f, -1.11005688f, 1.34048486f),
    float3(-0.501622915f, 1.02929366f, 1.31107092f), float3(1.05348802f, -0.415524334f, 1.28249753f),
    float3(-1.04597640f, -0.400813520f, 1.25471795f), float3(0.495104343f, 0.991242170f, 1.22768939f),
    float3(0.301218539f, -1.05386877f, 1.20137203f), float3(-0.923965871f, 0.567465067f, 1.17572963f),
    float3(1.05324066f, 0.203500122f, 1.15072834f), float3(-0.632354259f, -0.852329135f, 1.12633681f),
    float3(-0.108298533f, 1.04441261f, 1.10252619f), float3(0.777019262f, -0.689572632f, 1.07926929f),
    float3(-1.02775371f, -0.0162259825f, 1.05654109f), float3(0.738976598f, 0.698735654f, 1.03431797f),
    float3(-0.0721388757f, -1.00368023f, 1.01257801f), float3(-0.618184090f, 0.780479968f, 0.991300523f),
    float3(0.972651303f, -0.156255916f, 0.970466495f), float3(-0.814054966f, -0.536071002f, 0.950057566f),
    float3(0.235627949f, 0.935166478f, 0.930056930f), float3(0.453097939f, -0.839732528f, 0.910448432f),
    float3(-0.891761303f, 0.309804589f, 0.891217113f), float3(0.857601881f, 0.369956255f, 0.872348607f),
    float3(-0.378385633f, -0.843002915f, 0.853829563f), float3(-0.287321478f, 0.867809653f, 0.835647225f),
    float3(0.789485693f, -0.441023767f, 0.817789614f), float3(-0.870558262f, -0.205848485f, 0.800245345f),
    float3(0.497427046f, 0.731826365f, 0.783003509f), float3(0.126166254f, -0.866103947f, 0.766053975f),
    float3(-0.670658827f, 0.547360599f, 0.749386907f), float3(0.854754031f, 0.0488733649f, 0.732993066f),
    float3(-0.590647757f, -0.606629193f, 0.716863692f), float3(0.0254664291f, 0.836864293f, 0.700990379f),
    float3(0.540390193f, -0.627170980f, 0.685365021f), float3(-0.812835157f, 0.0963283107f, 0.669980109f),
    float3(0.656872094f, 0.472596407f, 0.654828310f), float3(-0.163230062f, -0.783108294f, 0.639902651f),
    float3(-0.403898567f, 0.679751754f, 0.625196517f), float3(0.748162448f, -0.225735411f, 0.610703528f),
    float3(-0.695869029f, -0.334938556f, 0.596417546f), float3(0.283456951f, 0.708508968f, 0.582332790f),
    float3(0.266344368f, -0.705339909f, 0.568443716f), float3(-0.664687455f, 0.336058646f, 0.554744840f),
    float3(0.708335698f, 0.198725104f, 0.541231155f), float3(-0.383257896f, -0.617260873f, 0.527897596f),
    float3(-0.132666349f, 0.705080986f, 0.514739513f), float3(0.566810668f, -0.424827009f, 0.501752317f),
    float3(-0.695850849f, -0.0687256753f, 0.488931626f), float3(0.460594535f, 0.513931811f, 0.476273239f),
    float3(0.00742843561f, -0.680968344f, 0.463773072f), float3(-0.459227771f, 0.490445793f, 0.451427251f),
    float3(0.660800874f, -0.0507360399f, 0.439231962f), float3(-0.514323115f, -0.403305531f, 0.427183628f),
    float3(0.105317988f, 0.635756910f, 0.415278733f), float3(0.346770525f, -0.532225609f, 0.403513879f),
    float3(-0.606281996f, 0.155910298f, 0.391885847f), float3(0.544208288f, 0.290221959f, 0.380391479f),
    float3(-0.202151239f, -0.572854757f, 0.369027704f), float3(-0.234248072f, 0.550381184f, 0.357791632f),
    float3(0.535982907f, -0.243726715f, 0.346680403f), float3(-0.550907552f, -0.179421663f, 0.335691303f),
    float3(0.280371994f, 0.496198714f, 0.324821621f), float3(0.126296028f, -0.546001971f, 0.314068824f),
    float3(-0.454054683f, 0.311873019f, 0.303430438f), float3(0.535927892f, 0.0754011422f, 0.292904019f),
    float3(-0.338067085f, -0.410119385f, 0.282487243f), float3(-0.0272404142f, 0.520995080f, 0.272177875f),
    float3(0.364973187f, -0.358842999f, 0.261973709f), float3(-0.501556456f, 0.0177121423f, 0.251872629f),
    float3(0.374140531f, 0.319204330f, 0.241872534f), float3(-0.0590139031f, -0.478005052f, 0.231971473f),
    float3(-0.273405343f, 0.383949190f, 0.222167462f), float3(0.450770080f, -0.0962548032f, 0.212458655f),
    float3(-0.388306051f, -0.228170112f, 0.202843189f), float3(0.129057318f, 0.420313597f, 0.193319306f),
    float3(0.184091657f, -0.387292564f, 0.183885276f), float3(-0.387126476f, 0.157074839f, 0.174539417f),
    float3(0.381029963f, 0.141761303f, 0.165280089f), float3(-0.179987773f, -0.351724476f, 0.156105712f),
    float3(-0.101769708f, 0.369672388f, 0.147014737f), float3(0.314644217f, -0.197496042f, 0.138005674f),
    float3(-0.353397131f, -0.0647109747f, 0.129077047f), float3(0.209305957f, 0.276438862f, 0.120227426f),
    float3(0.0311918575f, -0.332389086f, 0.111455441f), float3(-0.237673536f, 0.215107009f, 0.102759734f),
    float3(0.306815207f, 0.00185008929f, 0.0941389874f), float3(-0.214529812f, -0.198919311f, 0.0855919272f),
    float3(0.0226096008f, 0.276778072f, 0.0771173015f), float3(0.160743609f, -0.207063720f, 0.0687138960f),
    float3(-0.242221877f, 0.0413409509f, 0.0603805110f), float3(0.191877961f, 0.123688512f, 0.0521160029f),
    float3(-0.0531837195f, -0.202708483f, 0.0439192355f), float3(-0.0882051885f, 0.167358756f, 0.0357891060f),
    float3(0.156745046f, -0.0561741665f, 0.0277245473f), float3(-0.129493266f, -0.0543691069f, 0.0197245050f),
    float3(0.0454241559f, 0.0986133963f, 0.0117879556f), float3(0.0190831516f, -0.0595796332f, 0.00391389942f),
};

inline float3 layerTriple(thread const float* p)
{
    return float3(p[0], p[1], p[2]);
}

// Directional reflectance including the null draws of the widened Beckmann
// sampler. Use the original widths here, before the buried mirror floor.
inline float3 layerReflected(thread const float* p, float3 wo, float2 roughAniso,
                             const device float* film, float blend)
{
    const float ior = p[9];
    if (!film && ior == 1.f) return 0.f;
    const float3 n = layerTriple(p);
    const float oz = dot(n, wo);
    if (roughAniso.x == 0.f) return film ? filmFresnel(film, blend, oz) : float3(dielectricFresnel(abs(oz), 1.f / ior));
    if (oz <= 0.f) return 0.f;

    const float3 x = layerTriple(p + 3);
    const float2 o(dot(x, wo), dot(cross(n, x), wo));
    const float2 width = min(roughAniso.x * sqrt(float2(1.f + roughAniso.y, 1.f - roughAniso.y)), 1.f);
    const float2 alpha = max(width * width, .001f);
    const float widen = 1.2f - .2f * sqrt(oz);
    const float scale = widen * widen * brushedSmith(oz, o, alpha) / oz;
    float3 sum = 0.f;
    for (int j = 0; j < 128; ++j) {
        const float3 draw = kLayerDraws[j];
        const float2 slope = (alpha * widen) * draw.xy;
        const float length2 = 1.f + dot(slope, slope);
        const float along = dot(o, slope) + oz;
        const float twice = 2.f * along / length2;
        const float iz = twice - oz;
        if (iz <= 0.f) continue;
        const float g = brushedSmith(iz, twice * slope - o, alpha);
        const float weight = g * exp((1.f - widen * widen) * draw.z) * along;
        const float mu = along / sqrt(length2);
        sum += weight * (film ? filmFresnel(film, blend, mu) : float3(dielectricFresnel(mu, 1.f / ior)));
    }
    return saturate(sum * scale / 128.f);
}

// Add a slab over one backing. Carry the factors of the difference between
// the two backings separately. For F(x) = x/(1-a*x), F(p)-F(b) equals
// (p-b)/((1-a*p)*(1-a*b)). This avoids subtracting two nearly equal floats
// for black pigment, where LayerFlux uses a backing of only 1e-6.
inline float3 layerAdd(float3 base, float3 r, float3 t, float escape, float3 front, float3 buried,
                       thread float3& difference)
{
    const float3 pass = (1.f - r) * t;
    const float3 through = pass / max(1.f - r * base * t, 1.e-12f);
    const float3 slab = r * t + through * pass * base;
    const float3 denominator = max(1.f - (1.f - escape) * slab, 1.e-12f);
    difference *= through / denominator;
    return buried + (1.f - front) * slab * escape / denominator;
}

// Each mask selects a whole column. Its visible interface already has a
// separate lobe. Only the buried reflections contribute to backscatter.
inline void layerFlux(thread const float* table, float3 wo, thread const float2* roughAniso,
                      const device float* optical, float blend, int coated, const device float* film, float filmBlend,
                      thread const float3* buriedResponse, thread float3& back, thread float3& transmission)
{
    const int count = int(table[LT_COUNT]);
    const bool isMetal = table[LT_METAL] != 0.f;
    const float3 pigment = isMetal ? float3(1.f) : max(layerTriple(table + LT_ALBEDO), 1.e-6f);
    const float3 eta = layerTriple(table + LT_ETA);
    const float3 k = layerTriple(table + LT_K);
    const float mu = saturate(wo.z);
    const float3 bare = !isMetal ? float3(1.f) :
        optical ? filmFresnel(optical, blend, mu) : conductorFresnel(mu, eta, k);

    float3 direct[LT_LAYERS] = {};
    float cosine[LT_LAYERS];
    float gaps = 1.f;
    for (int i = 0; i < count; ++i) {
        thread const float* p = table + LT_HEADER + i * LT_STRIDE;
        if (gaps > 0.f) direct[i] = layerReflected(p, wo, roughAniso[i], i == coated ? film : nullptr, filmBlend);
        gaps *= 1.f - p[8];
        cosine[i] = p[9] == 1.f ? mu : sqrt(1.f - (1.f - mu * mu) / (p[9] * p[9]));
    }

    back = 0.f;
    transmission = gaps;
    for (int bits = 1; bits < (1 << count); ++bits) {
        float probability = 1.f;
        int slots[LT_LAYERS];
        int size = 0;
        for (int i = 0; i < count; ++i) {
            const float mask = table[LT_HEADER + i * LT_STRIDE + 8];
            const bool present = (bits & (1 << i)) != 0;
            probability *= present ? mask : 1.f - mask;
            if (present) slots[size++] = i;
        }
        if (probability == 0.f) continue;

        float3 black = 0.f, paint = pigment, difference = 1.f;
        for (int j = size - 1; j >= 0; --j) {
            const int i = slots[j];
            thread const float* p = table + LT_HEADER + i * LT_STRIDE;
            const float above = j ? table[LT_HEADER + slots[j - 1] * LT_STRIDE + 9] : 1.f;
            const float ratio = p[9] / above;
            const float f = (ratio - 1.f) / (ratio + 1.f);
            const float3 front = !j ? direct[i] : i == coated ? buriedResponse[slots[j - 1]] : float3(f * f);
            const float escape = isMetal ? 1.f : min(1.f, (1.f - f * f) / (ratio * ratio));
            const float3 depth = min(p[10] * layerTriple(p + 11), 90.f) / max(cosine[i], 1.e-6f);
            const float3 optical = p[10] * layerTriple(p + 14) * (1.f - p[17]);
            const float3 r = optical / (2.f + optical);
            const float3 t = exp(-min(depth, 90.f));
            const float3 buried = j ? front : float3(0.f);
            black = layerAdd(black, r, t, escape, front, buried, difference);
            paint = layerAdd(paint, r, t, escape, front, buried, difference);
            difference *= (1.f - front) * escape;
        }
        back += probability * black;

        // The base conductor still shades at the exterior angle.
        float3 ratio = 1.f;
        if (isMetal) {
            const float inside = cosine[slots[size - 1]];
            const float3 bent = optical ? filmFresnel(optical, blend, inside) : conductorFresnel(inside, eta, k);
            ratio = select(float3(1.f), min(bent / max(bare, 1.e-6f), 1.f), bare > 1.e-6f);
        }
        transmission += probability * ratio * saturate(difference);
    }
}
