// SPDX-License-Identifier: Apache-2.0
#pragma once

// Hex layout and tile weights follow Moonshine's projection/HexTiling.h.
struct HexTile
{
    float s, t;           // where to look up the texture
    float cosine, sine;   // rotation from the surface to the texture
    float weight;         // the three weights add up to one
};

inline unsigned int
hexHash(unsigned int x)
{
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

inline float
hexRandom(unsigned int x)
{
    return (float)(int)(hexHash(x) >> 8) * 5.9604645e-8f;
}

// Schlick's gain. One half keeps the weight, lower values sharpen the seams.
inline float
hexGain(float x, float falloff)
{
    const float a = (1.f / falloff - 2.f) * (1.f - 2.f * x);
    return x < 0.5f ? x / (a + 1.f) : (a - x) / (a - 1.f);
}

// The weights depend on position only, so color, roughness and normal maps
// with the same seed stay aligned.
inline void
hexTiles(float s, float t, int seed, float rotation, float offset, float falloff, thread HexTile* tiles)
{
    // Skew into a grid of triangles whose corners are the tile centers.
    const float size = 3.46410162f;
    const float x = size * (s - 0.57735027f * t);
    const float y = size * 1.15470054f * t;
    const float cellX = floor(x);
    const float cellY = floor(y);
    const float fx = x - cellX;
    const float fy = y - cellY;
    const float upper = fx + fy > 1.f ? 1.f : 0.f;
    const float side = 1.f - 2.f * upper;

    float total = 0.f;
    for (int i = 0; i < 3; ++i) {
        // Corners: the one at the right angle, then its neighbors in x and y.
        const float cornerX = i == 1 ? 1.f - upper : upper;
        const float cornerY = i == 2 ? 1.f - upper : upper;
        const float dx = side * (fx - upper);
        const float dy = side * (fy - upper);
        const float near = max(0.f, i == 0 ? 1.f - dx - dy : (i == 1 ? dx : dy));
        const float cube = near * near * near;
        tiles[i].weight = cube * cube * near;
        total += tiles[i].weight;

        const float idX = cellX + cornerX;
        const float idY = cellY + cornerY;
        const unsigned int id = hexHash(hexHash(hexHash((unsigned int)seed) + (unsigned int)(int)idX) +
                                        (unsigned int)(int)idY);
        const float angle = 6.28318531f * rotation * (hexRandom(id + 1u) - 0.5f);
        tiles[i].cosine = cos(angle);
        tiles[i].sine = sin(angle);

        const float centerS = (idX + 0.5f * idY) / size;
        const float centerT = 0.86602540f * idY / size;
        const float u = s - centerS;
        const float v = t - centerT;
        tiles[i].s = tiles[i].cosine * u - tiles[i].sine * v + centerS + offset * hexRandom(id + 2u);
        tiles[i].t = tiles[i].sine * u + tiles[i].cosine * v + centerT + offset * hexRandom(id + 3u);
    }

    // Fade out tiles that cannot be seen to save their lookups.
    float kept = 0.f;
    for (int i = 0; i < 3; ++i) {
        tiles[i].weight = max(0.f, hexGain(tiles[i].weight / total, falloff) - 0.002f);
        kept += tiles[i].weight;
    }
    for (int i = 0; i < 3; ++i) tiles[i].weight = tiles[i].weight / kept;
}



inline float3 projectVector(const device float* matrix, float3 v)
{
    return float3(dot(v, float3(matrix[0], matrix[1], matrix[2])),
                  dot(v, float3(matrix[4], matrix[5], matrix[6])),
                  dot(v, float3(matrix[8], matrix[9], matrix[10])));
}

inline float2 triplanarFace(float3 p, int axis, bool positive)
{
    const float sign = positive ? 1.f : -1.f;
    if (axis == 0) return float2(-sign * p.z, -p.y);
    if (axis == 1) return float2(p.x, sign * p.z);
    return float2(sign * p.x, -p.y);
}

inline float2 transformFace(const device float* matrix, float2 v)
{
    return float2(dot(v, float2(matrix[0], matrix[1])), dot(v, float2(matrix[3], matrix[4])));
}

inline float2 rotateTile(float2 v, thread const HexTile& tile)
{
    return float2(tile.cosine * v.x - tile.sine * v.y, tile.sine * v.x + tile.cosine * v.y);
}

inline float3 sampleTriplanar(const device Tile* tiles, const device Texture& texture,
                              float2 st, float2 dx, float2 dy)
{
    // The DSO's UV already uses the OIIO top-left origin. Unlike ImageMap,
    // a triplanar lookup must not flip t after its face transform.
    constexpr sampler repeat(coord::normalized, address::repeat, filter::linear,
                             mip_filter::linear, max_anisotropy(4));
    constexpr sampler edge(coord::normalized, address::clamp_to_edge, filter::linear,
                           mip_filter::linear, max_anisotropy(4));
    const gradient2d footprint(dx, dy);
    const float3 rgb = (texture.flags & TEXTURE_WRAP)
        ? tiles[texture.firstTile].image.sample(repeat, st, footprint).xyz
        : tiles[texture.firstTile].image.sample(edge, st, footprint).xyz;
    return (texture.flags & TEXTURE_POST_FILTER_GAMMA) ? pow(max(rgb, 0.f), float3(2.2f)) : rgb;
}

inline float3 evaluateTriplanar(const device Frame& frame, const device Tile* tiles,
                               const device MapInstruction& op, thread const GraphContext& ctx,
                               thread const float3* results)
{
    const device float* data = frame.curves + op.input.texture;
    const bool explicitInput = op.lowerInput == TRIPLANAR_EXPLICIT;
    const float3 p = explicitInput ? results[op.colorA] : ctx.position;
    const float3 n = explicitInput ? results[op.colorB] : ctx.normal;
    const device float* rows = data + TRIPLANAR_NORMAL;
    const float3 projectorN(dot(n, float3(rows[0], rows[1], rows[2])),
                            dot(n, float3(rows[3], rows[4], rows[5])),
                            dot(n, float3(rows[6], rows[7], rows[8])));
    const float3 normal = normalize(projectorN);
    float3 weight = pow(abs(normal), float3(data[TRIPLANAR_BLEND_POWER]));
    const float total = weight.x + weight.y + weight.z;
    const float3 position = projectVector(data, p) + float3(data[3], data[7], data[11]);
    if (!(total > 0.f) || !all(isfinite(position))) {
        const device float* fatal = data + TRIPLANAR_FATAL_COLOR;
        return float3(fatal[0], fatal[1], fatal[2]);
    }
    weight /= total;

    float3 dx(0.f), dy(0.f);
    if (!explicitInput && ctx.hit) {
        // Intersect native ray cone offsets with the geometric tangent plane.
        const float width = max(ctx.footprint.x * length(ctx.dpds), ctx.footprint.y * length(ctx.dpdt));
        const Basis ray = basisAround(ctx.wo);
        const float cosine = dot(ctx.geometric, ctx.wo);
        const float3 travel = ctx.wo * copysign(1.f / max(abs(cosine), 1e-3f), cosine);
        dx = projectVector(data, width * (ray.x - travel * dot(ray.x, ctx.geometric)));
        dy = projectVector(data, width * (ray.y - travel * dot(ray.y, ctx.geometric)));
    }

    float3 result(0.f);
    for (int axis = 0; axis < 3; ++axis) {
        if (weight[axis] < .0005f) continue;
        const bool positive = normal[axis] > 0.f;
        const int index = axis + (positive ? 0 : 3);
        const int textureFace = index % op.upperInput;
        const device float* face = data + TRIPLANAR_FIRST_FACE + textureFace * TRIPLANAR_FACE_SIZE;
        const int textureIndex = int(face[TRIPLANAR_FACE_TEXTURE]);
        if (textureIndex < 0) continue;
        const device Texture& texture = frame.textures[textureIndex];
        const float2 st = transformFace(face, triplanarFace(position, axis, positive)) + float2(face[2], face[5]);
        float2 sx = triplanarFace(dx, axis, positive), sy = triplanarFace(dy, axis, positive);
        if (op.flags & MAP_TRIPLANAR_HEX) {
            sx = transformFace(face, sx);
            sy = transformFace(face, sy);
            HexTile hex[3];
            hexTiles(st.x, st.y, int(uint(op.amountInput) + uint(index)), data[TRIPLANAR_HEX_ROTATION],
                     data[TRIPLANAR_HEX_OFFSET], data[TRIPLANAR_HEX_FALLOFF], hex);
            for (int i = 0; i < 3; ++i) {
                if (hex[i].weight > 0.f) {
                    result += weight[axis] * hex[i].weight * sampleTriplanar(
                        tiles, texture, float2(hex[i].s, hex[i].t), rotateTile(sx, hex[i]), rotateTile(sy, hex[i]));
                }
            }
        } else {
            // The CPU's non-hex path reverses t in the position, but
            // retains the opposite differential sign before the 2D transform.
            sx.y = -sx.y;
            sy.y = -sy.y;
            result += weight[axis] * sampleTriplanar(tiles, texture, st,
                                                    transformFace(face, sx), transformFace(face, sy));
        }
    }
    return result;
}
