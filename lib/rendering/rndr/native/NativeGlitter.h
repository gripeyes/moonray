// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

static void nativeGlitterObjectRows(const rdl2::Geometry& geometry, float* rows)
{
    const auto& transform = geometry.getRender2Object();
    const auto& linear = transform.l;
    const auto& t = transform.p;
    const float matrix[] = {linear.vx.x, linear.vy.x, linear.vz.x, t.x,
                            linear.vx.y, linear.vy.y, linear.vz.y, t.y,
                            linear.vx.z, linear.vy.z, linear.vz.z, t.z};
    std::copy(std::begin(matrix), std::end(matrix), rows);
}

static native::GlitterData
readNativeGlitter(const MaterialReader& read, std::vector<float>& tables,
                  std::vector<native::Texture>& textures, std::vector<NativeImage>& images)
{
    native::GlitterData data{};
    data.seed = read.get<rdl2::Int>("glitter_seed", 0);
    data.space = read.get<rdl2::Int>("glitter_space", 5);
    data.layeringMode = read.get<rdl2::Int>("glitter_layering_mode", 0);
    data.debugMode = read.get<rdl2::Int>("glitter_debug_mode", 0);
    data.deformReference = read.get<rdl2::Bool>("glitter_compensate_reference_space_deformation", true);
    data.approximateSecondary = read.get<rdl2::Bool>("glitter_approximate_for_secondary_rays", true);
    data.lodQuality = read.get<rdl2::Float>("glitter_LOD_quality", .5f);
    data.orientationRandomness = read.get<rdl2::Float>("glitter_texture_orientation_randomness", .15f);
    data.mask = read.scalar("glitter", 1.f);
    data.density = read.scalar("glitter_density", 1.f);
    data.jitter = read.scalar("glitter_jitter", 1.f);
    data.hsv[0] = read.scalar("glitter_color_hue_variation", 0.f);
    data.hsv[1] = read.scalar("glitter_color_saturation_variation", 0.f);
    data.hsv[2] = read.scalar("glitter_color_value_variation", 0.f);

    const char* frequencies[] = {"glitter_style_A_frequency", "glitter_style_B_frequency"};
    const char* sizes[] = {"glitter_size_A", "glitter_size_B"};
    const char* roughnesses[] = {"glitter_roughness_A", "glitter_roughness_B"};
    const char* colors[] = {"glitter_color_A", "glitter_color_B"};
    const char* filenames[] = {"glitter_texture_A", "glitter_texture_B"};
    data.texture[0] = data.texture[1] = -1;
    unsigned textureCount = 0;
    float totalFrequency = 0.f;
    for (unsigned i = 0; i < 2; ++i) {
        const float baseFrequency = read.get<rdl2::Float>(frequencies[i], i == 0 ? 1.f : 0.f);
        data.frequency[i] = read.scalar(frequencies[i], baseFrequency);
        data.size[i] = read.scalar(sizes[i], 1.f);
        data.roughness[i] = read.get<rdl2::Float>(roughnesses[i], .14f);
        data.color[i] = read.color(colors[i], sWhite);
        const auto filename = read.get<rdl2::String>(filenames[i], "");
        if (filename.empty() || isZero(baseFrequency)) continue;

        NativeImage image;
        image.mFile = filename;
        image.mRaw = true;
        native::Texture texture{};
        texture.scaleX = texture.scaleY = texture.rotationCos = 1.f;
        texture.flags = native::TEXTURE_WRAP;
        data.texture[textureCount] = textures.size();
        data.textureCdf[textureCount++] = totalFrequency += baseFrequency;
        textures.push_back(texture);
        images.push_back(image);
    }
    if (totalFrequency > 1.f) {
        for (unsigned i = 0; i < textureCount; ++i) data.textureCdf[i] /= totalFrequency;
    }

    data.flakeRandomness = .6f * saturate(read.get<rdl2::Float>("glitter_randomness", .5f));
    noise::Worley worley(data.seed, native::kGlitterTableSize,
                        ispc::NOISE_WORLEY_V2, ispc::NOISE_WORLEY_DIST_LINEAR,
                        data.flakeRandomness, true, true, false);
    const auto& noise = *worley.getIspcWorley();
    data.tables = tables.size();
    tables.reserve(tables.size() + 7 * native::kGlitterTableSize +
                   native::kGlitterProbabilityCount + native::kGlitterStyleTableSize);
    for (unsigned i = 0; i < native::kGlitterTableSize; ++i) {
        tables.push_back(float(noise.mNoise->mPermutationTable[i]));
    }
    for (unsigned i = 0; i < native::kGlitterTableSize; ++i) {
        tables.insert(tables.end(), {noise.mPointsX[i], noise.mPointsY[i], noise.mPointsZ[i]});
    }
    for (unsigned i = 0; i < native::kGlitterTableSize; ++i) {
        tables.insert(tables.end(), {noise.mNormalsX[i], noise.mNormalsY[i], noise.mNormalsZ[i]});
    }
    tables.insert(tables.end(), noise.mPointProbHigh, noise.mPointProbHigh + native::kGlitterProbabilityCount);
    scene_rdl2::util::Random random(data.seed + 100);
    for (unsigned i = 0; i < native::kGlitterStyleTableSize; ++i) tables.push_back(random.getNextFloat());
    return data;
}
