// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

/// @file NativeRenderer.h
/// Renders with whole light paths on the GPU: camera rays, intersection,
/// textures, materials, lights and the picture itself.

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace moonray {
namespace pbr { class TLState; }
namespace rndr {

class Film;
struct FrameState;

class NativeRenderer
{
public:
    NativeRenderer();
    ~NativeRenderer();

    /// Hands the scene to the GPU, only what changed. False when this frame has
    /// to run in XPU mode, and then getObstacle() says why.
    bool begin(const FrameState& fs, const std::function<bool()>& cancelled);

    /// A pixel to render and the samples it already has
    struct Pixel { unsigned x, y, samples; };

    /// Adds samples to pixels and puts them in the film. False when cancelled
    /// or the GPU failed. A failed pass leaves the film as it was.
    /// A sample map supplies a shared differential count for the pixels in this pass.
    bool renderPass(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels, unsigned samples,
                    const std::function<bool()>& cancelled, unsigned differentialSamples = 0);

    bool hasDeepVolume() const;
    bool renderDeepVolume(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels,
                          unsigned samples, pbr::TLState* tls, const std::function<bool()>& cancelled);

    const std::string& getObstacle() const;
    /// begin() returned false only because the GPU programs are still being made
    bool isPreparing() const;
    bool hasFailed() const;
    std::string getSummary() const;

private:
    struct DeepVolumePass;
    bool renderPassImpl(const FrameState& fs, Film& film, const std::vector<Pixel>& pixels, unsigned samples,
                        const std::function<bool()>& cancelled, unsigned differentialSamples,
                        const DeepVolumePass* volumePass);

    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

} // namespace rndr
} // namespace moonray
