// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "NativeRenderer.h"

#include <algorithm>
#include <map>

namespace moonray {
namespace rndr {

// Each group shares the same total count and consequently the same ray differentials.
template <typename Limit, typename Submit>
bool renderNativeSampleMapPass(const std::vector<NativeRenderer::Pixel>& pixels, unsigned samples,
                               const Limit& limit, const Submit& submit, size_t& rendered)
{
    std::map<unsigned, std::vector<NativeRenderer::Pixel>> groups;
    for (const auto& pixel : pixels) {
        const unsigned total = limit(pixel);
        if (pixel.samples < total) groups[total].push_back(pixel);
    }

    for (const auto& [total, group] : groups) {
        const unsigned batch = std::min(samples, total - group.front().samples);
        if (!submit(group, batch, total)) return false;
        rendered += group.size() * batch;
    }
    return true;
}

} // namespace rndr
} // namespace moonray
