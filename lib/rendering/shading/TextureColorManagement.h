// Copyright 2023-2024 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <OpenColorIO/OpenColorIO.h>

#include <string>

namespace OCIO = OCIO_NAMESPACE;

namespace moonray {
namespace shading {
namespace texture_color_management {
bool isAuto(const std::string& token);
bool isSceneLinear(const std::string& token);

// TIFF-backed TX files can discard custom attributes but preserve the description.
template <class Spec>
std::string bakedColorSpace(const Spec& spec)
{
    const std::string space(spec.get_string_attribute("automated_texture_builder:baked_color_space"));
    if (!space.empty()) return space;
    const std::string description(spec.get_string_attribute("ImageDescription"));
    constexpr char marker[] = "ATB_MOONRAY_BAKED_COLOR_SPACE[";
    auto start = description.find(marker);
    if (start == std::string::npos) return {};
    start += sizeof(marker) - 1;
    const auto end = description.find(']', start);
    return end == std::string::npos ? std::string() : description.substr(start, end - start);
}


struct ProcessorResult
{
    OCIO::ConstCPUProcessorRcPtr mProcessor;
    std::string mDiagnostic;
    bool mUseLegacyFallback = false;
};

ProcessorResult createTextureProcessor(const std::string& filename,
                                       const std::string& sourceColorSpace);

ProcessorResult createTextureProcessor(const std::string& filename,
                                       const std::string& sourceColorSpace,
                                       const std::string& bakedColorSpace);

void applyProcessor(intptr_t processorPtr, float* rgba);

} // namespace texture_color_management
} // namespace shading
} // namespace moonray
