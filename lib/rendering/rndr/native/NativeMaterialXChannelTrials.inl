// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

native::MapOperation materialXChannelOperation(const std::string& type)
{
    using namespace native;
    if (!nativeMapTrial("MOONRAY_NATIVE_TRIAL_MX_CHANNEL")) return MAP_LEAF;
    if (type == "ND_combine3_color3" || type == "ND_combine3_vector3") return MAP_MX_COMBINE3;
    if (type == "ND_extract_color3" || type == "ND_extract_vector3" ||
        type == "ND_extract_vector2") return MAP_MX_EXTRACT;
    if (type == "ND_rgbtohsv_color3") return MAP_MX_RGB_TO_HSV;
    return MAP_LEAF;
}

bool isMaterialXChannelOperation(native::MapOperation op)
{
    return op >= native::MAP_MX_COMBINE3 && op <= native::MAP_MX_RGB_TO_HSV;
}
