// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addChannelMap(const rdl2::SceneObject* map, native::MapInstruction& op,
                           unsigned depth, std::vector<native::MapInstruction>& program)
{
    using namespace native;
    const auto& type = map->getSceneClass().getName();
    const MaterialReader read(*this, map);
    if (type == "RgbToFloatMap") {
        op.operation = MAP_MONO_COLOR;
        op.lowerInput = read.get<rdl2::Int>("mode", 5);
        if (op.lowerInput < 0 || op.lowerInput > 7) {
            refuse(type);
            return -1;
        }
        op.colorA = addMapOperand(read, "input", depth + 1, program);
        return op.colorA < 0 ? -1 : appendMapInstruction(program, op);
    }

    const bool vector2 = type == "ND_combine2_vector2";
    if (vector2 && (read.get<rdl2::Bool>("disable", false) || std::getenv("DISABLE_MATERIALX_STUBS")))
        return addMapInstruction(nullptr, sBlack, depth + 1, program);

    // evalFloat multiplies an authored value by the average of its bound
    // color. Keep the order when averaging mixed-sign or HDR colors.
    const auto channel = [&](const char* name, float fallback, float& factor) {
        factor = name ? read.get<rdl2::Float>(name, fallback) : 0.f;
        const auto* binding = name && !isZero(factor) ? read.binding(name) : nullptr;
        return addMapInstruction(binding, sWhite, depth + 1, program);
    };
    op.operation = MAP_CHANNEL_COLOR;
    op.colorA = channel(vector2 ? "in1" : "R", vector2 ? 0.f : 1.f, op.thresholdMin);
    op.colorB = channel(vector2 ? "in2" : "G", vector2 ? 0.f : 1.f, op.thresholdMax);
    op.amountInput = channel(vector2 ? nullptr : "B", 1.f, op.amount);
    if (op.colorA < 0 || op.colorB < 0 || op.amountInput < 0) return -1;
    return appendMapInstruction(program, op);
}
