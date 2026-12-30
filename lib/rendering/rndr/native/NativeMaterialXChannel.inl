// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

int
NativeScene::addMaterialXChannel(const rdl2::SceneObject* map, native::MapOperation operation,
                                 native::MapInstruction& op, unsigned depth,
                                 std::vector<native::MapInstruction>& program)
{
    using namespace native;
    MaterialReader read(*this, map);
    const bool disabled = read.get<rdl2::Bool>("disable", false) || std::getenv("DISABLE_MATERIALX_STUBS");
    const std::string& type = map->getSceneClass().getName();
    if (operation == MAP_MX_EXTRACT && read.binding("index")) {
        // The CPU invokes the typed integer sample function directly for this binding.
        refuse(type);
        return -1;
    }
    if (disabled && operation != MAP_MX_RGB_TO_HSV)
        return addMapInstruction(nullptr, sBlack, depth + 1, program);

    op.operation = disabled ? MAP_PASS : operation;
    if (operation == MAP_MX_COMBINE3) {
        op.colorA = addMapOperand(read, "in1", depth + 1, program);
        op.colorB = addMapOperand(read, "in2", depth + 1, program);
        op.amountInput = addMapOperand(read, "in3", depth + 1, program);
        if (op.colorA < 0 || op.colorB < 0 || op.amountInput < 0) return -1;
    } else {
        op.colorA = addMapOperand(read, "in", depth + 1, program);
        if (op.colorA < 0) return -1;
        op.colorB = op.colorA; // MAP_PASS reads both generic operands.
        if (operation == MAP_MX_EXTRACT) {
            const int index = read.get<rdl2::Int>("index", 0);
            const int last = type == "ND_extract_vector2" ? 1 : 2;
            op.lowerInput = index >= 0 && index < last ? index : last;
        }
    }
    return appendMapInstruction(program, op);
}
