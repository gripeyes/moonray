// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#include "TestTextureColorManagement.h"

#include <moonray/rendering/shading/TextureColorManagement.h>

#include <OpenColorIO/OpenColorTransforms.h>

#include <cstdlib>

namespace OCIO = OCIO_NAMESPACE;

CPPUNIT_TEST_SUITE_REGISTRATION(moonray::shading::TestTextureColorManagement);

namespace moonray {
namespace shading {

void
TestTextureColorManagement::setUp()
{
    const char* ocio = std::getenv("OCIO");
    mHadOcio = ocio != nullptr;
    mPreviousOcio = ocio ? ocio : "";
    mPreviousConfig = OCIO::GetCurrentConfig();

    OCIO::ConfigRcPtr config = OCIO::Config::Create();
    config->setMajorVersion(2);
    config->setMinorVersion(0);

    OCIO::ColorSpaceRcPtr input = OCIO::ColorSpace::Create(OCIO::REFERENCE_SPACE_SCENE);
    input->setName("ColorInput");
    input->addAlias("input_alias");
    OCIO::MatrixTransformRcPtr scale = OCIO::MatrixTransform::Create();
    const double matrix[16] = {
        2.0, 0.0, 0.0, 0.0,
        0.0, 2.0, 0.0, 0.0,
        0.0, 0.0, 2.0, 0.0,
        0.0, 0.0, 0.0, 1.0};
    scale->setMatrix(matrix);
    input->setTransform(scale, OCIO::COLORSPACE_DIR_TO_REFERENCE);
    config->addColorSpace(input);

    OCIO::ColorSpaceRcPtr render = OCIO::ColorSpace::Create(OCIO::REFERENCE_SPACE_SCENE);
    render->setName("RenderSpace");
    config->addColorSpace(render);

    OCIO::ColorSpaceRcPtr data = OCIO::ColorSpace::Create(OCIO::REFERENCE_SPACE_SCENE);
    data->setName("UtilityData");
    data->setIsData(true);
    config->addColorSpace(data);

    config->setRole(OCIO::ROLE_SCENE_LINEAR, "RenderSpace");
    config->setRole(OCIO::ROLE_RENDERING, "RenderSpace");
    config->setRole(OCIO::ROLE_DEFAULT, "RenderSpace");
    config->setRole(OCIO::ROLE_DATA, "UtilityData");
    config->addDisplayView("unit-test-display", "Raw", "RenderSpace", "");

    OCIO::FileRulesRcPtr rules = OCIO::FileRules::Create();
    rules->insertRule(0, "color files", "ColorInput", "*color*", "*");
    rules->setDefaultRuleColorSpace("UtilityData");
    config->setFileRules(rules);
    config->validate();

    setenv("OCIO", "unit-test-config", 1);
    unsetenv("MOONRAY_OCIO_RENDERING_COLOR_SPACE");
    OCIO::SetCurrentConfig(config);
}

void
TestTextureColorManagement::tearDown()
{
    OCIO::SetCurrentConfig(mPreviousConfig);
    if (mHadOcio) setenv("OCIO", mPreviousOcio.c_str(), 1);
    else unsetenv("OCIO");
    unsetenv("MOONRAY_OCIO_RENDERING_COLOR_SPACE");
}

void
TestTextureColorManagement::testExplicitNameAndAlias()
{
    using namespace texture_color_management;
    ProcessorResult named = createTextureProcessor("albedo.tx", "ColorInput");
    ProcessorResult alias = createTextureProcessor("albedo.tx", "input_alias");
    CPPUNIT_ASSERT(named.mProcessor);
    CPPUNIT_ASSERT(alias.mProcessor);
    CPPUNIT_ASSERT(!named.mUseLegacyFallback);

    float rgba[4] = {0.1f, 0.2f, 0.3f, 0.625f};
    applyProcessor(reinterpret_cast<intptr_t>(named.mProcessor.get()), rgba);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.2, rgba[0], 1.0e-6);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.4, rgba[1], 1.0e-6);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.6, rgba[2], 1.0e-6);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.625, rgba[3], 1.0e-6);
}

void
TestTextureColorManagement::testAutoAndDataBypass()
{
    using namespace texture_color_management;
    ProcessorResult automatic = createTextureProcessor("asset_color.tx", "auto");
    CPPUNIT_ASSERT(automatic.mProcessor);
    CPPUNIT_ASSERT(automatic.mDiagnostic.find("method=file-rule") != std::string::npos);

    for (const char* token : {"scene_linear", "raw"}) {
        const auto identity = createTextureProcessor("bake.tx", token, "RenderSpace");
        CPPUNIT_ASSERT(!identity.mProcessor && !identity.mUseLegacyFallback);
    }
    const auto data = createTextureProcessor("bake.tx", "raw", "ColorInput");
    CPPUNIT_ASSERT(!data.mProcessor && !data.mUseLegacyFallback);
    const auto mismatch = createTextureProcessor("bake.tx", "scene_linear", "ColorInput");
    CPPUNIT_ASSERT(mismatch.mProcessor && !mismatch.mUseLegacyFallback);
    float pixels[] = {0.1f, 0.2f, 0.3f, 0.625f};
    mismatch.mProcessor->applyRGB(pixels);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.2, pixels[0], 1.0e-6);
    CPPUNIT_ASSERT_DOUBLES_EQUAL(0.625, pixels[3], 1.0e-6);

    for (const char* token : {"raw", "data", "UtilityData"}) {
        ProcessorResult bypass = createTextureProcessor("roughness.tx", token);
        CPPUNIT_ASSERT(!bypass.mProcessor);
        CPPUNIT_ASSERT(!bypass.mUseLegacyFallback);
    }
}

void
TestTextureColorManagement::testRenderingTargetPolicy()
{
    using namespace texture_color_management;

    // A data space is never a valid renderer working space. The resolver must
    // continue through the role chain rather than constructing a data-to-color
    // processor.
    setenv("MOONRAY_OCIO_RENDERING_COLOR_SPACE", "UtilityData", 1);
    ProcessorResult dataTarget = createTextureProcessor("albedo.tx", "ColorInput");
    CPPUNIT_ASSERT(dataTarget.mProcessor);
    CPPUNIT_ASSERT(!dataTarget.mUseLegacyFallback);
    CPPUNIT_ASSERT(dataTarget.mDiagnostic.find("target=\"RenderSpace\"") !=
                   std::string::npos);
    CPPUNIT_ASSERT(dataTarget.mDiagnostic.find("targetMethod=role:rendering") !=
                   std::string::npos);

    // An authored name or alias takes precedence and may intentionally make
    // the texture transform an identity.
    setenv("MOONRAY_OCIO_RENDERING_COLOR_SPACE", "input_alias", 1);
    ProcessorResult authoredTarget = createTextureProcessor("albedo.tx", "ColorInput");
    CPPUNIT_ASSERT(!authoredTarget.mProcessor);
    CPPUNIT_ASSERT(!authoredTarget.mUseLegacyFallback);
    CPPUNIT_ASSERT(authoredTarget.mDiagnostic.find("method=identity") !=
                   std::string::npos);
}

void
TestTextureColorManagement::testFallbacks()
{
    using namespace texture_color_management;
    ProcessorResult unresolved = createTextureProcessor("old.tx", "not-a-space");
    CPPUNIT_ASSERT(!unresolved.mProcessor);
    CPPUNIT_ASSERT(unresolved.mUseLegacyFallback);
    CPPUNIT_ASSERT(unresolved.mDiagnostic.find("explicit:unresolved") != std::string::npos);

    unsetenv("OCIO");
    for (const char* token : {"Raw", " data ", "NONE"}) {
        const auto data = createTextureProcessor("mask.png", token);
        CPPUNIT_ASSERT(!data.mProcessor);
        CPPUNIT_ASSERT(!data.mUseLegacyFallback);
    }
    ProcessorResult unavailable = createTextureProcessor("old.tx", "auto");
    CPPUNIT_ASSERT(!unavailable.mProcessor);
    CPPUNIT_ASSERT(unavailable.mUseLegacyFallback);
    CPPUNIT_ASSERT(unavailable.mDiagnostic.find("OCIO is unset") != std::string::npos);
}

} // namespace shading
} // namespace moonray
