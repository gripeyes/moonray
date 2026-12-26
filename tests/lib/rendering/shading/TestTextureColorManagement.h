// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <OpenColorIO/OpenColorIO.h>
#include <cppunit/extensions/HelperMacros.h>
#include <cppunit/TestFixture.h>

#include <string>

namespace moonray {
namespace shading {

class TestTextureColorManagement : public CppUnit::TestFixture
{
public:
    void setUp() override;
    void tearDown() override;

    CPPUNIT_TEST_SUITE(TestTextureColorManagement);
    CPPUNIT_TEST(testExplicitNameAndAlias);
    CPPUNIT_TEST(testAutoAndDataBypass);
    CPPUNIT_TEST(testRenderingTargetPolicy);
    CPPUNIT_TEST(testFallbacks);
    CPPUNIT_TEST_SUITE_END();

    void testExplicitNameAndAlias();
    void testAutoAndDataBypass();
    void testRenderingTargetPolicy();
    void testFallbacks();

private:
    OCIO_NAMESPACE::ConstConfigRcPtr mPreviousConfig;
    std::string mPreviousOcio;
    bool mHadOcio = false;
};

} // namespace shading
} // namespace moonray
