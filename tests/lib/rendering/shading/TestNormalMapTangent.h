// Copyright 2026 DreamWorks Animation LLC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cppunit/extensions/HelperMacros.h>
#include <cppunit/TestFixture.h>

namespace moonray {
namespace shading {

class TestNormalMapTangent : public CppUnit::TestFixture
{
public:
    CPPUNIT_TEST_SUITE(TestNormalMapTangent);
    CPPUNIT_TEST(testTextureSides);
    CPPUNIT_TEST(testAuthored);
    CPPUNIT_TEST_SUITE_END();

    void testTextureSides();
    void testAuthored();
};

} // namespace shading
} // namespace moonray
