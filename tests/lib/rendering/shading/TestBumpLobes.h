// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cppunit/extensions/HelperMacros.h>
#include <cppunit/TestFixture.h>

namespace moonray {
namespace shading {

class TestBumpLobes : public CppUnit::TestFixture
{
public:
    CPPUNIT_TEST_SUITE(TestBumpLobes);
    CPPUNIT_TEST(testNormalFacets);
    CPPUNIT_TEST(testDirectional);
    CPPUNIT_TEST_SUITE_END();

    void testNormalFacets();
    void testDirectional();
};

} // namespace shading
} // namespace moonray
