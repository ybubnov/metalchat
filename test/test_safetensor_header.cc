// SPDX-License-Identifier: GPL-3.0-or-later

#include <sstream>
#include <stdexcept>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>

#include <metalchat/safetensor.h>


using namespace metalchat;


TEST_CASE("Open a safetensor document with an empty JSON object", "[safetensor]")
{
    // Eight little-endian bytes encode the length of the padded JSON header.
    std::string bytes("\x08\0\0\0\0\0\0\0", 8);
    bytes += "{}      ";
    std::istringstream input(bytes);

    auto doc = safetensor_document::open(input, random_memory_allocator<void>{});
    REQUIRE(doc.begin() == doc.end());
}


TEST_CASE("Reject a truncated safetensor header length", "[safetensor]")
{
    std::istringstream input(std::string(4, '\0'));
    random_memory_allocator<void> alloc;

    REQUIRE_THROWS_MATCHES(
        safetensor_document::open(input, alloc), std::runtime_error,
        Catch::Matchers::Message("safetensor_document: header size is corrupted, read 4 != 8")
    );
}


TEST_CASE("Reject a truncated safetensor JSON header", "[safetensor]")
{
    std::string bytes("\x08\0\0\0\0\0\0\0", 8);
    bytes += "{}";
    std::istringstream input(bytes);
    random_memory_allocator<void> alloc;

    REQUIRE_THROWS_MATCHES(
        safetensor_document::open(input, alloc), std::runtime_error,
        Catch::Matchers::Message("safetensor_document: header is corrupted, read 2 != 8")
    );
}
