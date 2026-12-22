// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "cynsdf/vk/shader_source.hpp"
#include "cynsdf/vk/vk_session.hpp"

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/headless_host.hpp>
#include <doctest/doctest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace cynsdf_test {

template <typename T>
cynnl::vk::GpuBuffer hostBuffer(const cynnl::vk::VkContext& ctx, std::span<const T> data) {
    auto buffer = cynnl::vk::GpuBuffer::create(
        ctx, data.size_bytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    REQUIRE(buffer.ok());
    REQUIRE(buffer.value().uploadHost(data.data(), data.size_bytes()).ok());
    return std::move(buffer.value());
}

template <typename T>
std::vector<T> readBack(const cynnl::vk::GpuBuffer& buffer, size_t count) {
    std::vector<T> out(count);
    REQUIRE(buffer.downloadHost(out.data(), count * sizeof(T)).ok());
    return out;
}

// Replaces the built-in program `name` with a test kernel from tests/vulkan/shaders.
inline void useTestKernel(cynsdf::vk::SpirvLibrary& library, const char* name, const char* testKernel) {
    const auto path = std::filesystem::path(CYNSDF_TEST_SPIRV_DIR) / (std::string(testKernel) + ".spv");
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    REQUIRE(library.addBytes(name, std::as_bytes(std::span(bytes))).ok());
}

} // namespace cynsdf_test
