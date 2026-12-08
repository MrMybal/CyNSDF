// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/vk/shader_source.hpp"

#include <cynnl/vk/shader_source.hpp>

#if CYNSDF_EMBEDDED_SPIRV
#include "cynsdf_builtin_spirv.hpp"
#endif

#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace cynsdf::vk {

namespace {

constexpr SpirvProgramInfo kPrograms[] = {
#define CYNSDF_PROGRAM(name, src, entry, prof, caps, defs) { #name, src, entry, prof, caps, defs },
#include "programs.inc"
#undef CYNSDF_PROGRAM
};

} // namespace

std::span<const SpirvProgramInfo> spirvPrograms() noexcept {
    return kPrograms;
}

const SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) {
            return &p;
        }
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
#if CYNSDF_EMBEDDED_SPIRV
    return true;
#else
    return false;
#endif
}

std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept {
#if CYNSDF_EMBEDDED_SPIRV
    for (const auto& b : detail::kBuiltinSpirv) {
        if (name == b.name) {
            return b.words;
        }
    }
#else
    (void)name;
#endif
    return {};
}

struct SpirvLibrary::Impl {
    std::map<std::string, std::vector<uint32_t>, std::less<>> programs;
};

SpirvLibrary::SpirvLibrary() : impl_(std::make_unique<Impl>()) {}
SpirvLibrary::~SpirvLibrary() = default;
SpirvLibrary::SpirvLibrary(SpirvLibrary&&) noexcept = default;
SpirvLibrary& SpirvLibrary::operator=(SpirvLibrary&&) noexcept = default;

Status SpirvLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    if (!findSpirvProgram(name)) {
        return Status::error(StatusCode::InvalidArgument, "Unknown CyNSDF SPIR-V program: " + std::string(name));
    }
    if (auto st = cynnl::vk::validateSpirv(words, name); !st.ok()) {
        return st;
    }
    impl_->programs[std::string(name)] = std::vector<uint32_t>(words.begin(), words.end());
    return Status::success();
}

Status SpirvLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.empty() || (bytes.size() % sizeof(uint32_t)) != 0u) {
        return Status::error(StatusCode::InvalidFormat, "SPIR-V byte size must be a non-zero multiple of 4");
    }
    std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}

Result<uint32_t> SpirvLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::map<std::string, std::vector<uint32_t>, std::less<>> loaded;
    for (const auto& info : kPrograms) {
        const auto filePath = directory / (std::string(info.name) + ".spv");
        std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (requireAll) {
                return Status::error(StatusCode::IoError, "Missing required CyNSDF SPIR-V: " + filePath.string());
            }
            continue;
        }
        const auto sz = ifs.tellg();
        if (sz <= 0 || (static_cast<size_t>(sz) % 4u) != 0u) {
            return Status::error(StatusCode::InvalidFormat, "Invalid SPIR-V file size: " + filePath.string());
        }
        ifs.seekg(0);
        std::vector<uint32_t> words(static_cast<size_t>(sz) / 4u);
        if (!ifs.read(reinterpret_cast<char*>(words.data()), sz)) {
            return Status::error(StatusCode::IoError, "Failed to read SPIR-V: " + filePath.string());
        }
        if (auto st = cynnl::vk::validateSpirv(words, info.name); !st.ok()) {
            return st;
        }
        loaded.emplace(info.name, std::move(words));
    }
    for (auto& [k, v] : loaded) {
        impl_->programs[k] = std::move(v);
    }
    return static_cast<uint32_t>(loaded.size());
}

std::span<const uint32_t> SpirvLibrary::spirv(std::string_view name) const {
    if (!impl_) return {};
    auto it = impl_->programs.find(name);
    if (it == impl_->programs.end()) return {};
    return it->second;
}

uint32_t SpirvLibrary::size() const noexcept {
    return impl_ ? static_cast<uint32_t>(impl_->programs.size()) : 0u;
}

void SpirvLibrary::clear() noexcept {
    if (impl_) impl_->programs.clear();
}

} // namespace cynsdf::vk
