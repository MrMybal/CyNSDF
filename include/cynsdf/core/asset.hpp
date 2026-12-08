// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cynsdf/core/coarse_grid.hpp"
#include "cynsdf/core/types.hpp"

#include <cynnl/core/network.hpp>

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace cynsdf {

// ---------------------------------------------------------------------------
// .cynsdf Binary Format (v1, little-endian, 64-byte aligned sections, CRC32)
//
// Zero Vulkan dependency in cynsdf::core.
// Sections:
//   META : SdfAssetMeta (world bounds, isotropic domain, preset, narrow band, eikonal step)
//   CGRD : CoarseGrid3D (dimensions, error margin, packed FP16 voxel array)
//   CNNL : Embedded .cynnl network image produced by cynnl::serializeNetwork()
//   METR : BakeMetrics (surface MAE/RMSE/Max, Eikonal error, compression ratios)
// ---------------------------------------------------------------------------
inline constexpr uint32_t kCynsdfFormatVersion = 1u;
inline constexpr uint64_t kCynsdfSectionAlignment = 64ull;
inline constexpr uint64_t kCynsdfMaxFileSize = 1ull << 30; // 1 GiB

// Reference uncompressed dense FP16 3D SDF grid byte sizes for compression ratios.
inline constexpr uint64_t kDenseGrid256Fp16Bytes = 256ull * 256ull * 256ull * 2ull; // 32 MiB
inline constexpr uint64_t kDenseGrid512Fp16Bytes = 512ull * 512ull * 512ull * 2ull; // 256 MiB

enum class CynsdfFileFlags : uint32_t {
    None          = 0u,
    HasCoarseGrid = 1u << 0,
    HasMetrics    = 1u << 1,
    Default       = HasCoarseGrid | HasMetrics
};

[[nodiscard]] constexpr CynsdfFileFlags operator|(CynsdfFileFlags a, CynsdfFileFlags b) noexcept {
    return static_cast<CynsdfFileFlags>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
[[nodiscard]] constexpr bool hasFlag(CynsdfFileFlags flags, CynsdfFileFlags bit) noexcept {
    return (static_cast<uint32_t>(flags) & static_cast<uint32_t>(bit)) != 0u;
}

struct CynsdfFileHeader {
    char magic[8];           // "CYNSDF\0\n"
    uint32_t formatVersion;  // 1
    uint32_t flags;          // CynsdfFileFlags
    uint32_t sectionCount;
    uint32_t headerSize;     // 64
    uint64_t totalFileSize;
    uint32_t payloadCrc32;   // IEEE 802.3 CRC32 of [headerSize .. totalFileSize)
    uint32_t headerCrc32;    // IEEE 802.3 CRC32 of [0 .. 36)
    uint8_t reserved[24];
};
static_assert(sizeof(CynsdfFileHeader) == 64, "CynsdfFileHeader must be 64 bytes");

struct CynsdfSectionEntry {
    char tag[4];             // META, CGRD, CNNL, METR
    uint32_t flags;
    uint64_t offset;         // 64-byte aligned
    uint64_t byteSize;
    uint32_t crc32;
    uint32_t reserved;
};
static_assert(sizeof(CynsdfSectionEntry) == 32, "CynsdfSectionEntry must be 32 bytes");

struct BakeMetrics {
    float surfaceMaeNorm = 0.0f;       // Mean absolute error near surface (normalized domain units)
    float surfaceRmseNorm = 0.0f;      // Root mean square error near surface (normalized)
    float surfaceMaxErrNorm = 0.0f;    // Max absolute error near surface (normalized)
    float volumeMaeNorm = 0.0f;        // Mean absolute error across full volume (normalized)
    float eikonalMeanAbsErr = 0.0f;    // Mean | ||grad sdf|| - 1 |
    float normalMeanAngleDeg = 0.0f;   // Mean angular error of tetrahedral normals near surface (degrees)
    uint32_t trainingSteps = 0;
    float bakeTimeMs = 0.0f;
    uint64_t serializedBytes = 0;
    float compressionVs256Fp16 = 0.0f; // kDenseGrid256Fp16Bytes / serializedBytes
    float compressionVs512Fp16 = 0.0f; // kDenseGrid512Fp16Bytes / serializedBytes
};

struct SdfAssetMeta {
    SdfDomain domain{};
    SdfPreset preset = SdfPreset::Balanced;
    float narrowBandNorm = 0.06f;      // Narrow band around surface where MLP is always evaluated
    float eikonalStepNorm = 0.0025f;   // Default tetrahedral normal finite-diff step in normalized coords
    uint32_t flags = 0;
};

struct SdfAsset {
    SdfAssetMeta meta{};
    CoarseGrid3D coarseGrid;
    cynnl::CpuNetwork network;
    BakeMetrics metrics{};

    [[nodiscard]] bool valid() const noexcept {
        return meta.domain.valid() && network.inputDim() == 3u && network.outputDim() == 1u;
    }

    // Populates serializedBytes & compression ratios for a given serialized asset byte size.
    void updateCompressionMetrics(uint64_t assetBytes) noexcept {
        metrics.serializedBytes = assetBytes;
        if (assetBytes > 0u) {
            metrics.compressionVs256Fp16 = static_cast<float>(
                static_cast<double>(kDenseGrid256Fp16Bytes) / static_cast<double>(assetBytes));
            metrics.compressionVs512Fp16 = static_cast<float>(
                static_cast<double>(kDenseGrid512Fp16Bytes) / static_cast<double>(assetBytes));
        }
    }
};

// Serializes an SdfAsset to a .cynsdf byte image.
// By default uses compact CyNNL inference flags (Fp16Weights | EncodingParams) for maximum compression.
[[nodiscard]] Result<std::vector<uint8_t>> serializeSdfAsset(
    const SdfAsset& asset,
    cynnl::SaveFlags networkSaveFlags = (cynnl::SaveFlags::Fp16Weights | cynnl::SaveFlags::EncodingParams));

// Validates and parses a .cynsdf byte image (fuzz-safe, strict CRC32 & bounds checks).
[[nodiscard]] Result<SdfAsset> deserializeSdfAsset(std::span<const uint8_t> bytes);

// Atomic file write (<path>.tmp -> rename) and validated file load.
[[nodiscard]] Status saveSdfAssetToFile(
    const SdfAsset& asset,
    const std::filesystem::path& path,
    cynnl::SaveFlags networkSaveFlags = (cynnl::SaveFlags::Fp16Weights | cynnl::SaveFlags::EncodingParams));

[[nodiscard]] Result<SdfAsset> loadSdfAssetFromFile(const std::filesystem::path& path);

} // namespace cynsdf
