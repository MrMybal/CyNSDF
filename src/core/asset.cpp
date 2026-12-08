// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/core/asset.hpp"

#include <cynnl/core/serializer.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <system_error>

namespace cynsdf {

static_assert(std::endian::native == std::endian::little,
              "CyNSDF .cynsdf serialization requires a little-endian host");

namespace {

constexpr char kCynsdfMagic[8] = {'C', 'Y', 'N', 'S', 'D', 'F', '\0', '\n'};

struct MetaPayload {
    float boundsMin[3];
    float boundsMax[3];
    float domainOrigin[3];
    float domainScale;
    float narrowBandNorm;
    float eikonalStepNorm;
    uint32_t preset;
    uint32_t flags;
    uint32_t reserved[2];
};
static_assert(sizeof(MetaPayload) == 64, "MetaPayload must be 64 bytes");

struct CoarseGridPayloadHeader {
    uint32_t resX;
    uint32_t resY;
    uint32_t resZ;
    uint32_t reserved0;
    float maxErrorNorm;
    float cellHalfDiagWorld;
    uint32_t reserved1[2];
};
static_assert(sizeof(CoarseGridPayloadHeader) == 32, "CoarseGridPayloadHeader must be 32 bytes");

struct MetricsPayload {
    float surfaceMaeNorm;
    float surfaceRmseNorm;
    float surfaceMaxErrNorm;
    float volumeMaeNorm;
    float eikonalMeanAbsErr;
    float normalMeanAngleDeg;
    uint32_t trainingSteps;
    float bakeTimeMs;
    uint64_t serializedBytes;
    float compressionVs256Fp16;
    float compressionVs512Fp16;
};
static_assert(sizeof(MetricsPayload) == 48, "MetricsPayload must be 48 bytes");

struct SectionBlob {
    char tag[4];
    std::vector<uint8_t> data;
};

template <typename T>
void appendPod(std::vector<uint8_t>& dst, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t off = dst.size();
    dst.resize(off + sizeof(T));
    std::memcpy(dst.data() + off, &val, sizeof(T));
}

template <typename T>
bool readPodAt(std::span<const uint8_t> src, size_t off, T& out) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (off > src.size() || sizeof(T) > src.size() - off) {
        return false;
    }
    std::memcpy(&out, src.data() + off, sizeof(T));
    return true;
}

Status formatError(std::string msg) {
    return Status::error(StatusCode::InvalidFormat, std::move(msg));
}

} // namespace

Result<std::vector<uint8_t>> serializeSdfAsset(
    const SdfAsset& asset,
    cynnl::SaveFlags networkSaveFlags)
{
    if (!asset.valid()) {
        return Status::error(StatusCode::InvalidArgument, "serializeSdfAsset: invalid SdfAsset");
    }

    auto cynnlBytesRes = cynnl::serializeNetwork(asset.network, networkSaveFlags);
    if (!cynnlBytesRes.ok()) {
        return cynnlBytesRes.status();
    }

    CynsdfFileFlags fileFlags = CynsdfFileFlags::None;
    std::vector<SectionBlob> sections;

    // 1. META
    {
        MetaPayload mp{};
        mp.boundsMin[0] = asset.meta.domain.bounds.min.x;
        mp.boundsMin[1] = asset.meta.domain.bounds.min.y;
        mp.boundsMin[2] = asset.meta.domain.bounds.min.z;
        mp.boundsMax[0] = asset.meta.domain.bounds.max.x;
        mp.boundsMax[1] = asset.meta.domain.bounds.max.y;
        mp.boundsMax[2] = asset.meta.domain.bounds.max.z;
        mp.domainOrigin[0] = asset.meta.domain.origin.x;
        mp.domainOrigin[1] = asset.meta.domain.origin.y;
        mp.domainOrigin[2] = asset.meta.domain.origin.z;
        mp.domainScale = asset.meta.domain.scale;
        mp.narrowBandNorm = asset.meta.narrowBandNorm;
        mp.eikonalStepNorm = asset.meta.eikonalStepNorm;
        mp.preset = static_cast<uint32_t>(asset.meta.preset);
        mp.flags = asset.meta.flags;

        SectionBlob sec{{'M', 'E', 'T', 'A'}, {}};
        appendPod(sec.data, mp);
        sections.push_back(std::move(sec));
    }

    // 2. CGRD (optional CoarseGrid3D)
    if (asset.coarseGrid.valid()) {
        fileFlags = fileFlags | CynsdfFileFlags::HasCoarseGrid;
        CoarseGridPayloadHeader gh{};
        gh.resX = asset.coarseGrid.resX();
        gh.resY = asset.coarseGrid.resY();
        gh.resZ = asset.coarseGrid.resZ();
        gh.maxErrorNorm = asset.coarseGrid.maxErrorNorm();
        gh.cellHalfDiagWorld = asset.coarseGrid.cellHalfDiagWorld();

        SectionBlob sec{{'C', 'G', 'R', 'D'}, {}};
        const auto fp16Span = asset.coarseGrid.dataFp16();
        sec.data.reserve(sizeof(gh) + fp16Span.size() * sizeof(uint16_t));
        appendPod(sec.data, gh);
        if (!fp16Span.empty()) {
            const size_t off = sec.data.size();
            sec.data.resize(off + fp16Span.size() * sizeof(uint16_t));
            std::memcpy(sec.data.data() + off, fp16Span.data(), fp16Span.size() * sizeof(uint16_t));
        }
        sections.push_back(std::move(sec));
    }

    // 3. CNNL (embedded .cynnl image)
    {
        SectionBlob sec{{'C', 'N', 'N', 'L'}, std::move(cynnlBytesRes.value())};
        sections.push_back(std::move(sec));
    }

    // 4. METR (bake metrics; serializedBytes and compression ratios filled with final file size)
    fileFlags = fileFlags | CynsdfFileFlags::HasMetrics;
    {
        SectionBlob sec{{'M', 'E', 'T', 'R'}, {}};
        sec.data.resize(sizeof(MetricsPayload), 0u);
        sections.push_back(std::move(sec));
    }

    // Compute exact 64-byte aligned offsets and total file size.
    const uint32_t sectionCount = static_cast<uint32_t>(sections.size());
    const uint64_t tableEnd = sizeof(CynsdfFileHeader) + static_cast<uint64_t>(sectionCount) * sizeof(CynsdfSectionEntry);
    uint64_t cursor = cynnl::alignUp64(tableEnd, kCynsdfSectionAlignment);

    std::vector<CynsdfSectionEntry> entries(sectionCount);
    for (uint32_t i = 0; i < sectionCount; ++i) {
        std::memcpy(entries[i].tag, sections[i].tag, 4);
        entries[i].flags = 0u;
        entries[i].offset = cursor;
        entries[i].byteSize = sections[i].data.size();
        entries[i].reserved = 0u;
        cursor = cynnl::alignUp64(cursor + entries[i].byteSize, kCynsdfSectionAlignment);
    }
    const uint64_t totalFileSize = cursor;

    // Now populate final METR payload knowing exact totalFileSize.
    {
        MetricsPayload mp{};
        mp.surfaceMaeNorm = asset.metrics.surfaceMaeNorm;
        mp.surfaceRmseNorm = asset.metrics.surfaceRmseNorm;
        mp.surfaceMaxErrNorm = asset.metrics.surfaceMaxErrNorm;
        mp.volumeMaeNorm = asset.metrics.volumeMaeNorm;
        mp.eikonalMeanAbsErr = asset.metrics.eikonalMeanAbsErr;
        mp.normalMeanAngleDeg = asset.metrics.normalMeanAngleDeg;
        mp.trainingSteps = asset.metrics.trainingSteps;
        mp.bakeTimeMs = asset.metrics.bakeTimeMs;
        mp.serializedBytes = totalFileSize;
        mp.compressionVs256Fp16 = static_cast<float>(
            static_cast<double>(kDenseGrid256Fp16Bytes) / static_cast<double>(totalFileSize));
        mp.compressionVs512Fp16 = static_cast<float>(
            static_cast<double>(kDenseGrid512Fp16Bytes) / static_cast<double>(totalFileSize));
        std::memcpy(sections.back().data.data(), &mp, sizeof(mp));
    }

    // Compute per-section CRC32.
    for (uint32_t i = 0; i < sectionCount; ++i) {
        entries[i].crc32 = cynnl::crc32(sections[i].data);
    }

    std::vector<uint8_t> out(static_cast<size_t>(totalFileSize), 0u);

    // Write section table
    std::memcpy(out.data() + sizeof(CynsdfFileHeader), entries.data(),
                entries.size() * sizeof(CynsdfSectionEntry));

    // Write section payloads
    for (uint32_t i = 0; i < sectionCount; ++i) {
        if (!sections[i].data.empty()) {
            std::memcpy(out.data() + entries[i].offset, sections[i].data.data(), sections[i].data.size());
        }
    }

    // Build and checksum header
    CynsdfFileHeader hdr{};
    std::memcpy(hdr.magic, kCynsdfMagic, 8);
    hdr.formatVersion = kCynsdfFormatVersion;
    hdr.flags = static_cast<uint32_t>(fileFlags);
    hdr.sectionCount = sectionCount;
    hdr.headerSize = sizeof(CynsdfFileHeader);
    hdr.totalFileSize = totalFileSize;
    hdr.payloadCrc32 = cynnl::crc32(std::span<const uint8_t>(out.data() + sizeof(CynsdfFileHeader),
                                                             out.size() - sizeof(CynsdfFileHeader)));
    hdr.headerCrc32 = cynnl::crc32(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&hdr), 36u));

    std::memcpy(out.data(), &hdr, sizeof(hdr));
    return out;
}

Result<SdfAsset> deserializeSdfAsset(std::span<const uint8_t> bytes) {
    if (bytes.size() < sizeof(CynsdfFileHeader)) {
        return formatError("Buffer smaller than .cynsdf header");
    }
    if (bytes.size() > kCynsdfMaxFileSize) {
        return formatError("Buffer exceeds kCynsdfMaxFileSize");
    }

    CynsdfFileHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));

    if (std::memcmp(hdr.magic, kCynsdfMagic, 8) != 0) {
        return formatError("Invalid .cynsdf magic");
    }
    if (hdr.formatVersion != kCynsdfFormatVersion) {
        return formatError("Unsupported .cynsdf formatVersion");
    }
    if (hdr.headerSize != sizeof(CynsdfFileHeader)) {
        return formatError("Invalid .cynsdf headerSize");
    }
    if (hdr.totalFileSize != bytes.size()) {
        return formatError(".cynsdf totalFileSize does not match buffer size");
    }
    for (uint8_t b : hdr.reserved) {
        if (b != 0u) {
            return formatError("Non-zero reserved bytes in .cynsdf header");
        }
    }
    const uint32_t knownFlagMask = static_cast<uint32_t>(CynsdfFileFlags::Default);
    if ((hdr.flags & ~knownFlagMask) != 0u) {
        return formatError("Unknown flags in .cynsdf header");
    }

    const uint32_t expectedHdrCrc = cynnl::crc32(bytes.subspan(0, 36u));
    if (hdr.headerCrc32 != expectedHdrCrc) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynsdf header CRC32 mismatch");
    }
    const uint32_t expectedPayloadCrc = cynnl::crc32(bytes.subspan(sizeof(CynsdfFileHeader)));
    if (hdr.payloadCrc32 != expectedPayloadCrc) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynsdf payload CRC32 mismatch");
    }

    if (hdr.sectionCount == 0u || hdr.sectionCount > 16u) {
        return formatError("Invalid .cynsdf sectionCount");
    }
    const uint64_t tableEnd = sizeof(CynsdfFileHeader) + static_cast<uint64_t>(hdr.sectionCount) * sizeof(CynsdfSectionEntry);
    if (tableEnd > bytes.size()) {
        return formatError(".cynsdf section table out of bounds");
    }

    enum SectionId { SEC_META = 0, SEC_CGRD = 1, SEC_CNNL = 2, SEC_METR = 3, SEC_COUNT = 4 };
    constexpr std::array<const char*, SEC_COUNT> kTags = {"META", "CGRD", "CNNL", "METR"};
    std::array<bool, SEC_COUNT> present{};
    std::array<std::span<const uint8_t>, SEC_COUNT> secSpan{};

    struct Range { uint64_t start; uint64_t end; };
    std::vector<Range> ranges;
    ranges.reserve(hdr.sectionCount);

    for (uint32_t i = 0; i < hdr.sectionCount; ++i) {
        CynsdfSectionEntry entry{};
        if (!readPodAt(bytes, sizeof(CynsdfFileHeader) + static_cast<size_t>(i) * sizeof(CynsdfSectionEntry), entry)) {
            return formatError("Truncated section entry");
        }
        if (entry.flags != 0u || entry.reserved != 0u) {
            return formatError("Non-zero flags or reserved field in section entry");
        }
        if (entry.offset < tableEnd || (entry.offset % kCynsdfSectionAlignment) != 0u) {
            return formatError("Misaligned or invalid section offset");
        }
        if (entry.offset > bytes.size() || entry.byteSize > bytes.size() - entry.offset) {
            return formatError("Section payload out of bounds");
        }

        int tagIdx = -1;
        for (int t = 0; t < SEC_COUNT; ++t) {
            if (std::memcmp(entry.tag, kTags[t], 4) == 0) {
                tagIdx = t;
                break;
            }
        }
        if (tagIdx < 0) {
            return formatError("Unknown .cynsdf section tag");
        }
        if (present[tagIdx]) {
            return formatError("Duplicate .cynsdf section tag");
        }

        const Range r{entry.offset, entry.offset + entry.byteSize};
        for (const auto& prev : ranges) {
            if (r.start < prev.end && prev.start < r.end) {
                return formatError("Overlapping .cynsdf sections");
            }
        }
        ranges.push_back(r);

        const auto payload = bytes.subspan(static_cast<size_t>(entry.offset), static_cast<size_t>(entry.byteSize));
        if (cynnl::crc32(payload) != entry.crc32) {
            return Status::error(StatusCode::ChecksumMismatch,
                                 std::string("Section CRC32 mismatch: ") + kTags[tagIdx]);
        }

        present[tagIdx] = true;
        secSpan[tagIdx] = payload;
    }

    const CynsdfFileFlags flags = static_cast<CynsdfFileFlags>(hdr.flags);
    if (!present[SEC_META] || !present[SEC_CNNL]) {
        return formatError("Missing required META or CNNL section");
    }
    if (present[SEC_CGRD] != hasFlag(flags, CynsdfFileFlags::HasCoarseGrid)) {
        return formatError("CGRD presence disagrees with header flags");
    }
    if (present[SEC_METR] != hasFlag(flags, CynsdfFileFlags::HasMetrics)) {
        return formatError("METR presence disagrees with header flags");
    }

    SdfAsset asset;

    // Parse META
    {
        if (secSpan[SEC_META].size() != sizeof(MetaPayload)) {
            return formatError("Invalid META section size");
        }
        MetaPayload mp{};
        std::memcpy(&mp, secSpan[SEC_META].data(), sizeof(mp));
        if (mp.reserved[0] != 0u || mp.reserved[1] != 0u) {
            return formatError("Non-zero reserved fields in META");
        }
        Aabb bounds{
            {mp.boundsMin[0], mp.boundsMin[1], mp.boundsMin[2]},
            {mp.boundsMax[0], mp.boundsMax[1], mp.boundsMax[2]}
        };
        asset.meta.domain.bounds = bounds;
        asset.meta.domain.origin = {mp.domainOrigin[0], mp.domainOrigin[1], mp.domainOrigin[2]};
        asset.meta.domain.scale = mp.domainScale;
        asset.meta.domain.invScale = (mp.domainScale > 0.0f) ? (1.0f / mp.domainScale) : 0.0f;
        asset.meta.narrowBandNorm = mp.narrowBandNorm;
        asset.meta.eikonalStepNorm = mp.eikonalStepNorm;
        asset.meta.preset = static_cast<SdfPreset>(mp.preset);
        asset.meta.flags = mp.flags;

        if (!asset.meta.domain.valid() ||
            !std::isfinite(asset.meta.narrowBandNorm) || asset.meta.narrowBandNorm < 0.0f ||
            !std::isfinite(asset.meta.eikonalStepNorm) || asset.meta.eikonalStepNorm <= 0.0f) {
            return formatError("Invalid META domain or parameters");
        }
    }

    // Parse CGRD
    if (present[SEC_CGRD]) {
        if (secSpan[SEC_CGRD].size() < sizeof(CoarseGridPayloadHeader)) {
            return formatError("Truncated CGRD section");
        }
        CoarseGridPayloadHeader gh{};
        std::memcpy(&gh, secSpan[SEC_CGRD].data(), sizeof(gh));
        if (gh.reserved0 != 0u || gh.reserved1[0] != 0u || gh.reserved1[1] != 0u) {
            return formatError("Non-zero reserved bytes in CGRD");
        }
        const uint64_t voxelCount = static_cast<uint64_t>(gh.resX) * gh.resY * gh.resZ;
        if (secSpan[SEC_CGRD].size() != sizeof(gh) + voxelCount * sizeof(uint16_t)) {
            return formatError("CGRD payload byte size mismatch");
        }
        std::vector<uint16_t> fp16(static_cast<size_t>(voxelCount));
        if (voxelCount > 0u) {
            std::memcpy(fp16.data(), secSpan[SEC_CGRD].data() + sizeof(gh), voxelCount * sizeof(uint16_t));
        }
        auto gridRes = CoarseGrid3D::createFromFp16(
            asset.meta.domain, gh.resX, gh.resY, gh.resZ, gh.maxErrorNorm, fp16);
        if (!gridRes.ok()) {
            return gridRes.status();
        }
        asset.coarseGrid = std::move(gridRes.value());
    }

    // Parse embedded CNNL
    {
        auto netRes = cynnl::deserializeNetwork(secSpan[SEC_CNNL]);
        if (!netRes.ok()) {
            return netRes.status();
        }
        if (netRes.value().inputDim() != 3u || netRes.value().outputDim() != 1u) {
            return formatError("Embedded .cynnl must map 3D -> 1D for CyNSDF");
        }
        asset.network = std::move(netRes.value());
    }

    // Parse METR
    if (present[SEC_METR]) {
        if (secSpan[SEC_METR].size() != sizeof(MetricsPayload)) {
            return formatError("Invalid METR section size");
        }
        MetricsPayload mp{};
        std::memcpy(&mp, secSpan[SEC_METR].data(), sizeof(mp));
        asset.metrics.surfaceMaeNorm = mp.surfaceMaeNorm;
        asset.metrics.surfaceRmseNorm = mp.surfaceRmseNorm;
        asset.metrics.surfaceMaxErrNorm = mp.surfaceMaxErrNorm;
        asset.metrics.volumeMaeNorm = mp.volumeMaeNorm;
        asset.metrics.eikonalMeanAbsErr = mp.eikonalMeanAbsErr;
        asset.metrics.normalMeanAngleDeg = mp.normalMeanAngleDeg;
        asset.metrics.trainingSteps = mp.trainingSteps;
        asset.metrics.bakeTimeMs = mp.bakeTimeMs;
        asset.metrics.serializedBytes = mp.serializedBytes;
        asset.metrics.compressionVs256Fp16 = mp.compressionVs256Fp16;
        asset.metrics.compressionVs512Fp16 = mp.compressionVs512Fp16;
    }

    return asset;
}

Status saveSdfAssetToFile(
    const SdfAsset& asset,
    const std::filesystem::path& path,
    cynnl::SaveFlags networkSaveFlags)
{
    auto bytesRes = serializeSdfAsset(asset, networkSaveFlags);
    if (!bytesRes.ok()) {
        return bytesRes.status();
    }
    const auto& bytes = bytesRes.value();

    std::filesystem::path tmpPath = path;
    tmpPath += ".tmp";

    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return Status::error(StatusCode::IoError, "Failed to open temporary file for writing: " + tmpPath.string());
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmpPath, ec);
            return Status::error(StatusCode::IoError, "Failed to write .cynsdf payload: " + tmpPath.string());
        }
    }

    std::error_code ec;
    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
        // On Windows, rename over an existing file may fail on some filesystems; retry remove+rename.
        std::error_code rmEc;
        std::filesystem::remove(path, rmEc);
        ec.clear();
        std::filesystem::rename(tmpPath, path, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, rmEc);
            return Status::error(StatusCode::IoError, "Failed to move .cynsdf file into place: " + ec.message());
        }
    }
    return Status::success();
}

Result<SdfAsset> loadSdfAssetFromFile(const std::filesystem::path& path) {
    std::error_code ec;
    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "Cannot stat .cynsdf file: " + path.string());
    }
    if (fsize > kCynsdfMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, ".cynsdf file exceeds maximum allowed size");
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::error(StatusCode::IoError, "Failed to open .cynsdf file: " + path.string());
    }

    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    if (fsize > 0u) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fsize));
        if (!ifs || static_cast<uint64_t>(ifs.gcount()) != fsize) {
            return Status::error(StatusCode::IoError, "Failed to read .cynsdf file: " + path.string());
        }
    }
    return deserializeSdfAsset(bytes);
}

} // namespace cynsdf
