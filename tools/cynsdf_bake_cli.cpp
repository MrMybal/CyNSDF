// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#include "cynsdf/bake/baker.hpp"
#include "cynsdf/core/asset.hpp"
#include "cynsdf/version.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace {

void printUsage() {
    std::printf(
        "cynsdf-bake %s - Offline 3D Neural Signed Distance Field Baker (CyNNL 0.4.0)\n"
        "Usage:\n"
        "  cynsdf-bake --input <mesh.obj> --output <out.cynsdf> [options]\n"
        "  cynsdf-bake --analytic <sphere|torus|arch|gyroid|cave_scene> --output <out.cynsdf> [options]\n\n"
        "Options:\n"
        "  --preset <tiny|balanced|ultra>  Network preset (default: balanced)\n"
        "  --backend <auto|gpu|cpu>        Training backend (default: auto)\n"
        "  --steps <N>                     Training iterations (default: 1200)\n"
        "  --batch <N>                     SDF samples per step (default: 2048)\n"
        "  --eikonal-batch <N>             Tetrahedral Eikonal points per step (default: 512)\n"
        "  --eikonal-weight <F>            Eikonal regularization weight (default: 0.05)\n"
        "  --coarse-res <N>                CoarseGrid3D resolution (default: preset 16 or 32)\n"
        "  --device <substring>            Vulkan physical device name filter\n"
        "  --seed <N>                      PRNG seed (default: 42)\n"
        "  --verbose                       Print training progress\n",
        cynsdf::kVersionString);
}

} // namespace

int main(int argc, char** argv) {
    std::string inputObj;
    std::string analyticName;
    std::string outputPath;
    cynsdf::BakeOptions opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto nextVal = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--input" && nextVal(inputObj)) {
        } else if (arg == "--analytic" && nextVal(analyticName)) {
        } else if (arg == "--output" && nextVal(outputPath)) {
        } else if (arg == "--preset" && nextVal(val)) {
            if (val == "tiny") opts.preset = cynsdf::SdfPreset::Tiny;
            else if (val == "balanced") opts.preset = cynsdf::SdfPreset::Balanced;
            else if (val == "ultra") opts.preset = cynsdf::SdfPreset::Ultra;
            else { std::fprintf(stderr, "Unknown preset: %s\n", val.c_str()); return 1; }
        } else if (arg == "--backend" && nextVal(val)) {
            if (val == "auto") opts.backend = cynsdf::BakeBackend::Auto;
            else if (val == "gpu") opts.backend = cynsdf::BakeBackend::Gpu;
            else if (val == "cpu") opts.backend = cynsdf::BakeBackend::Cpu;
            else { std::fprintf(stderr, "Unknown backend: %s\n", val.c_str()); return 1; }
        } else if (arg == "--steps" && nextVal(val)) {
            opts.totalSteps = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (arg == "--batch" && nextVal(val)) {
            opts.sdfBatchSize = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (arg == "--eikonal-batch" && nextVal(val)) {
            opts.eikonalBatchSize = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (arg == "--eikonal-weight" && nextVal(val)) {
            opts.lossParams.eikonalWeight = std::strtof(val.c_str(), nullptr);
        } else if (arg == "--coarse-res" && nextVal(val)) {
            opts.coarseGridResolution = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (arg == "--device" && nextVal(opts.vkDeviceFilter)) {
        } else if (arg == "--seed" && nextVal(val)) {
            opts.seed = std::strtoull(val.c_str(), nullptr, 10);
        } else if (arg == "--verbose") {
            opts.verbose = true;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            printUsage();
            return 1;
        }
    }

    if (outputPath.empty() || (inputObj.empty() == analyticName.empty())) {
        std::fprintf(stderr, "Error: specify --output and exactly one of --input or --analytic.\n");
        printUsage();
        return 1;
    }

    cynsdf::Result<cynsdf::SdfAsset> res = cynsdf::Status::error(cynsdf::StatusCode::InvalidArgument, "");
    if (!inputObj.empty()) {
        res = cynsdf::bakeMeshSdf(inputObj, opts);
    } else {
        auto scRes = cynsdf::parseAnalyticSceneName(analyticName);
        if (!scRes.ok()) {
            std::fprintf(stderr, "Error: %s\n", scRes.status().message.c_str());
            return 1;
        }
        res = cynsdf::bakeAnalyticSdf(scRes.value(), opts);
    }

    if (!res.ok()) {
        std::fprintf(stderr, "Bake failed: %s\n", res.status().message.c_str());
        return 1;
    }

    const auto& asset = res.value();
    if (auto st = cynsdf::saveSdfAssetToFile(asset, outputPath); !st.ok()) {
        std::fprintf(stderr, "Save failed: %s\n", st.message.c_str());
        return 1;
    }

    const auto& m = asset.metrics;
    std::printf("Baked %s (%s preset) in %.1f ms (%u steps)\n",
                outputPath.c_str(), cynsdf::sdfPresetName(asset.meta.preset), m.bakeTimeMs, m.trainingSteps);
    std::printf("  Surface MAE: %.5f | RMSE: %.5f | Max: %.5f (normalized)\n",
                m.surfaceMaeNorm, m.surfaceRmseNorm, m.surfaceMaxErrNorm);
    std::printf("  Volume MAE : %.5f | Eikonal |grad-1|: %.4f | Normal err: %.2f deg\n",
                m.volumeMaeNorm, m.eikonalMeanAbsErr, m.normalMeanAngleDeg);
    std::printf("  Size: %.1f KiB (%.1fx vs 256^3 FP16, %.1fx vs 512^3 FP16)\n",
                static_cast<double>(m.serializedBytes) / 1024.0,
                m.compressionVs256Fp16, m.compressionVs512Fp16);
    return 0;
}
