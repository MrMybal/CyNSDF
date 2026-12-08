// Copyright (c) 2026 CyNSDF Contributors
// SPDX-License-Identifier: MIT

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <cynnl/vk/headless_host.hpp>
#include <cstdio>

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    cynnl::vk::HeadlessHostOptions hopts{};
    hopts.printDeviceSummary = true;
    auto probe = cynnl::vk::HeadlessHost::create(hopts);
    if (!probe.ok()) {
        std::fprintf(stderr, "No Vulkan device available: %s\n", probe.status().message.c_str());
        return 1;
    }
    const auto& caps = probe.value()->ctx().capabilities();
    std::printf("[cynsdf-tests-vulkan] Device: %s | FP16=%d DP4a=%d CoopMat=%d CoopVec=%d BDA=%d\n",
                caps.deviceName.c_str(),
                caps.supportsFp16 ? 1 : 0,
                caps.supportsDp4a ? 1 : 0,
                caps.supportsCoopMat ? 1 : 0,
                caps.supportsCoopVec ? 1 : 0,
                caps.supportsBufferDeviceAddress ? 1 : 0);
    probe.value().reset();

    doctest::Context context;
    context.applyCommandLine(argc, argv);
    return context.run();
}
