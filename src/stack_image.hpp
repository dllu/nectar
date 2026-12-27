#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace nectar {

// Coordinates in decoded pixels. A step of N decodes at 1/N resolution.
// An empty request asks for the overview and the original dimensions.
struct StackRegion {
    int x = 0, y = 0, width = 0, height = 0, step = 0;
};

struct StackImage {
    int full_width = 0, full_height = 0;
    StackRegion region;
    std::vector<uint8_t> rgb;
};

StackImage decode_stack(const std::filesystem::path& path, StackRegion request,
                        const std::atomic<bool>& cancel);

}  // namespace nectar
