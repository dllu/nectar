#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <string>

namespace CAlkUSB3 {
class INectaCamera;
}

namespace nectar {

constexpr int sensor_width = 4096;
constexpr int sites = 2 * sensor_width;
constexpr int max_gain = 20;
constexpr int default_shutter = 1000;  // 100 us

struct SensorSettings {
    std::string serial;
    int gain = 0;
    int cds = 0;
    int shutter = 0;
    int black = 0;
    float temperature = 0;
    unsigned int line_period_ticks = 0;
};

struct DarkProfile {
    SensorSettings settings;
    std::string id;
    std::array<float, sites> mean{};
    std::array<float, sites> sigma{};
};
using Dark = std::shared_ptr<const DarkProfile>;

void configure_raw(CAlkUSB3::INectaCamera& cam);
SensorSettings read_sensor(CAlkUSB3::INectaCamera& cam);
Dark measure_dark(CAlkUSB3::INectaCamera& cam, int rows);
Dark find_dark(const SensorSettings& settings, const Dark& cached);
Dark read_dark(const std::filesystem::path& path);
void write_settings(const std::filesystem::path& dir,
                    const SensorSettings& settings, const Dark& dark);
}  // namespace nectar
