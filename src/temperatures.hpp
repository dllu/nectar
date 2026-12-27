#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace nectar {

// Thermal zone numbers vary with the Jetson model and kernel. Discover by
// name once, then read only the relevant sensors on the UI thread.
class JetsonTemperatures {
   public:
    using Clock = std::chrono::steady_clock;

    explicit JetsonTemperatures(
        const std::filesystem::path& root = "/sys/class/thermal") {
        std::error_code ec;
        std::filesystem::directory_iterator it(root, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            if (path.filename().string().rfind("thermal_zone", 0) != 0) continue;
            std::string type;
            if (!(std::ifstream(path / "type") >> type)) continue;
            if (type == "cpu-thermal") zones[0].push_back(path / "temp");
            if (type == "gpu-thermal") zones[1].push_back(path / "temp");
            if (type.rfind("soc", 0) == 0 && type.find("-thermal") != type.npos)
                zones[2].push_back(path / "temp");
        }
    }

    void update(Clock::time_point now) {
        if (now < next_read) return;
        next_read = now + std::chrono::seconds(1);
        for (size_t i = 0; i < zones.size(); ++i) {
            values[i].reset();
            for (const auto& file : zones[i]) {
                int milli_c;
                if (!(std::ifstream(file) >> milli_c)) continue;
                float c = milli_c / 1000.f;
                if (!values[i] || c > *values[i]) values[i] = c;
            }
        }
    }

    bool available() const {
        return !zones[0].empty() || !zones[1].empty() || !zones[2].empty();
    }

    std::array<std::optional<float>, 3> values{};

   private:
    std::array<std::vector<std::filesystem::path>, 3> zones;
    Clock::time_point next_read{};
};

}  // namespace nectar
