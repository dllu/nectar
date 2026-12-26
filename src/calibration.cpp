#include "calibration.hpp"

#include <INectaCamera.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <limits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <vector>

#include "utils.hpp"

namespace nectar {
namespace fs = std::filesystem;
using CAlkUSB3::INectaCamera;

namespace {
constexpr int dark_pairs = 1024;
constexpr int check_pairs = 512;
constexpr int adc_bits = 12;
constexpr int unity_gain = 1024;

const fs::path library = fs::path(k_capture_root) / ".dark";

std::string prefix(const SensorSettings& s) {
    return s.serial + "_" + std::to_string(s.black) + "_" +
           std::to_string(s.cds) + "_" + std::to_string(s.gain) + "_";
}

fs::path library_path(const SensorSettings& s) {
    return library / (prefix(s) + std::to_string(s.shutter) + ".txt");
}

void header(std::ostream& out, const SensorSettings& s, const std::string& id) {
    out << std::setprecision(9)
        << "cds_gain=" << s.cds << "\nanalog_gain=" << s.gain
        << "\nshutterspeed=" << s.shutter
        << "\nraw_mode=uncorrected_v1\nvideo_mode=1\ncolor_coding=Raw16"
        << "\ncamera_serial=" << s.serial << "\nadc_bits=" << adc_bits
        << "\nblack_level_offset=" << s.black << "\ndigital_gain=" << unity_gain
        << "\ndsnu=0\nprnu=1\ntemperature_c=" << s.temperature
        << "\nline_period_ticks=" << s.line_period_ticks
        << "\ndark_id=" << id << '\n';
}

void save_dark(const fs::path& path, const DarkProfile& profile) {
    const auto tmp = path.string() + ".tmp";
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(tmp);
    header(out, profile.settings, profile.id);
    out << "format=nectar-dark-v1\npairs=" << dark_pairs
        << "\nmean_u16 sigma_u16\n";
    for (int i = 0; i < sites; ++i) {
        out << profile.mean[i] << ' ' << profile.sigma[i] << '\n';
    }
    out.close();
    fs::rename(tmp, path);
}

struct Samples {
    std::array<double, sites> sum{}, squares{};
    int zeros = 0;
    void accumulate(INectaCamera& cam, int pairs, int rows) {
        for (int t = 0; t < pairs; t += rows / 2) {
            auto buf = cam.GetRawDataPtr(true);
            if (buf == CAlkUSB3::BufferPtr::Null || !buf.Body())
                throw std::runtime_error("Missing calibration frame");
            auto pixels = reinterpret_cast<const uint16_t*>(buf.Body());
            for (int line = 0; line < rows / 2; ++line) {
                for (int i = 0; i < sites; ++i) {
                    const double value = *pixels++;
                    sum[i] += value;
                    squares[i] += value * value;
                    zeros += value == 0;
                }
            }
        }
    }
};
}  // namespace

void configure_raw(INectaCamera& cam) {
    // These operations affect volatile memory only. Raw16 still includes
    // on-camera DSNU and PRNU, even with the image thread disabled.
    auto& cal = cam.Calibration();
    if (cam.GetADCResolution() != adc_bits || !cal.GetDSNUAvailable() ||
        !cal.GetPRNUAvailable())
        throw std::runtime_error("Expected a 12-bit NECTA with DSNU and PRNU");
    cam.SetDigitalGain(unity_gain);
    std::vector<unsigned short> zeros(sites, 0);
    std::vector<double> ones(sites, 1);
    cal.SetDSNU(zeros.data(), sites);
    cal.SetPRNU(ones.data(), sites);
    auto d = cal.GetDSNU();
    auto p = cal.GetPRNU();
    if (d.Size() != sites || p.Size() != sites ||
        !std::equal(zeros.begin(), zeros.end(), d.Data()) ||
        !std::equal(ones.begin(), ones.end(), p.Data()) ||
        cam.GetDigitalGain() != unity_gain)
        throw std::runtime_error("Could not verify uncorrected Raw16");
}

SensorSettings read_sensor(INectaCamera& cam) {
    SensorSettings s;
    s.serial = cam.GetSerialNumber();
    s.gain = cam.GetGain();
    s.cds = cam.GetCDSGain();
    s.shutter = cam.GetShutter();
    s.black = cam.Calibration().GetBlackLevelOffset();
    s.temperature = cam.GetTemperature();
    // This model reports the configured minimum, even when a longer
    // exposure stretches the actual period. HighResLinePeriod is unavailable.
    s.line_period_ticks = cam.GetLinePeriod();
    return s;
}

Dark read_dark(const fs::path& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::map<std::string, std::string> fields;
    std::string line;
    while (std::getline(in, line) && line != "mean_u16 sigma_u16") {
        auto eq = line.find('=');
        if (eq == line.npos) return {};
        fields[line.substr(0, eq)] = line.substr(eq + 1);
    }
    if (fields["format"] != "nectar-dark-v1" ||
        fields["raw_mode"] != "uncorrected_v1" ||
        fields["adc_bits"] != std::to_string(adc_bits) ||
        fields["digital_gain"] != std::to_string(unity_gain) ||
        fields["pairs"] != std::to_string(dark_pairs) ||
        fields["dark_id"].empty()) return {};
    auto dark = std::make_shared<DarkProfile>();
    dark->id = fields["dark_id"];
    auto& s = dark->settings;
    s.serial = fields["camera_serial"];
    try {
        s.gain = std::stoi(fields["analog_gain"]);
        s.cds = std::stoi(fields["cds_gain"]);
        s.shutter = std::stoi(fields["shutterspeed"]);
        s.black = std::stoi(fields["black_level_offset"]);
        s.temperature = std::stof(fields["temperature_c"]);
        s.line_period_ticks = std::stoul(fields["line_period_ticks"]);
    } catch (const std::exception&) {
        return {};
    }
    if (!std::isfinite(s.temperature)) return {};
    for (int i = 0; i < sites; ++i) {
        if (!(in >> dark->mean[i] >> dark->sigma[i]) ||
            !(dark->mean[i] >= 0 && dark->mean[i] <= 65520) ||
            !(dark->sigma[i] >= 0 && dark->sigma[i] <= 65520)) return {};
    }
    if (in >> line) return {};
    return dark;
}

Dark find_dark(const SensorSettings& s, const Dark& cached) {
    // Only shutter can differ. Prefer an exact match, then the closest
    // exposure for this serial, black offset, CDS setting and analog gain.
    auto path = library_path(s);
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        int distance = std::numeric_limits<int>::max();
        const auto start = prefix(s);
        fs::directory_iterator it(library, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto name = it->path().stem().string();
            if (it->path().extension() != ".txt" || name.rfind(start, 0) != 0)
                continue;
            int shutter;
            const auto last = name.data() + name.size();
            const auto parsed = std::from_chars(name.data() + start.size(), last,
                                                shutter);
            if (parsed.ec != std::errc() || parsed.ptr != last || shutter < 1)
                continue;
            const int delta = std::abs(shutter - s.shutter);
            if (delta < distance || (delta == distance && it->path() < path)) {
                path = it->path();
                distance = delta;
            }
        }
        if (distance == std::numeric_limits<int>::max()) return {};
    }
    if (cached && library_path(cached->settings) == path) return cached;
    auto dark = read_dark(path);
    if (!dark || library_path(dark->settings) != path) return {};
    return dark;
}

Dark measure_dark(INectaCamera& cam, int rows) {
    if (rows <= 0 || rows % 2 || check_pairs % (rows / 2))
        throw std::runtime_error("Unsupported calibration frame size");
    // Ignore in-flight frames from the previous exposure or gain.
    for (int i = 0; i < 3; ++i) cam.GetRawDataPtr(true);
    const auto s = read_sensor(cam);
    Samples train, check;
    train.accumulate(cam, dark_pairs, rows);
    check.accumulate(cam, check_pairs, rows);
    if (train.zeros || check.zeros)
        throw std::runtime_error("Dark clips to zero. Check black offset");
    auto dark = std::make_shared<DarkProfile>();
    dark->settings = s;
    dark->id = s.serial + "-" + std::to_string(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    double residual = 0;
    // Reject bright or unstable references before replacing a good one.
    // The capped N4K2-7C measured 118-407 DN at 42 C across gains 0-20.
    for (int i = 0; i < sites; ++i) {
        const double mean = train.sum[i] / dark_pairs;
        const double var = (train.squares[i] - mean * train.sum[i]) /
                           (dark_pairs - 1);
        dark->mean[i] = mean;
        dark->sigma[i] = std::sqrt(std::max(0.0, var));
        if (mean > 640 * 16)
            throw std::runtime_error("Too bright for a dark. Cover the lens");
        const double delta = (check.sum[i] / check_pairs - mean) / 16;
        residual += delta * delta;
    }
    if (std::sqrt(residual / sites) > 4)
        throw std::runtime_error("Dark changed during validation. Retry");
    const auto path = library_path(s);
    fs::create_directories(path.parent_path());
    save_dark(path, *dark);
    return dark;
}

void write_settings(const fs::path& dir, const SensorSettings& s, const Dark& dark) {
    if (!fs::create_directory(dir))
        throw std::runtime_error("Capture directory already exists");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(dir / "capture_settings.txt");
    header(out, s, dark ? dark->id : "none");
    if (dark) {
        out << "dark_temperature_c=" << dark->settings.temperature
            << "\ndark_shutterspeed=" << dark->settings.shutter << '\n';
    }
    out.close();
    if (dark) save_dark(dir / "dark_profile.txt", *dark);
}
}  // namespace nectar
