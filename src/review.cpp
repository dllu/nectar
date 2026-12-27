#include "review.hpp"
#include "postprocess_job.hpp"

#include <SDL.h>
#include <SDL_opengl.h>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "utils.hpp"

namespace fs = std::filesystem;

namespace nectar {

struct ReviewController::Impl {
    struct CaptureEntry {
        fs::path path;
        std::string name;
        fs::file_time_type timestamp;
    };

    class CapturePreviewer {
       public:
        static constexpr int buffer_rows = 512;
        static constexpr int cols = 4096;
        static constexpr int preview_cols = cols / 2;
        CapturePreviewer()
            : rgb_image((buffer_rows / 2) * preview_cols * 3, 0) {
            glGenTextures(1, &rgb_texture);
        }

        ~CapturePreviewer() {
            glDeleteTextures(1, &rgb_texture);
        }

        bool load_file(const fs::path& file_path, std::string& error) {
            error.clear();
            const size_t expected_bytes =
                static_cast<size_t>(buffer_rows) * cols * 2;
            std::error_code ec;
            const auto file_size = fs::file_size(file_path, ec);
            if (ec || file_size != expected_bytes) {
                std::stringstream ss;
                ss << "Unexpected file size for " << file_path.filename()
                   << " (" << file_size << " vs " << expected_bytes << ")";
                error = ss.str();
                return false;
            }
            std::vector<uint16_t> raw(expected_bytes / 2);
            std::ifstream fin(file_path, std::ios::binary);
            if (!fin) {
                error = "Failed to open bin file";
                return false;
            }
            fin.read(reinterpret_cast<char*>(raw.data()), expected_bytes);
            if (!fin) {
                error = "Failed to read bin file";
                return false;
            }
            if (file_path.parent_path() != dark_dir) {
                dark_dir = file_path.parent_path();
                dark = read_dark(dark_dir / "dark_profile.txt");
            }
            histogram.update(raw.data(), buffer_rows, dark, rgb_image.data());
            upload_rgb_texture(rgb_texture, rgb_image.data(), preview_cols,
                               buffer_rows / 2);
            return true;
        }

        void center_zoom() { preview.center_zoom(); }

        void draw_preview(bool flip_horizontal) {
            preview.draw_zoom_slider();
            preview.draw_images(rgb_texture, buffer_rows / 2, flip_horizontal);
            histogram.draw();
        }

       private:
        std::vector<uint8_t> rgb_image;
        PreviewDisplay preview{preview_cols};
        RawHistogram histogram;
        fs::path dark_dir;
        Dark dark;
        GLuint rgb_texture = 0;
    };

    enum class Mode { Listing, Reviewing };

    Impl() { refresh_capture_dirs(); }

    bool mode_is_listing() const { return mode == Mode::Listing; }

    void update(std::chrono::steady_clock::time_point now) {
        if (mode == Mode::Listing && now - last_scan_time >= scan_interval) {
            refresh_capture_dirs();
            last_scan_time = now;
        }
    }

    void draw_job() {
        if (job.capture().empty()) return;
        if (job.running()) {
            ImGui::BeginDisabled(job.cancelling());
            if (ImGui::Button("Cancel job", ImVec2(180, k_slider_track_height))) job.cancel();
            ImGui::EndDisabled();
            ImGui::SameLine();
        }
        if (job.failed()) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1, .5f, .4f, 1));
        ImGui::TextWrapped("%s   %s", job.capture().c_str(), job.status().c_str());
        if (job.failed()) ImGui::PopStyleColor();
    }

    void draw_postprocess() {
        using Layout = PostprocessJob::Layout;
        const ImVec2 size(200, k_slider_track_height);
        if (!job.running() && !bin_files.empty()) {
            ImGui::SameLine(0, 24);
            if (ImGui::Button("Postprocess", size)) {
                low_light = false;
                layout = Layout::Automatic;
                std::error_code ec;
                annotated = fs::is_regular_file(fs::path(selected_capture_path) /
                                                "speed_constraints.json", ec);
                ImGui::OpenPopup("CUDA postprocessing");
            }
        }
        if (!job.capture().empty()) {
            ImGui::SameLine(0, 24);
            draw_job();
        }
        if (!ImGui::BeginPopupModal("CUDA postprocessing", nullptr,
                                    ImGuiWindowFlags_AlwaysAutoResize)) return;
        ImGui::Text("Capture %s", selected_capture_name.c_str());
        ImGui::TextUnformatted("Replaces this capture's DNGs, JPEGs and stack in raw/.");
        ImGui::Separator();
        if (annotated) {
            auto option = [&](Layout choice, const char* label) {
                if (layout == choice) ImGui::PushStyleColor(ImGuiCol_Button,
                                                           ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
                const bool clicked = ImGui::Button(label, size);
                if (layout == choice) ImGui::PopStyleColor();
                if (clicked) layout = choice;
            };
            option(Layout::Automatic, "As annotated");
            ImGui::SameLine();
            option(Layout::Pad, "Pad ends");
            ImGui::SameLine();
            option(Layout::Justify, "Justify rows");
            ImGui::TextDisabled("Padding and justification require annotated cuts.");
            ImGui::TextDisabled("Only justify rows of equal physical length.");
        } else {
            ImGui::TextUnformatted("Automatic motion detection and row layout");
        }
        draw_large_checkbox_inline("Low light", &low_light);
        ImGui::Separator();
        if (ImGui::Button("Back", size)) ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        if (ImGui::Button("Start", size)) {
            job.start(selected_capture_path, layout, low_light);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    void render_listing() {
        draw_job();
        ImGui::Text("Captures in %s", nectar::k_capture_root);
        ImGui::Separator();
        ImVec2 child_size = ImGui::GetContentRegionAvail();
        if (ImGui::BeginChild("capture_list", child_size, true)) {
            if (capture_entries.empty()) {
                ImGui::Text("No captures found.");
            } else {
                for (size_t i = 0; i < capture_entries.size(); ++i) {
                    const auto& entry = capture_entries[i];
                    const std::string ts = format_time(entry.timestamp);
                    ImGui::PushID(static_cast<int>(i));
                    ImGui::TextUnformatted(entry.name.c_str());
                    ImGui::SameLine(250.0f);
                    ImGui::TextUnformatted(ts.c_str());
                    ImGui::SameLine();
                    if (ImGui::Button(
                            "View", ImVec2(160.0f, 55.0f))) {
                        open_capture(entry);
                    }
                    ImGui::Separator();
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();
    }

    void render_review() {
        ImGui::Text("Capture: %s", selected_capture_name.c_str());
        if (!bin_files.empty()) {
            ImGui::SameLine(0, 24);
            ImGui::Text("%s (%d / %zu)",
                        bin_files[selected_bin_index].filename().c_str(),
                        selected_bin_index + 1, bin_files.size());
        }
        draw_postprocess();
        settings.draw();
        ImGui::Separator();
        if (bin_files.empty()) {
            ImGui::Text("No .bin files found in this capture.");
            return;
        }
        if (bin_files.size() > 1) {
            int slider_value = selected_bin_index + 1;
            if (nectar::draw_thick_slider_int(
                    "Frame", &slider_value, 1,
                    static_cast<int>(bin_files.size()))) {
                select_bin(slider_value - 1);
            }
        }
        if (!last_error.empty()) {
            ImGui::TextColored(ImVec4(1, 0, 0, 1), "%s", last_error.c_str());
        } else {
            previewer.draw_preview(flip_horizontal);
        }
    }

    void refresh_capture_dirs() {
        capture_entries.clear();
        std::error_code ec;
        if (!fs::exists(nectar::k_capture_root, ec)) {
            return;
        }
        fs::directory_iterator it(nectar::k_capture_root, ec);
        if (ec) {
            return;
        }
        fs::directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            const fs::directory_entry& entry = *it;
            const auto name = entry.path().filename();
            if (!entry.is_directory(ec) || name == ".dark" || name == "raw") continue;
            CaptureEntry ce;
            ce.path = entry.path();
            ce.name = entry.path().filename().string();
            std::error_code ts_ec;
            ce.timestamp = entry.last_write_time(ts_ec);
            capture_entries.push_back(std::move(ce));
        }
        std::sort(capture_entries.begin(), capture_entries.end(),
                  [](const CaptureEntry& a, const CaptureEntry& b) {
                      if (a.timestamp == b.timestamp) {
                          return a.name > b.name;
                      }
                      return a.timestamp > b.timestamp;
                  });
    }

    static std::string format_time(fs::file_time_type tp) {
        using namespace std::chrono;
        const auto sctp =
            system_clock::now() + (tp - fs::file_time_type::clock::now());
        const std::time_t tt = system_clock::to_time_t(sctp);
        std::tm tm_buf;
#ifdef _WIN32
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        char buffer[64];
        std::strftime(buffer, sizeof(buffer), "%F %T", &tm_buf);
        return buffer;
    }

    void open_capture(const CaptureEntry& entry) {
        selected_capture_path = entry.path.string();
        selected_capture_name = entry.name;
        // Match the mounting change documented in python/postprocess.py.
        // Undated captures use the current live camera orientation.
        std::tm captured_at{};
        std::istringstream timestamp(entry.name);
        timestamp >> std::get_time(&captured_at, "%Y-%m-%d-%H-%M-%S");
        flip_horizontal = entry.name.size() < 19 || timestamp.fail() ||
                          captured_at.tm_year + 1900 >= 2026;
        settings = read_settings(entry.path);
        load_bin_files(entry.path);
        if (!bin_files.empty()) {
            select_bin(0);
        } else {
            last_error = "No .bin files found";
        }
        mode = Mode::Reviewing;
    }

    void close_capture() {
        mode = Mode::Listing;
        bin_files.clear();
        selected_bin_index = -1;
        selected_capture_path.clear();
        selected_capture_name.clear();
        settings = {};
        last_error.clear();
        previewer.center_zoom();
    }

    void load_bin_files(const fs::path& path) {
        bin_files.clear();
        std::error_code ec;
        fs::directory_iterator it(path, ec);
        if (ec) return;
        fs::directory_iterator end;
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            const fs::directory_entry& entry = *it;
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() == ".bin") {
                bin_files.push_back(entry.path());
            }
        }
        std::sort(bin_files.begin(), bin_files.end());
        selected_bin_index = bin_files.empty() ? -1 : 0;
    }

    static CaptureSettings read_settings(const fs::path& dir) {
        CaptureSettings result;
        std::ifstream fin(dir / "capture_settings.txt");
        std::string line;
        while (std::getline(fin, line)) {
            std::istringstream field(line);
            std::string key;
            int value;
            if (!std::getline(field, key, '=') || !(field >> value)) continue;
            if (key == "cds_gain") result.cds_gain = value;
            if (key == "analog_gain") result.analog_gain = value;
            if (key == "shutterspeed") result.shutterspeed = value;
        }
        return result;
    }

    void select_bin(int index) {
        if (index < 0 || index >= static_cast<int>(bin_files.size())) return;
        selected_bin_index = index;
        if (!previewer.load_file(bin_files[index], last_error)) {
            if (last_error.empty()) {
                last_error = "Failed to load bin file";
            }
        } else {
            last_error.clear();
        }
    }

    Mode mode = Mode::Listing;
    std::vector<CaptureEntry> capture_entries;
    std::chrono::steady_clock::time_point last_scan_time =
        std::chrono::steady_clock::now();
    const std::chrono::seconds scan_interval{1};

    std::vector<fs::path> bin_files;
    int selected_bin_index = -1;
    bool flip_horizontal = true;
    std::string selected_capture_path;
    std::string selected_capture_name;
    CaptureSettings settings;
    std::string last_error;

    PostprocessJob job;
    PostprocessJob::Layout layout = PostprocessJob::Layout::Automatic;
    bool low_light = false;
    bool annotated = false;
    CapturePreviewer previewer;
};

ReviewController::ReviewController() : impl_(std::make_unique<Impl>()) {}

ReviewController::~ReviewController() = default;

ReviewController::ReviewController(ReviewController&&) noexcept = default;

ReviewController& ReviewController::operator=(ReviewController&&) noexcept =
    default;

bool ReviewController::mode_is_listing() const {
    return impl_->mode_is_listing();
}

void ReviewController::close_capture() { impl_->close_capture(); }

void ReviewController::update_job(bool recording) { impl_->job.update(recording); }

void ReviewController::update(std::chrono::steady_clock::time_point now) {
    impl_->update(now);
}

void ReviewController::render_listing() { impl_->render_listing(); }

void ReviewController::render_review() { impl_->render_review(); }

}  // namespace nectar
