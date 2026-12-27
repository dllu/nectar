#include "review.hpp"
#include "postprocess_job.hpp"
#include "stack_viewer.hpp"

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
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "utils.hpp"

namespace fs = std::filesystem;

namespace nectar {

namespace {
fs::path stack_path(const fs::path& capture) {
    return capture.parent_path() / "raw" / (capture.filename().string() + "_stack.jpg");
}

std::optional<fs::file_time_type> stack_time(const fs::path& capture) {
    std::error_code ec;
    auto path = stack_path(capture);
    if (!fs::is_regular_file(path, ec)) return {};
    auto time = fs::last_write_time(path, ec);
    if (ec) return {};
    return time;
}
}  // namespace

struct ReviewController::Impl {
    struct CaptureEntry {
        fs::path path;
        std::string name;
        fs::file_time_type timestamp;
        bool processed;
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

    explicit Impl(ImFont* font) : label_font(font) { refresh_capture_dirs(); }

    void push_label_font() const {
        ImGui::PushFont(ImGui::GetContentRegionAvail().x >= 1220 ? label_font : nullptr);
    }

    bool mode_is_listing() const { return mode == Mode::Listing; }

    void update(std::chrono::steady_clock::time_point now) {
        if (now - last_scan_time < scan_interval) return;
        last_scan_time = now;
        if (mode == Mode::Listing) {
            refresh_capture_dirs();
        } else {
            auto time = stack_time(selected_capture_path);
            if (time != stack_timestamp) {
                stack_timestamp = time;
                if (!time) stack.close();
                else if (stack.active()) stack.open(stack_path(selected_capture_path));
            }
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
                layout = Layout::Automatic;
                std::error_code ec;
                annotated = fs::is_regular_file(fs::path(selected_capture_path) /
                                                "speed_constraints.json", ec);
                ImGui::OpenPopup("CUDA postprocessing");
            }
        }
        if (!job.capture().empty()) {
            if (ImGui::GetWindowContentRegionMax().x - ImGui::GetItemRectMax().x >
                ImGui::GetFontSize() * 43 + 200)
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
        ImGui::Separator();
        if (ImGui::Button("Back", size)) ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        if (ImGui::Button("Start", size)) {
            job.start(selected_capture_path, layout);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    void render_listing() {
        push_label_font();
        draw_job();
        ImGui::Text("Captures in %s", nectar::k_capture_root);
        ImGui::Separator();
        ImVec2 child_size = ImGui::GetContentRegionAvail();
        ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize, 36.f);
        if (ImGui::BeginChild("capture_list", child_size, true)) {
            if (capture_entries.empty()) {
                ImGui::Text("No captures found.");
            } else {
                const float column = ImGui::CalcTextSize("0000-00-00-00-00-00").x + 52;
                const float status = ImGui::CalcTextSize("Processed").x + 48;
                const float remaining = ImGui::GetContentRegionAvail().x - 2 * column - status;
                const ImVec2 size(std::clamp((remaining - 8) / 2, 100.f, 164.f), 58);
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                                    ImVec2(4, (size.y - ImGui::GetFontSize()) / 2));
                for (size_t i = 0; i < capture_entries.size(); ++i) {
                    const auto& entry = capture_entries[i];
                    const std::string ts = format_time(entry.timestamp);
                    ImGui::PushID(static_cast<int>(i));
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted(entry.name.c_str());
                    ImGui::SameLine(column);
                    ImGui::TextUnformatted(ts.c_str());
                    ImGui::SameLine(2 * column);
                    if (entry.processed)
                        ImGui::TextColored(ImVec4(.42f, .92f, .69f, 1), "Processed");
                    else
                        ImGui::TextDisabled("Raw only");
                    ImGui::SameLine(2 * column + status);
                    if (ImGui::Button("View raw", size)) open_capture(entry, false);
                    if (entry.processed) {
                        ImGui::SameLine();
                        if (ImGui::Button("View stack", size)) open_capture(entry, true);
                    }
                    ImGui::Separator();
                    ImGui::PopID();
                }
                ImGui::PopStyleVar();
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopFont();
    }

    void render_review() {
        push_label_font();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(4, (k_slider_track_height - ImGui::GetFontSize()) / 2));
        ImGui::AlignTextToFramePadding();
        ImGui::Text("Capture: %s", selected_capture_name.c_str());
        if (stack_timestamp) {
            ImGui::SameLine(0, 24);
            if (ImGui::Button(stack.active() ? "Raw frames" : "View stack",
                              ImVec2(160, k_slider_track_height))) {
                if (stack.active()) stack.close();
                else stack.open(stack_path(selected_capture_path));
            }
        }
        if (!stack.active() && !bin_files.empty()) {
            // A direct stack view can stay entirely independent of the raw data.
            if (selected_bin_index < 0) select_bin(0);
            ImGui::SameLine(0, 24);
            ImGui::Text("%s (%d / %zu)",
                        bin_files[selected_bin_index].filename().c_str(),
                        selected_bin_index + 1, bin_files.size());
        }
        ImGui::PopStyleVar();
        draw_postprocess();
        if (stack.active()) {
            ImGui::Separator();
            stack.draw();
            ImGui::PopFont();
            return;
        }
        ImGui::PopFont();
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
            ce.processed = stack_time(ce.path).has_value();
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

    void open_capture(const CaptureEntry& entry, bool show_stack) {
        selected_capture_path = entry.path.string();
        selected_capture_name = entry.name;
        stack_timestamp = stack_time(entry.path);
        if (show_stack && stack_timestamp) stack.open(stack_path(entry.path));
        // Match the mounting change documented in python/postprocess.py.
        // Undated captures use the current live camera orientation.
        std::tm captured_at{};
        std::istringstream timestamp(entry.name);
        timestamp >> std::get_time(&captured_at, "%Y-%m-%d-%H-%M-%S");
        flip_horizontal = entry.name.size() < 19 || timestamp.fail() ||
                          captured_at.tm_year + 1900 >= 2026;
        settings = read_settings(entry.path);
        load_bin_files(entry.path);
        mode = Mode::Reviewing;
    }

    void close_capture() {
        stack.close();
        stack_timestamp.reset();
        last_scan_time = {};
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
        selected_bin_index = -1;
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
    ImFont* label_font;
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
    bool annotated = false;
    CapturePreviewer previewer;
    std::optional<fs::file_time_type> stack_timestamp;
    StackViewer stack;
};

ReviewController::ReviewController(ImFont* font) : impl_(std::make_unique<Impl>(font)) {}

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
