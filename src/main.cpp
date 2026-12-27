#include <INectaCamera.h>
#include <SDL.h>
#include <SDL_opengl.h>
#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl2.h>
#include <shared/GlobalOptions.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>
#include <vector>

#include "backward.hpp"
#include "review.hpp"
#include "temperatures.hpp"
#include "utils.hpp"

using namespace CAlkUSB3;
namespace backward {
backward::SignalHandling signal_handler;
}

static std::atomic<uint32_t>* g_frame_lost_counter = nullptr;

class WorkQueue {
    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> tasks_;
    bool stop_ = false;
    std::vector<std::thread> work_threads_;

   public:
    int num_waiting_tasks() {
        std::unique_lock<std::mutex> lock(mtx_);
        return tasks_.size();
    }

    void enqueue(std::packaged_task<void()>&& t) {
        {
            std::unique_lock<std::mutex> lock(mtx_);
            tasks_.push_back(std::move(t));
        }
        cv_.notify_one();
    }

    void run_tasks(int n_threads) {
        {
            std::unique_lock<std::mutex> lock(mtx_);
            stop_ = false;
        }
        for (int i = 0; i < n_threads; i++) {
            work_threads_.push_back(std::thread([this]() {
                while (true) {
                    std::unique_lock<std::mutex> lock(mtx_);
                    cv_.wait(lock,
                             [this]() { return !tasks_.empty() || stop_; });
                    if (tasks_.empty() && stop_) break;
                    auto task = std::move(tasks_.front());
                    tasks_.pop_front();
                    lock.unlock();
                    task();
                }
            }));
        }
    }

    void stop() {
        {
            std::unique_lock<std::mutex> lock(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : work_threads_) t.join();
        work_threads_.clear();
    }
};

class NectarCapturer {
   public:
    std::atomic<bool> save{false};
    std::atomic<int> analog_gain{10};
    std::atomic<int> cds_gain{1};
    std::atomic<int> shutterspeed{nectar::default_shutter};
    std::atomic<int> frame_id{0};

    NectarCapturer()
        : latest_preview(buffer_rows * cols, 0),
          rgb_image((buffer_rows / 2) * preview_cols * 3, 0) {
        glGenTextures(1, &rgb_texture);
    }

   private:
    std::chrono::time_point<std::chrono::steady_clock> last_frame_time;
    std::chrono::steady_clock::time_point last_preview_ts;
    static constexpr int buffer_rows = 512;
    static constexpr int cols = 4096;
    static constexpr int preview_cols = cols / 2;

    std::mutex preview_mtx;
    std::vector<uint16_t> latest_preview;
    nectar::Dark preview_dark;
    int preview_rows = 0;  // Published with latest_preview under preview_mtx.
    std::atomic<bool> request_preview{false};
    std::atomic<bool> capture_running{false};
    std::thread capture_thread;

    std::vector<Array<uint8_t>> raw_buffers;

    std::vector<uint8_t> rgb_image;
    nectar::PreviewDisplay preview{preview_cols};

    nectar::RawHistogram histogram;
    GLuint rgb_texture;
    WorkQueue task_queue;

    std::chrono::steady_clock::time_point last_capture_ts;
    std::atomic<int64_t> last_capture_interval_ns{0};
    std::atomic<int64_t> expected_capture_interval_ns{0};
    std::atomic<uint32_t> acquired_counter{0};
    std::atomic<uint32_t> cam_acquired_total{0};
    std::atomic<unsigned int> cam_line_period{0};
    std::atomic<float> cam_frame_rate{0.0f};
    std::atomic<unsigned int> cam_packet_size{0};
    std::atomic<unsigned int> cam_max_packet_size{0};
    static constexpr int shutter_limit = 10000;  // 1 ms in 100 ns units.
    int shutter_min = 1;
    int shutter_max = shutter_limit;

    enum class Calibration { Idle, Current, Sweep };
    std::atomic<Calibration> calibration{Calibration::Idle};
    std::atomic<bool> cancel_dark{false};
    std::mutex session_mtx;
    nectar::SensorSettings sensor;
    std::chrono::steady_clock::time_point temperature_updated{};
    nectar::Dark active_dark;
    std::string message;
    std::string recording_dir;
    bool settled = false;
    std::atomic<bool> write_error{false};
    std::chrono::steady_clock::time_point first_block, last_block;

    void notify(std::string text) {
        std::lock_guard<std::mutex> lock(session_mtx);
        message = std::move(text);
    }

    void publish_temperature(float celsius) {
        std::lock_guard<std::mutex> lock(session_mtx);
        sensor.temperature = celsius;
        temperature_updated = std::chrono::steady_clock::now();
    }

    void calibrate(INectaCamera& cam, int rows, int gain) {
        const bool sweep = calibration.load() == Calibration::Sweep;
        std::string result;
        try {
            const int first = sweep ? 0 : gain;
            const int last = sweep ? nectar::max_gain : gain;
            for (int g = first; g <= last; ++g) {
                if (!capture_running.load() || cancel_dark.load()) {
                    result = "Calibration stopped. Completed profiles kept.";
                    break;
                }
                notify("Measuring dark at gain " + std::to_string(g) +
                       (sweep ? " of " + std::to_string(last) : ""));
                cam.SetGain(g);
                if (cam.GetGain() != static_cast<unsigned>(g))
                    throw std::runtime_error("Gain readback failed");
                const auto dark = nectar::measure_dark(cam, rows);
                publish_temperature(dark->settings.temperature);
            }
            if (result.empty())
                result = sweep ? "Saved 21 dark profiles" : "Saved dark profile";
        } catch (const Exception& ex) {
            result = std::string("Calibration failed: ") + ex.Message();
        } catch (const std::exception& ex) {
            result = ex.what();
        }
        cam.SetGain(gain);
        notify(result);
    }

    void capture_loop(INectaCamera& cam, int applied_shutter) {
        int capture_rows = 0;
        int last_analog_gain = -1;
        int last_cds_gain = -1;
        last_capture_ts = std::chrono::steady_clock::now();
        last_preview_ts =
            std::chrono::steady_clock::now() - std::chrono::milliseconds(33);
        auto last_cam_acq_check = std::chrono::steady_clock::now();
        int settling = 0;
        const auto min_period = cam.GetLinePeriod() * 1e-7;
        nectar::Dark dark;
        while (capture_running.load()) {
            bool changed = false;
            if (!save.load()) {
                int requested_shutter = shutterspeed.load();
                const int current_gain = analog_gain.load();
                const int current_cds = cds_gain.load();
                if (current_gain != last_analog_gain ||
                    current_cds != last_cds_gain ||
                    requested_shutter != applied_shutter) {
                    std::lock_guard<std::mutex> lock(session_mtx);
                    if (save.load()) continue;
                    settled = false;
                    changed = true;
                    if (current_gain != last_analog_gain) {
                        cam.SetGain(current_gain);
                        last_analog_gain = current_gain;
                    }
                    if (current_cds != last_cds_gain) {
                        cam.SetCDSGain(current_cds);
                        last_cds_gain = current_cds;
                    }
                    if (requested_shutter != applied_shutter) {
                        try {
                            cam.SetShutter(requested_shutter);
                            applied_shutter = requested_shutter;
                        } catch (const Exception& ex) {
                            std::cerr << "SetShutter(" << requested_shutter
                                      << ") failed: " << ex.Message() << '\n';
                            // Preserve any newer request made during the call.
                            shutterspeed.compare_exchange_strong(
                                requested_shutter, applied_shutter);
                        }
                    }
                }
            }
            const double line_period_s =
                std::max(min_period, applied_shutter * 1e-7 + 2.1e-6);
            const int new_rows_desired =
                2 * std::ceil(1.0 / 30.0 / line_period_s);

            int new_rows = 1;
            while (new_rows <= new_rows_desired) {
                new_rows *= 2;
            }
            const int new_capture_rows =
                std::max(static_cast<int>(cam.GetMinImageSizeY()),
                         std::min(static_cast<int>(cam.GetMaxImageSizeY()),
                                  std::min(buffer_rows, new_rows)));
            if (capture_rows != new_capture_rows) {
                cam.SetAcquire(false);
                cam.SetImageSizeX(cols);
                cam.SetImageSizeY(new_capture_rows);
                cam.SetAcquire(true);
                capture_rows = new_capture_rows;
                changed = true;
            }

            const bool taking_dark = calibrating();
            if (taking_dark) {
                calibrate(cam, capture_rows, last_analog_gain);
                changed = true;
            }
            if (changed) {
                const auto applied = nectar::read_sensor(cam);
                dark = nectar::find_dark(applied, taking_dark ? nullptr : dark);
                std::lock_guard<std::mutex> lock(session_mtx);
                sensor = applied;
                temperature_updated = std::chrono::steady_clock::now();
                active_dark = dark;
                settled = false;
                settling = 3;
                if (taking_dark) calibration.store(Calibration::Idle);
            }
            expected_capture_interval_ns.store(
                static_cast<int64_t>(line_period_s * (capture_rows / 2) * 1e9));
            auto raw_image = cam.GetRawDataPtr(true);
            const auto t_capture_1 = std::chrono::steady_clock::now();
            last_capture_interval_ns.store(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_capture_1 - last_capture_ts)
                    .count());
            last_capture_ts = t_capture_1;

            if (raw_image == BufferPtr::Null || !raw_image.Body()) {
                continue;
            }
            acquired_counter.fetch_add(1);
            if (settling > 0 && --settling == 0) {
                std::lock_guard<std::mutex> lock(session_mtx);
                settled = true;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - last_cam_acq_check >= std::chrono::seconds(1)) {
                try {
                    publish_temperature(cam.GetTemperature());
                } catch (const Exception&) {
                    // Expire the readout if the camera stops reporting.
                }
                try {
                    cam_acquired_total.store(cam.GetNumOfAcquiredFrames());
                    if (cam.GetLinePeriodAvailable()) {
                        cam_line_period.store(cam.GetLinePeriod());
                    }
                    if (cam.GetFrameRateAvailable()) {
                        cam_frame_rate.store(cam.GetFrameRate());
                    }
                    if (cam.GetPacketSizeAvailable()) {
                        cam_packet_size.store(cam.GetPacketSize());
                        cam_max_packet_size.store(cam.GetMaxPacketSize());
                    }
                } catch (...) {
                }
                last_cam_acq_check = now;
            }

            if (save.load()) {
                std::lock_guard<std::mutex> lock(session_mtx);
                if (!save.load()) continue;
                const size_t needed =
                    static_cast<size_t>(capture_rows) * cols * 2;
                Array<uint8_t> raw_copy(needed);
                std::memcpy(raw_copy.Data(), raw_image.Body(), needed);
                raw_buffers.push_back(std::move(raw_copy));
                if (raw_buffers.size() * capture_rows == buffer_rows) {
                    if (frame_id.load() == 0) first_block = t_capture_1;
                    last_block = t_capture_1;
                    task_queue.enqueue(std::packaged_task<void()>(
                        [this, id = frame_id.fetch_add(1), dir = recording_dir,
                         buffers = std::move(raw_buffers)]() {
                            std::ostringstream name;
                            name << dir << "/im" << std::setfill('0')
                                 << std::setw(6) << id << ".bin";
                            std::ofstream out(name.str(), std::ios::binary);
                            for (const auto& buf : buffers)
                                out.write(reinterpret_cast<const char*>(buf.Data()),
                                          buf.Size());
                            out.close();
                            if (!out) {
                                write_error.store(true);
                                std::cerr << "Write failed: " << name.str() << '\n';
                            }
                        }));
                    raw_buffers.clear();
                }
            } else {
                const bool preview_due =
                    now - last_preview_ts >= std::chrono::milliseconds(33);
                if (request_preview.load() || preview_due) {
                    const size_t needed =
                        static_cast<size_t>(capture_rows) * cols * 2;
                    if (raw_image.Body() != nullptr) {
                        std::lock_guard<std::mutex> lock(preview_mtx);
                        std::memcpy(latest_preview.data(), raw_image.Body(),
                                    needed);
                        preview_rows = capture_rows;
                        preview_dark = dark;
                        last_preview_ts = now;
                        request_preview.store(false);
                    }
                }
            }
        }
    }

   public:
    void start_capture_thread(INectaCamera& cam) {
        if (capture_running.load()) return;
        settled = false;
        temperature_updated = {};
        active_dark.reset();
        message.clear();
        // Query the active video mode before the worker takes over the camera.
        shutter_min = cam.GetFeatureMin(Feature::Shutter);
        const int camera_max = cam.GetFeatureMax(Feature::Shutter);
        shutter_max = std::clamp(shutter_limit, shutter_min, camera_max);
        shutterspeed.store(
            std::clamp(shutterspeed.load(), shutter_min, shutter_max));
        const int applied_shutter = cam.GetShutter();
        capture_running.store(true);
        capture_thread = std::thread([this, &cam, applied_shutter]() {
            try {
                capture_loop(cam, applied_shutter);
                return;
            } catch (const Exception& ex) {
                notify(std::string("Camera error: ") + ex.Message());
            } catch (const std::exception& ex) {
                notify(ex.what());
            }
            std::cerr << "Capture thread stopped: " << error_message() << '\n';
            calibration.store(Calibration::Idle);
            capture_running.store(false);
        });
    }

    bool recording_failed() const { return write_error.load(); }

    std::string error_message() {
        std::lock_guard<std::mutex> lock(session_mtx);
        return message;
    }

    void stop_capture_thread() {
        capture_running.store(false);
        if (capture_thread.joinable()) {
            capture_thread.join();
        }
    }

    bool is_capture_running() const { return capture_running.load(); }

    std::optional<float> camera_temperature() {
        std::lock_guard<std::mutex> lock(session_mtx);
        if (!is_capture_running() || !std::isfinite(sensor.temperature) ||
            std::chrono::steady_clock::now() - temperature_updated >
                std::chrono::seconds(3))
            return std::nullopt;
        return sensor.temperature;
    }

    int64_t get_expected_interval_ns() const {
        return expected_capture_interval_ns.load();
    }

    uint32_t get_acquired_count() const { return acquired_counter.load(); }

    uint32_t get_cam_acquired_total() const {
        return cam_acquired_total.load();
    }

    unsigned int get_cam_line_period() const { return cam_line_period.load(); }

    float get_cam_frame_rate() const { return cam_frame_rate.load(); }

    unsigned int get_cam_packet_size() const { return cam_packet_size.load(); }

    unsigned int get_cam_max_packet_size() const {
        return cam_max_packet_size.load();
    }

    void draw_zoom_slider() { preview.draw_zoom_slider(); }

    void draw_shutter_slider() {
        int shutter = shutterspeed.load();
        if (nectar::draw_thick_slider_int("Shutter (x 100 ns)", &shutter,
                                          shutter_min, shutter_max)) {
            shutterspeed.store(shutter);
        }
    }

    void draw_preview() {
        const auto t0 = std::chrono::steady_clock::now();
        request_preview.store(true);
        int capture_rows;
        {
            std::lock_guard<std::mutex> lock(preview_mtx);
            capture_rows = preview_rows;
            if (capture_rows > 0) {
                histogram.update(latest_preview.data(), capture_rows,
                                 preview_dark, rgb_image.data());
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        if (capture_rows > 0) {
            nectar::upload_rgb_texture(rgb_texture, rgb_image.data(),
                                       preview_cols, capture_rows / 2);
            preview.draw_images(rgb_texture, capture_rows / 2);
            histogram.draw();
            ImGui::SameLine(0, 24);
        }
        const auto t2 = std::chrono::steady_clock::now();
        ImGui::BeginGroup();
        ImGui::Text("Rows: %d", capture_rows);
        ImGui::Text("Capture interval: %ld ns",
                    last_capture_interval_ns.load());
        ImGui::Text("Processing: %ld ns", (t1 - t0).count());
        ImGui::Text("Drawing: %ld ns", (t2 - t1).count());
        ImGui::Text("Preview FPS: %.2f", 1e9 / (t2 - last_frame_time).count());
        ImGui::EndGroup();
        ImGui::SameLine(0, 24);
        last_frame_time = t2;
    }

    bool calibrating() const { return calibration.load() != Calibration::Idle; }

    void draw_calibration() {
        if (calibrating()) {
            if (ImGui::Button("Cancel dark", ImVec2(185, nectar::k_slider_track_height)))
                cancel_dark.store(true);
        } else if (ImGui::Button("Calibrate dark", ImVec2(185, nectar::k_slider_track_height))) {
            ImGui::OpenPopup("Lens cap calibration");
        }
        if (ImGui::BeginPopupModal("Lens cap calibration", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextUnformatted("Cover the lens completely. Leave the cap on until done.");
            ImGui::Text("Shutter %.1f us   /   CDS %d   /   Gain %d",
                        shutterspeed.load() / 10.0, cds_gain.load(), analog_gain.load());
            ImGui::TextUnformatted("Each verified result replaces the dark for that gain, CDS and shutter.");
            const ImVec2 size(180, nectar::k_slider_track_height);
            auto start = [&](Calibration mode) {
                cancel_dark.store(false);
                calibration.store(mode);
                ImGui::CloseCurrentPopup();
            };
            if (ImGui::Button("Current gain", size)) start(Calibration::Current);
            ImGui::SameLine();
            if (ImGui::Button("All gains 0-20", size)) start(Calibration::Sweep);
            ImGui::SameLine();
            if (ImGui::Button("Cancel", size)) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
        ImGui::SameLine(0, 18);
        ImGui::BeginGroup();
        std::lock_guard<std::mutex> lock(session_mtx);
        ImGui::Text("Raw16   12 bit   Black offset %d", sensor.black);
        if (active_dark) {
            const auto& d = active_dark->settings;
            const bool stale = std::abs(d.temperature - sensor.temperature) > 3;
            const bool different = d.shutter != sensor.shutter;
            ImGui::TextColored((stale || different) ? ImVec4(1, .65f, .22f, 1) : ImVec4(.43f, .9f, .72f, 1),
                               "Dark ref: gain %d, %.1f °C, %.1f us%s", d.gain,
                               d.temperature, d.shutter / 10.0,
                               stale ? "   Recalibrate" : (different ? "   Nearest" : ""));
        } else {
            ImGui::TextColored(ImVec4(1, .65f, .22f, 1),
                               "No matching dark. RAW will still be saved.");
        }
        if (!message.empty()) ImGui::TextUnformatted(message.c_str());
        else if (!settled) ImGui::TextUnformatted("Waiting for exposure to settle");
        else ImGui::Text("Shutter %.1f us", sensor.shutter / 10.0);
        ImGui::EndGroup();
    }

    bool ready_to_record() {
        std::lock_guard<std::mutex> lock(session_mtx);
        return settled && !calibrating() && sensor.shutter == shutterspeed.load() &&
               sensor.gain == analog_gain.load() && sensor.cds == cds_gain.load();
    }

    bool start_saving(const std::string& dir) {
        std::lock_guard<std::mutex> lock(session_mtx);
        if (save.load() || calibrating() || !capture_running.load()) return false;
        if (!settled || sensor.shutter != shutterspeed.load() ||
            sensor.gain != analog_gain.load() || sensor.cds != cds_gain.load()) {
            return false;
        }
        try {
            nectar::write_settings(dir, sensor, active_dark);
        } catch (const std::exception& ex) {
            message = std::string("Cannot start recording: ") + ex.what();
            return false;
        }
        recording_dir = dir;
        write_error.store(false);
        frame_id.store(0);
        if (g_frame_lost_counter) g_frame_lost_counter->store(0);
        task_queue.run_tasks(4);
        message.clear();
        save.store(true);
        return true;
    }

    void stop_saving() {
        std::lock_guard<std::mutex> lock(session_mtx);
        if (!save.exchange(false)) return;
        task_queue.stop();
        raw_buffers.clear();
        std::ofstream out(recording_dir + "/capture_settings.txt", std::ios::app);
        const int count = frame_id.load();
        out << "blocks=" << count << '\n';
        if (g_frame_lost_counter)
            out << "lost_frames=" << g_frame_lost_counter->load() << '\n';
        if (count > 1) {
            // Host arrival interval averaged over complete 256-pair blocks.
            const std::chrono::duration<double, std::nano> elapsed =
                last_block - first_block;
            out << "measured_line_period_ns=" << std::setprecision(10)
                << elapsed.count() / ((count - 1) * (buffer_rows / 2.0)) << '\n';
        }
        out.close();
        if (!out || write_error.load()) message = "Recording incomplete. Check disk";
    }
};

void print_video_modes(INectaCamera& cam) {
    auto acc = cam.GetAvailableVideoModes();
    for (size_t cc = 0; cc < acc.Size(); cc++) {
        std::cerr << (int)(acc[cc].GetVideoMode()) << std::endl;
    }
    std::cerr << "selected: " << (int)cam.GetVideoMode() << std::endl;
}

struct CameraStatus {
    bool connected = false;
    std::string last_error;
    std::string usb_speed;
    std::string name;
    std::string serial;
    std::chrono::steady_clock::time_point last_poll;
};

void __stdcall on_frame_lost(IVideoSource& source) {
    (void)source;
    if (g_frame_lost_counter) {
        g_frame_lost_counter->fetch_add(1);
    }
}

void disconnect_camera(INectaCamera& cam, CameraStatus& status);

void connect_camera(INectaCamera& cam, CameraStatus& status, NectarCapturer& nc) {
    try {
        Array<String> cam_list = cam.GetCameraList();
        if (cam_list.Size() == 0) {
            status.connected = false;
            status.last_error = "No AlkUSB3 camera detected";
            return;
        }

        if (cam.IsOwnedByAnotherProcess(0)) {
            status.connected = false;
            status.last_error = "Camera is owned by another process";
            return;
        }

        cam.SetCamera(0);
        cam.Init();
        status.connected = true;

        cam.SetUseBulkEndPoint(false);
        cam.SetADCResolution(12);
        cam.SetVideoMode(1);
        cam.SetColorCoding(ColorCoding::Raw16);
        cam.SetEnableImageThread(false);
        cam.AllocRawFrames(64);
        cam.SetPacketSize(cam.GetMaxPacketSize());
        nectar::configure_raw(cam);
        cam.SetAcquire(true);
        cam.FrameLost().SetVideoSourceCallback(on_frame_lost);
        if (g_frame_lost_counter) {
            g_frame_lost_counter->store(0);
        }

        status.last_error.clear();
        status.usb_speed =
            cam.GetSuperSpeed() ? "5000 Mb/s (USB 3.x)" : "480 Mb/s (USB 2.0)";
        status.name = cam.GetName();
        status.serial = cam.GetSerialNumber();
        nc.start_capture_thread(cam);
    } catch (const Exception& ex) {
        disconnect_camera(cam, status);
        status.last_error =
            std::string("Connect failed: ") + ex.Name() + " " + ex.Message();
    } catch (const std::exception& ex) {
        disconnect_camera(cam, status);
        status.last_error = ex.what();
    } catch (...) {
        disconnect_camera(cam, status);
        status.last_error = "Connect failed: unknown error";
    }
}

void disconnect_camera(INectaCamera& cam, CameraStatus& status) {
    if (!status.connected) return;
    try {
        cam.SetAcquire(false);
        cam.Close();
    } catch (...) {
    }
    status.connected = false;
    status.usb_speed.clear();
    status.name.clear();
    status.serial.clear();
}

struct SdlGlGui {
    std::string glsl_version;
    SDL_GLContext gl_context;
    SDL_Window* window;
    SdlGlGui() {
        nectar::configure_sdl_touch();
        // Setup SDL
        if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER |
                     SDL_INIT_GAMECONTROLLER) != 0) {
            printf("Error: %s\n", SDL_GetError());
            std::exit(1);
        }

        // Decide GL+GLSL versions
#if defined(IMGUI_IMPL_OPENGL_ES2)
        // GL ES 2.0 + GLSL 100
        glsl_version = "#version 100";
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                            SDL_GL_CONTEXT_PROFILE_ES);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
#elif defined(__APPLE__)
        // GL 3.2 Core + GLSL 150
        glsl_version = "#version 150";
        SDL_GL_SetAttribute(
            SDL_GL_CONTEXT_FLAGS,
            SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);  // Always required on Mac
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                            SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 2);
#else
        // GL 3.0 + GLSL 130
        glsl_version = "#version 130";
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                            SDL_GL_CONTEXT_PROFILE_CORE);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
        SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
#endif

        // Create window with graphics context
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
        SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);
        SDL_WindowFlags window_flags =
            (SDL_WindowFlags)(SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE |
                              SDL_WINDOW_ALLOW_HIGHDPI);
        window =
            SDL_CreateWindow("Nectar UI", SDL_WINDOWPOS_CENTERED,
                             SDL_WINDOWPOS_CENTERED, 1280, 720, window_flags);
        gl_context = SDL_GL_CreateContext(window);
        SDL_GL_MakeCurrent(window, gl_context);
        SDL_GL_SetSwapInterval(1);  // Enable vsync
    }

    ~SdlGlGui() {
        SDL_GL_DeleteContext(gl_context);
        SDL_DestroyWindow(window);
        SDL_Quit();
    }
};

// Use the gap between the toolbar buttons, or a separate line on small screens.
static void draw_temperatures(ImFont* font, std::optional<float> camera,
                              const nectar::JetsonTemperatures& jetson,
                              float left, float right, float top) {
    const char* labels[] = {"Camera", "Jetson CPU", "Jetson GPU", "SoC max"};
    const int count = jetson.available() ? 4 : 1;
    constexpr float spacing = 116.f;
    const float start = right - spacing * count;
    const bool compact = start < left + 8;
    ImGui::SetCursorPosY(top + nectar::k_slider_track_height + 6);
    auto* draw = ImGui::GetWindowDrawList();
    const auto origin = ImGui::GetWindowPos();
    for (int i = 0; i < count; ++i) {
        const auto value = i == 0 ? camera : jetson.values[i - 1];
        char text[24] = "--";
        if (value) std::snprintf(text, sizeof(text), "%.1f °C", *value);
        if (compact) {
            if (i) ImGui::SameLine(0, 20);
            ImGui::Text("%s  %s", labels[i], text);
            continue;
        }
        const float x = origin.x + start + spacing * i;
        const float y = origin.y + top + 10;
        draw->AddText(ImVec2(x, y), IM_COL32(173, 190, 210, 255), labels[i]);
        draw->AddText(font, font->FontSize, ImVec2(x, y + 20),
                      i == 0 ? IM_COL32(117, 210, 255, 255) : IM_COL32_WHITE, text);
    }
}

static void draw_recording_status(ImFont* font, std::chrono::seconds elapsed,
                                  int frames, uint32_t dropped) {
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const ImVec2 space = ImGui::GetContentRegionAvail();
    const float height =
        std::max(1.0f, space.y - 5 * ImGui::GetTextLineHeightWithSpacing());
    const float radius = std::min({space.x * 0.2f, height * 0.22f, 160.0f});
    const float center_x = pos.x + space.x * 0.5f;
    const float center_y = pos.y + height * 0.4f;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddCircleFilled(ImVec2(center_x, center_y), radius,
                          IM_COL32(235, 35, 50, 255), 128);
    ImGui::PushFont(font);
    const auto centered = [&](float y, const char* text) {
        const ImVec2 size = ImGui::CalcTextSize(text);
        draw->AddText(ImVec2(center_x - size.x / 2, y - size.y / 2),
                      IM_COL32_WHITE, text);
    };
    centered(center_y, "REC");
    const auto seconds = elapsed.count();
    char text[128];
    std::snprintf(text, sizeof(text), "%02ld:%02ld:%02ld", seconds / 3600,
                  seconds / 60 % 60, seconds % 60);
    centered(center_y + radius + font->FontSize, text);
    std::snprintf(text, sizeof(text), "%d frames   %u dropped", frames,
                  dropped);
    centered(center_y + radius + font->FontSize * 2.5f, text);
    ImGui::PopFont();
    ImGui::Dummy(ImVec2(space.x, height));
}

int main(int argc, char* argv[]) {
    bool enable_diag_logging = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--diag-log") == 0 ||
            std::strcmp(argv[i], "--verbose-diagnostics") == 0) {
            enable_diag_logging = true;
        }
    }
    SdlGlGui sdl_gl_gui;
    GlobalOptions::DisableFrequencyMeters = true;
    // Setup Dear ImGui context
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();

    ImGui::StyleColorsDark();

    // Setup Platform/Renderer backends
    ImGui_ImplSDL2_InitForOpenGL(sdl_gl_gui.window, sdl_gl_gui.gl_context);
    ImGui_ImplOpenGL3_Init(sdl_gl_gui.glsl_version.c_str());

    // Build atlas
    io.Fonts->AddFontDefault();
    ImFontConfig temperature_font_config;
    temperature_font_config.SizePixels = 26.f;
    ImFont* temperature_font = io.Fonts->AddFontDefault(&temperature_font_config);
    ImFontConfig recording_font_config;
    recording_font_config.SizePixels = 39.0f;
    ImFont* recording_font = io.Fonts->AddFontDefault(&recording_font_config);
    unsigned char* tex_pixels = NULL;
    int tex_w, tex_h;
    io.Fonts->GetTexDataAsRGBA32(&tex_pixels, &tex_w, &tex_h);
    ImVec4 clear_color = ImVec4(0.00f, 0.00f, 0.00f, 1.00f);
    INectaCamera& cam = INectaCamera::Create();
    CameraStatus cam_status;
    const auto poll_interval = std::chrono::milliseconds(250);
    cam_status.last_poll = std::chrono::steady_clock::now() - poll_interval;
    bool done = false;
    bool request_quit_popup = false;
    enum class UiMode { Capture, Review };
    UiMode ui_mode = UiMode::Capture;
    nectar::TouchHandler touch_handler;
    std::atomic<uint32_t> frame_lost{0};
    g_frame_lost_counter = &frame_lost;

    NectarCapturer nc;
    nectar::JetsonTemperatures jetson;
    std::string output_dir;
    std::chrono::steady_clock::time_point recording_started;
    const auto save_toggle_debounce = std::chrono::milliseconds(500);
    auto last_save_toggle = std::chrono::steady_clock::now() -
                            save_toggle_debounce;
    auto allow_save_toggle = [&]() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_save_toggle < save_toggle_debounce) {
            return false;
        }
        last_save_toggle = now;
        return true;
    };
    nectar::ReviewController review_controller(temperature_font);
    auto start_capture_session = [&]() {
        if (nc.save.load() || nc.calibrating() || !cam_status.connected ||
            ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
            return;
        }
        std::stringstream ss;
        const auto now = std::chrono::system_clock::now();
        const time_t itt = std::chrono::system_clock::to_time_t(now);
        const auto gt = std::gmtime(&itt);
        ss << nectar::k_capture_root << "/" << std::put_time(gt, "%F-%H-%M-%S");
        review_controller.update_job(true);
        if (nc.start_saving(ss.str())) {
            recording_started = std::chrono::steady_clock::now();
            output_dir = ss.str();
        }
    };
    auto stop_capture_session = [&]() {
        if (!nc.save.load()) {
            return;
        }
        nc.stop_saving();
    };

    while (!done) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            touch_handler.handle_event(event, sdl_gl_gui.window);
            if (!touch_handler.should_ignore_event(event)) {
                ImGui_ImplSDL2_ProcessEvent(&event);
            }
            if (event.type == SDL_QUIT) request_quit_popup = true;
            if (event.type == SDL_WINDOWEVENT &&
                event.window.event == SDL_WINDOWEVENT_CLOSE &&
                event.window.windowID == SDL_GetWindowID(sdl_gl_gui.window))
                request_quit_popup = true;
            if (ui_mode == UiMode::Capture && event.type == SDL_KEYDOWN &&
                event.key.repeat == 0) {
                switch (event.key.keysym.sym) {
                    case SDLK_b:
                        start_capture_session();
                        break;
                    case SDLK_a:
                    case SDLK_c:
                        stop_capture_session();
                        break;
                    case SDLK_SPACE:
                        if (!allow_save_toggle()) break;
                        if (nc.save.load()) {
                            stop_capture_session();
                        } else {
                            start_capture_session();
                        }
                        break;
                }
            }
        }

        // Start the Dear ImGui frame
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        touch_handler.apply_to_imgui(sdl_gl_gui.window);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
        ImGui::Begin("nectar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoResize);
        const auto now = std::chrono::steady_clock::now();
        jetson.update(now);
        review_controller.update_job(nc.save.load() || nc.calibrating());
        if (ui_mode == UiMode::Capture) {
            if (nc.save.load() && nc.recording_failed()) nc.stop_saving();
            if (cam_status.connected && !nc.is_capture_running()) {
                nc.stop_capture_thread();
                nc.stop_saving();
                disconnect_camera(cam, cam_status);
                cam_status.last_error = nc.error_message();
                cam_status.last_poll = now;
            }
            if (now - cam_status.last_poll >= poll_interval) {
                cam_status.last_poll = now;
                if (!cam_status.connected) {
                    connect_camera(cam, cam_status, nc);
                }
            }
            const ImVec2 save_button_size(220.0f,
                                          nectar::k_slider_track_height);
            const ImVec2 quit_button_size(220.0f,
                                          nectar::k_slider_track_height);
            const float row_start_y = ImGui::GetCursorPosY();
            ImGui::BeginDisabled(!nc.save.load() &&
                                 (!cam_status.connected || !nc.ready_to_record()));
            if (nc.save.load()) {
                ImGui::PushStyleColor(ImGuiCol_Button,
                                      IM_COL32(180, 27, 38, 255));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                      IM_COL32(215, 36, 50, 255));
                ImGui::PushStyleColor(ImGuiCol_ButtonActive,
                                      IM_COL32(152, 21, 32, 255));
                if (ImGui::Button("Stop saving", save_button_size) &&
                    allow_save_toggle()) {
                    stop_capture_session();
                }
                ImGui::PopStyleColor(3);
            } else {
                if (ImGui::Button("Start saving", save_button_size) &&
                    cam_status.connected) {
                    if (allow_save_toggle()) {
                        start_capture_session();
                    }
                }
            }
            ImGui::EndDisabled();
            if (cam_status.connected && !nc.save.load()) {
                ImGui::SameLine(0, 16);
                nc.draw_calibration();
                ImGui::SameLine(850);
                ImGui::BeginDisabled(nc.calibrating());
                if (ImGui::Button("100 us", ImVec2(110, nectar::k_slider_track_height)))
                    nc.shutterspeed.store(nectar::default_shutter);
                ImGui::EndDisabled();
            }
            const float left = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
            const ImVec2 content_max = ImGui::GetWindowContentRegionMax();
            const float right_group_width =
                quit_button_size.x + save_button_size.x + 8.0f;
            const float right_group_x = std::max(
                ImGui::GetCursorPosX(), content_max.x - right_group_width);
            ImGui::SetCursorPos(ImVec2(right_group_x, row_start_y));
            ImGui::BeginDisabled(nc.save.load() || nc.calibrating());
            if (ImGui::Button("Review captures", save_button_size)) {
                ui_mode = UiMode::Review;
            }
            ImGui::EndDisabled();
            ImGui::SameLine(0.0f, 8.0f);
            if (ImGui::Button("Quit", quit_button_size)) {
                request_quit_popup = true;
            }
            draw_temperatures(temperature_font, nc.camera_temperature(), jetson,
                              left, right_group_x, row_start_y);
            if (!cam_status.connected) {
                ImGui::Text("Connect a camera to start saving.");
            }
            const bool recording = nc.save.load();
            if (!recording) {
                ImGui::BeginDisabled(nc.calibrating());
                bool cds_gain_enabled = nc.cds_gain.load() != 0;
                const float slider_width =
                    ImGui::GetContentRegionAvail().x * 0.24f;
                ImGui::BeginGroup();
                if (nectar::draw_large_checkbox_inline("CDS gain",
                                                       &cds_gain_enabled)) {
                    nc.cds_gain.store(cds_gain_enabled ? 1 : 0);
                }
                ImGui::EndGroup();
                ImGui::SameLine(0.0f, 24.0f);
                ImGui::BeginGroup();
                int analog_gain = nc.analog_gain.load();
                if (nectar::draw_thick_slider_int_width(
                        "Analog gain", &analog_gain, 0, nectar::max_gain, slider_width)) {
                    nc.analog_gain.store(analog_gain);
                }
                ImGui::EndGroup();
                ImGui::SameLine(0.0f, 24.0f);
                ImGui::BeginGroup();
                nc.draw_shutter_slider();
                ImGui::EndGroup();
                ImGui::EndDisabled();
                nc.draw_zoom_slider();
            } else {
                const nectar::CaptureSettings settings{
                    nc.cds_gain.load(), nc.analog_gain.load(),
                    nc.shutterspeed.load()};
                settings.draw();
                ImGui::TextWrapped("Saving to: %s", output_dir.c_str());
                const auto elapsed =
                    std::chrono::duration_cast<std::chrono::seconds>(
                        now - recording_started);
                draw_recording_status(recording_font, elapsed,
                                      nc.frame_id.load(), frame_lost.load());
            }

            try {
                if (cam_status.connected && !recording) {
                    nc.draw_preview();
                }
            } catch (const Exception& ex) {
                std::cerr << "Exception " << ex.Name() << " occurred"
                          << std::endl
                          << ex.Message() << std::endl;
                ImGui::Text("Exception %s %s", ex.Name(), ex.Message());
                nc.stop_capture_thread();
                disconnect_camera(cam, cam_status);
                nc.stop_saving();
            } catch (...) {
                std::cerr << "Unhandled exception" << std::endl;
                nc.stop_capture_thread();
                disconnect_camera(cam, cam_status);
                nc.stop_saving();
            }
        } else {
            const ImVec2 review_button_size(220.0f,
                                            nectar::k_slider_track_height);
            const ImVec2 quit_button_size(220.0f,
                                          nectar::k_slider_track_height);
            const float row_start_y = ImGui::GetCursorPosY();
            if (ImGui::Button("Back to Capture", review_button_size)) {
                review_controller.close_capture();
                ui_mode = UiMode::Capture;
            }
            if (!review_controller.mode_is_listing()) {
                ImGui::SameLine();
                if (ImGui::Button("Back to List", review_button_size)) {
                    review_controller.close_capture();
                }
            }
            const float left = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
            const ImVec2 content_max = ImGui::GetWindowContentRegionMax();
            const float right_x = std::max(ImGui::GetCursorPosX(),
                                           content_max.x - quit_button_size.x);
            ImGui::SetCursorPos(ImVec2(right_x, row_start_y));
            if (ImGui::Button("Quit", quit_button_size)) {
                request_quit_popup = true;
            }
            draw_temperatures(temperature_font, nc.camera_temperature(), jetson,
                              left, right_x, row_start_y);
            ImGui::Separator();
            review_controller.update(now);
            if (review_controller.mode_is_listing()) {
                review_controller.render_listing();
            } else {
                review_controller.render_review();
            }
        }
        static auto last_diag = std::chrono::steady_clock::now();
        static uint32_t last_acq_count = 0;
        static double last_acq_fps = 0.0;
        static uint32_t last_acq_total = 0;
        static uint32_t last_cam_acq_total = 0;
        static uint32_t last_cam_acq_delta = 0;
        static uint32_t last_lost_count = 0;
        static double last_lost_fps = 0.0;
        static uint32_t last_lost_total = 0;
        if (ui_mode == UiMode::Capture && cam_status.connected &&
            nc.is_capture_running()) {
            const auto dt =
                std::chrono::duration<double>(now - last_diag).count();
            if (dt >= 1.0) {
                const uint32_t acq_total = nc.get_acquired_count();
                const uint32_t acq_delta = acq_total >= last_acq_total
                                               ? (acq_total - last_acq_total)
                                               : acq_total;
                last_acq_total = acq_total;
                last_acq_count = acq_delta;
                last_acq_fps = acq_delta / dt;
                const uint32_t cam_acq_total = nc.get_cam_acquired_total();
                const uint32_t cam_delta =
                    cam_acq_total >= last_cam_acq_total
                        ? (cam_acq_total - last_cam_acq_total)
                        : cam_acq_total;
                last_cam_acq_total = cam_acq_total;
                last_cam_acq_delta = cam_delta;
                if (g_frame_lost_counter) {
                    const uint32_t lost_total =
                        static_cast<uint32_t>(g_frame_lost_counter->load());
                    const uint32_t lost_delta =
                        lost_total >= last_lost_total
                            ? (lost_total - last_lost_total)
                            : lost_total;
                    last_lost_total = lost_total;
                    last_lost_count = lost_delta;
                    last_lost_fps = lost_delta / dt;
                }
                const int64_t expected_interval = nc.get_expected_interval_ns();
                const double expected_fps =
                    expected_interval > 0 ? 1e9 / expected_interval : 0.0;
                const unsigned int cam_line_period = nc.get_cam_line_period();
                const float cam_frame_rate = nc.get_cam_frame_rate();
                const unsigned int cam_packet = nc.get_cam_packet_size();
                const unsigned int cam_packet_max =
                    nc.get_cam_max_packet_size();
                if (enable_diag_logging) {
                    std::cerr << "diag: acquired_fps=" << std::fixed
                              << std::setprecision(2) << last_acq_fps
                              << " acquired_frames=" << last_acq_count
                              << " cam_acquired_frames=" << last_cam_acq_delta
                              << " app_vs_cam_delta="
                              << (static_cast<int64_t>(last_cam_acq_delta) -
                                  static_cast<int64_t>(last_acq_count))
                              << " lost_fps=" << last_lost_fps
                              << " lost_frames=" << last_lost_count
                              << " expected_fps=" << expected_fps
                              << " expected_interval_ns=" << expected_interval
                              << " cam_line_period=" << cam_line_period
                              << " cam_frame_rate=" << cam_frame_rate
                              << " cam_packet=" << cam_packet
                              << " cam_packet_max=" << cam_packet_max
                              << std::endl;
                }
                last_diag = now;
            }
        }

        if (ui_mode == UiMode::Capture && cam_status.connected) {
            ImGui::BeginGroup();
            ImGui::Text("Camera: %s", cam_status.name.c_str());
            ImGui::Text("Serial: %s", cam_status.serial.c_str());
            ImGui::Text("USB link: %s", cam_status.usb_speed.c_str());
            ImGui::EndGroup();
            ImGui::SameLine(0, 24);
            ImGui::BeginGroup();
            ImGui::Text("Acquired FPS: %.2f", last_acq_fps);
            ImGui::Text("Acquired frames (1s): %u", last_acq_count);
            const int64_t expected_interval = nc.get_expected_interval_ns();
            ImGui::Text("Expected interval: %ld ns", expected_interval);
            if (expected_interval > 0) {
                const double expected_fps = 1e9 / expected_interval;
                ImGui::Text("Expected FPS: %.2f", expected_fps);
            }
            ImGui::EndGroup();
            ImGui::SameLine(0, 24);
            ImGui::BeginGroup();
            ImGui::Text("Dropped frames: %u", frame_lost.load());
            ImGui::Text("Lost FPS: %.2f", last_lost_fps);
            ImGui::Text("Lost frames (1s): %u", last_lost_count);
            ImGui::EndGroup();
        } else if (ui_mode == UiMode::Capture) {
            ImGui::Text("Camera: not connected");
            if (!cam_status.last_error.empty()) {
                ImGui::Text("Status: %s", cam_status.last_error.c_str());
            } else {
                ImGui::Text("Status: polling for camera...");
            }
        }
        if (request_quit_popup) {
            ImGui::OpenPopup("Confirm Quit");
            request_quit_popup = false;
        }
        if (ImGui::BeginPopupModal("Confirm Quit", nullptr,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            const ImVec2 confirm_button_size(180.0f,
                                             nectar::k_slider_track_height);
            ImGui::Text("Are you sure you want to exit?");
            if (ImGui::Button("Cancel", confirm_button_size)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            bool should_close = false;
            if (ImGui::Button("Quit", confirm_button_size)) {
                should_close = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Shut Down", confirm_button_size)) {
                std::system("sudo shutdown -h now");
                should_close = true;
            }
            if (should_close) {
                done = true;
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }

        ImGui::End();
        ImGui::PopStyleVar(1);
        ImGui::Render();
        glViewport(0, 0, (int)io.DisplaySize.x, (int)io.DisplaySize.y);
        glClearColor(clear_color.x * clear_color.w,
                     clear_color.y * clear_color.w,
                     clear_color.z * clear_color.w, clear_color.w);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        SDL_GL_SwapWindow(sdl_gl_gui.window);
    }
    nc.stop_capture_thread();
    nc.stop_saving();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();
    disconnect_camera(cam, cam_status);
    INectaCamera::Destroy(cam);
    return 0;
}
