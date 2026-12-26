#pragma once

#include <SDL.h>
#include <SDL_opengl.h>
#include <imgui.h>

#include "calibration.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace nectar {

inline constexpr const char* k_capture_root = "/home/dllu/pictures/linescan";
inline constexpr float k_slider_track_height = 70.0f;
inline constexpr float k_slider_corner_radius = 20.0f;
inline constexpr float k_button_height = 30.0f;

struct CaptureSettings {
    std::optional<int> cds_gain;
    std::optional<int> analog_gain;
    std::optional<int> shutterspeed;

    void draw() const;
};

void upload_rgb_texture(GLuint texture, const uint8_t* pixels, int width,
                        int height);

class RawHistogram {
   public:
    void update(const uint16_t* raw, int rows, const Dark& dark, uint8_t* rgb);
    void draw() const;

   private:
    std::array<std::array<int, 4096>, 4> bins{};
    int samples = 0;
};

class PreviewDisplay {
   public:
    explicit PreviewDisplay(int width) : width_(width), crop_width_(width / 4) {
        center_zoom();
    }

    void draw_zoom_slider();
    void draw_images(ImTextureID texture, int height,
                     bool flip_horizontal = true) const;
    void center_zoom() { offset_ = (width_ - crop_width_) / 2; }

   private:
    float display_width() const;
    const int width_;
    const int crop_width_;
    int offset_;
};

bool draw_thick_slider_int(const char* label, int* value, int min_value,
                           int max_value);
bool draw_thick_slider_int_width(const char* label, int* value, int min_value,
                                 int max_value, float max_width);
bool draw_large_checkbox(const char* label, bool* value);
bool draw_large_checkbox_inline(const char* label, bool* value);
void configure_sdl_touch();

class TouchHandler {
   public:
    bool handle_event(const SDL_Event& event, SDL_Window* window);
    void apply_to_imgui(SDL_Window* window);
    bool should_ignore_event(const SDL_Event& event) const;
    void reset();

   private:
    bool active_ = false;
    SDL_FingerID finger_id_ = 0;
    float norm_x_ = 0.0f;
    float norm_y_ = 0.0f;
    bool have_pos_ = false;
    bool pending_down_ = false;
    bool pending_up_ = false;
    bool button_down_ = false;
};

}  // namespace nectar
