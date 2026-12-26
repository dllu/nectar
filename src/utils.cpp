#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nectar {

void configure_sdl_touch() {
    SDL_SetHint(SDL_HINT_TOUCH_MOUSE_EVENTS, "0");
    SDL_SetHint(SDL_HINT_MOUSE_TOUCH_EVENTS, "0");
}

bool TouchHandler::handle_event(const SDL_Event& event, SDL_Window* window) {
    if (event.type != SDL_FINGERDOWN && event.type != SDL_FINGERMOTION &&
        event.type != SDL_FINGERUP) {
        return false;
    }
    const SDL_FingerID finger_id = event.tfinger.fingerId;
    if (event.type == SDL_FINGERDOWN) {
        if (active_) {
            return false;
        }
        active_ = true;
        finger_id_ = finger_id;
        pending_down_ = true;
    } else if (!active_ || finger_id != finger_id_) {
        return false;
    }

    norm_x_ = event.tfinger.x;
    norm_y_ = event.tfinger.y;
    have_pos_ = true;

    if (event.type == SDL_FINGERUP) {
        pending_up_ = true;
        active_ = false;
    }
    return true;
}

void TouchHandler::apply_to_imgui(SDL_Window* window) {
    if (window == nullptr) {
        return;
    }
    if (!have_pos_ && !pending_down_ && !pending_up_ && !active_ &&
        !button_down_) {
        // On the Jetson, i3 can tile a borderless window while SDL still
        // reports its original centered position. Override ImGui's global
        // cursor fallback with window-relative coordinates when hovered.
        if (SDL_GetMouseFocus() == window) {
            int x, y;
            SDL_GetMouseState(&x, &y);
            ImGui::GetIO().AddMousePosEvent(static_cast<float>(x),
                                            static_cast<float>(y));
        }
        return;
    }
    int window_w = 0;
    int window_h = 0;
    SDL_GetWindowSize(window, &window_w, &window_h);
    if (window_w <= 0 || window_h <= 0) {
        return;
    }

    ImGuiIO& io = ImGui::GetIO();
    io.AddMouseSourceEvent(ImGuiMouseSource_TouchScreen);
    if (have_pos_ &&
        (active_ || button_down_ || pending_down_ || pending_up_)) {
        const float pos_x = norm_x_ * window_w;
        const float pos_y = norm_y_ * window_h;
        io.AddMousePosEvent(pos_x, pos_y);
    }
    if (pending_down_) {
        io.AddMouseButtonEvent(0, true);
        button_down_ = true;
        pending_down_ = false;
    }
    if (pending_up_) {
        io.AddMouseButtonEvent(0, false);
        button_down_ = false;
        pending_up_ = false;
    }
    if (!active_ && !button_down_) {
        have_pos_ = false;
    }
}

void TouchHandler::reset() {
    active_ = false;
    finger_id_ = 0;
    norm_x_ = 0.0f;
    norm_y_ = 0.0f;
    have_pos_ = false;
    pending_down_ = false;
    pending_up_ = false;
    button_down_ = false;
}

bool TouchHandler::should_ignore_event(const SDL_Event& event) const {
    if (event.type == SDL_MOUSEBUTTONDOWN || event.type == SDL_MOUSEBUTTONUP) {
        return event.button.which == SDL_TOUCH_MOUSEID;
    }
    if (event.type == SDL_MOUSEMOTION) {
        return event.motion.which == SDL_TOUCH_MOUSEID;
    }
    if (event.type == SDL_MOUSEWHEEL) {
        return event.wheel.which == SDL_TOUCH_MOUSEID;
    }
    return false;
}

static bool draw_slider_track(int* value, int min_value, int max_value,
                              float slider_width, float handle_width) {
    const int range = max_value - min_value;
    const float slider_height = k_slider_track_height;
    const float slider_travel = std::max(slider_width - handle_width, 0.0f);
    const ImVec2 slider_pos = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##thick_slider",
                           ImVec2(slider_width, slider_height));
    bool changed = false;
    const bool interacting =
        (ImGui::IsItemActive() && ImGui::GetIO().MouseDown[0]) ||
        (ImGui::IsItemHovered() && ImGui::IsMouseClicked(0));
    if (interacting && slider_travel > 0.0f) {
        const float x = ImGui::GetIO().MousePos.x - slider_pos.x -
                        handle_width * 0.5f;
        const float t = std::clamp(x / slider_travel, 0.0f, 1.0f);
        const int new_value =
            min_value + static_cast<int>(std::round(t * range));
        changed = new_value != *value;
        *value = new_value;
    }
    const float normalized =
        std::clamp(static_cast<float>(*value - min_value) / range, 0.0f, 1.0f);
    const float handle_x = slider_pos.x + normalized * slider_travel;
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const ImU32 track_color = ImGui::GetColorU32(ImGuiCol_FrameBg);
    const ImU32 border_color = ImGui::GetColorU32(ImGuiCol_Border);
    const ImU32 handle_color = ImGui::GetColorU32(ImGuiCol_SliderGrab);
    ImVec2 slider_end(slider_pos.x + slider_width,
                      slider_pos.y + slider_height);
    const float rounding =
        std::min(k_slider_corner_radius, slider_height * 0.5f);
    draw_list->AddRectFilled(slider_pos, slider_end, track_color, rounding);
    ImVec2 handle_min(handle_x, slider_pos.y);
    ImVec2 handle_max(handle_x + handle_width, slider_pos.y + slider_height);
    draw_list->AddRectFilled(handle_min, handle_max, handle_color, rounding);
    draw_list->AddRect(handle_min, handle_max, border_color, rounding);
    ImGui::Spacing();
    return changed;
}

bool draw_thick_slider_int(const char* label, int* value, int min_value,
                           int max_value) {
    return draw_thick_slider_int_width(label, value, min_value, max_value,
                                       -1.0f);
}

bool draw_thick_slider_int_width(const char* label, int* value, int min_value,
                                 int max_value, float max_width) {
    if (max_value <= min_value) return false;
    ImGui::Text("%s: %d", label, *value);
    ImGui::PushID(label);
    float width = ImGui::GetContentRegionAvail().x;
    if (max_width > 0.0f) width = std::min(width, max_width);
    width = std::max(width, 100.0f);
    const bool changed = draw_slider_track(value, min_value, max_value, width,
                                           std::max(50.0f, width * 0.12f));
    ImGui::PopID();
    return changed;
}

void CaptureSettings::draw() const {
    if (!cds_gain && !analog_gain && !shutterspeed) {
        ImGui::TextDisabled("Capture settings unavailable");
        return;
    }
    ImGui::TextUnformatted("Capture settings");
    if (cds_gain) {
        ImGui::SameLine(0, 24);
        ImGui::Text("CDS gain: %s", *cds_gain ? "on" : "off");
    }
    if (analog_gain) {
        ImGui::SameLine(0, 24);
        ImGui::Text("Analog gain: %d", *analog_gain);
    }
    if (shutterspeed) {
        ImGui::SameLine(0, 24);
        ImGui::Text("Shutter: %.1f µs (%d x 100 ns)", *shutterspeed / 10.0,
                    *shutterspeed);
    }
}

void upload_rgb_texture(GLuint texture, const uint8_t* pixels, int width,
                        int height) {
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGB,
                 GL_UNSIGNED_BYTE, pixels);
}

void RawHistogram::update(const uint16_t* raw, int rows, const Dark& dark,
                          uint8_t* rgb) {
    bins = {};
    samples = rows / 2 * sensor_width / 2;
    for (int line = 0; line < rows / 2; ++line, raw += sites) {
        for (int x = 0; x < sensor_width; x += 2) {
            const int indices[] = {sensor_width + x, sensor_width + x + 1,
                                   x, x + 1};
            int display[4];
            for (int c = 0; c < 4; ++c) {
                const int i = indices[c];
                const int value = raw[i];
                ++bins[c][value >> 4];
                // The histogram always counts the original ADC codes.
                const int black = dark ? static_cast<int>(dark->mean[i]) : 0;
                display[c] = std::max(0, value - black) >> 8;
            }
            *rgb++ = display[0];
            *rgb++ = (display[1] + display[2]) / 2;
            *rgb++ = display[3];
        }
    }
}

void RawHistogram::draw() const {
    static constexpr const char* labels[] = {"R", "G1", "G2", "B"};
    static constexpr ImU32 colors[] = {
        IM_COL32(255, 118, 95, 255), IM_COL32(82, 222, 140, 255),
        IM_COL32(182, 228, 94, 255), IM_COL32(103, 176, 255, 255)};
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const int width = std::clamp(static_cast<int>(avail.x * .30f), 180, 512);
    const float height = std::clamp((avail.y - 32) / 4, 20.f, 51.f);
    ImGui::BeginGroup();
    auto* draw = ImGui::GetWindowDrawList();
    for (int c = 0; c < 4; ++c) {
        const auto& plane = bins[c];
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const int plot_width = width - 150;
        ImGui::Dummy(ImVec2(width, height));
        draw->AddRectFilled(pos, ImVec2(pos.x + plot_width, pos.y + height),
                            IM_COL32(27, 32, 39, 255));
        // Pool by peak to keep single-code spikes visible at screen resolution.
        const float scale = (height - 1) / std::log1p(samples);
        for (int x = 0; x < plot_width; ++x) {
            const auto first = plane.begin() + x * 4096 / plot_width;
            const auto end = plane.begin() + (x + 1) * 4096 / plot_width;
            const int count = *std::max_element(first, end);
            if (!count) continue;
            const float y = pos.y + height;
            draw->AddLine(ImVec2(pos.x + x, y),
                          ImVec2(pos.x + x, y - scale * std::log1p(count)),
                          colors[c]);
        }
        char text[96];
        std::snprintf(text, sizeof(text), "%2s  0    %7.3f%%\n    4095 %7.3f%%",
                      labels[c], 100.0 * plane.front() / samples,
                      100.0 * plane.back() / samples);
        draw->AddText(ImVec2(pos.x + plot_width + 8, pos.y), colors[c], text);
    }
    ImGui::EndGroup();
}

float PreviewDisplay::display_width() const {
    return std::clamp(ImGui::GetContentRegionAvail().x, 1.0f,
                      static_cast<float>(width_));
}

void PreviewDisplay::draw_zoom_slider() {
    ImGui::TextUnformatted("Zoom preview position");
    ImGui::PushID("crop_slider");
    const float width = display_width();
    draw_slider_track(&offset_, 0, width_ - crop_width_, width,
                      width * crop_width_ / width_);
    ImGui::PopID();
}

void PreviewDisplay::draw_images(ImTextureID texture, int height,
                                 bool flip_horizontal) const {
    const float width = display_width();
    const ImVec2 size(width,
                      std::max(1.0f, std::round(height * width / width_)));
    // Sensor position runs along X. Keep the slider in display coordinates
    // and apply the camera's orientation to both views of the same texture.
    const auto u = [&](int x) {
        const float t = static_cast<float>(x) / width_;
        return flip_horizontal ? 1.0f - t : t;
    };
    ImGui::Image(texture, size, ImVec2(u(0), 0), ImVec2(u(width_), 1));
    ImGui::Image(texture, size, ImVec2(u(offset_), 0),
                 ImVec2(u(offset_ + crop_width_), 1));
}

static bool draw_large_checkbox_impl(const char* label, bool* value,
                                     bool add_spacing) {
    ImGui::Text("%s: %s", label, *value ? "on" : "off");
    ImGui::PushID(label);
    const ImVec2 box_size(k_slider_track_height, k_slider_track_height);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("##large_checkbox", box_size);
    const bool clicked = ImGui::IsItemClicked();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    const float rounding =
        std::min(k_slider_corner_radius, k_slider_track_height * 0.5f);
    const ImU32 bg_color = ImGui::GetColorU32(ImGuiCol_FrameBg);
    const ImU32 active_color = ImGui::GetColorU32(ImGuiCol_SliderGrabActive);
    const ImU32 border_color = ImGui::GetColorU32(ImGuiCol_Border);
    const ImU32 check_color = ImGui::GetColorU32(ImGuiCol_CheckMark);
    const ImVec2 box_end(pos.x + box_size.x, pos.y + box_size.y);
    draw_list->AddRectFilled(pos, box_end, *value ? active_color : bg_color,
                             rounding);
    draw_list->AddRect(pos, box_end, border_color, rounding);
    if (*value) {
        const ImVec2 start(pos.x + box_size.x * 0.25f,
                           pos.y + box_size.y * 0.55f);
        const ImVec2 mid(pos.x + box_size.x * 0.45f,
                         pos.y + box_size.y * 0.75f);
        const ImVec2 end(pos.x + box_size.x * 0.75f, pos.y + box_size.y * 0.3f);
        draw_list->AddLine(start, mid, check_color, 5.0f);
        draw_list->AddLine(mid, end, check_color, 5.0f);
    }
    bool changed = false;
    if (clicked) {
        *value = !*value;
        changed = true;
    }
    if (add_spacing) {
        ImGui::Dummy(ImVec2(0.0f, 10.0f));
    }
    ImGui::PopID();
    return changed;
}

bool draw_large_checkbox(const char* label, bool* value) {
    return draw_large_checkbox_impl(label, value, true);
}

bool draw_large_checkbox_inline(const char* label, bool* value) {
    return draw_large_checkbox_impl(label, value, false);
}

}  // namespace nectar
