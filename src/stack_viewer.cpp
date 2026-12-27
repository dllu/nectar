#include "stack_viewer.hpp"

#include <SDL.h>
#include <SDL_opengl.h>
#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>
#include <string>

#include "stack_image.hpp"
#include "utils.hpp"

namespace nectar {
namespace {

struct Layer {
    GLuint texture = 0;
    StackRegion region;

    ~Layer() { glDeleteTextures(1, &texture); }

    void upload(const StackImage& image) {
        const auto& r = image.region;
        GLint limit, alignment;
        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &limit);
        if (r.width > limit || r.height > limit)
            throw std::runtime_error("Stack exceeds texture size limit");
        if (!texture) glGenTextures(1, &texture);
        // JPEG widths need not be a multiple of four, unlike raw previews.
        glGetIntegerv(GL_UNPACK_ALIGNMENT, &alignment);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        upload_rgb_texture(texture, image.rgb.data(), r.width, r.height);
        glPixelStorei(GL_UNPACK_ALIGNMENT, alignment);
        if (glGetError() != GL_NO_ERROR)
            throw std::runtime_error("Cannot upload stack texture");
        region = r;
    }

    void draw(ImVec2 origin, float scale) const {
        if (!texture) return;
        float step = region.step * scale;
        ImVec2 a(origin.x + region.x * step, origin.y + region.y * step);
        ImVec2 b(a.x + region.width * step, a.y + region.height * step);
        ImGui::GetWindowDrawList()->AddImage(texture, a, b);
    }
};

float clamp_center(float position, float extent, float visible) {
    float edge = std::min(extent, visible) * 0.5f;
    return std::clamp(position, edge, extent - edge);
}

}  // namespace

struct StackViewer::Impl {
    explicit Impl(const std::filesystem::path& file) : path(file) { request({}); }

    ~Impl() {
        cancel = true;
        if (worker.valid()) worker.wait();
    }

    void request(StackRegion region) {
        try {
            worker = std::async(std::launch::async, [this, region] {
                return decode_stack(path, region, cancel);
            });
        } catch (const std::exception& e) {
            error = e.what();
        }
    }

    void poll() {
        if (!worker.valid() ||
            worker.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return;
        try {
            auto image = worker.get();
            if (!overview.texture) {
                width = image.full_width;
                height = image.full_height;
                overview.upload(image);
            } else {
                if (width != image.full_width || height != image.full_height)
                    throw std::runtime_error("Stack changed during decoding");
                detail.upload(image);
            }
        } catch (const std::exception& e) {
            error = e.what();
        }
    }

    // Keep the overview visible during a drag. Once motion settles, decode
    // the visible rectangle plus a margin for nearby pans, never a full stack.
    void refine(ImVec2 size) {
        if (worker.valid() || !error.empty() || ImGui::GetTime() < settle) return;
        int step = 1;
        while (step < overview.region.step &&
               (scale * step * 2 <= 1 || size.x > 4096 * scale * step ||
                size.y > 4096 * scale * step))
            step *= 2;
        if (step == overview.region.step) return;

        float span_x = size.x / scale, span_y = size.y / scale;
        const auto& r = detail.region;
        // Round-off at a texture boundary must not trigger a decode every frame.
        if (r.step == step &&
            r.x * step <= std::max(0.f, center.x - span_x / 2) + step &&
            r.y * step <= std::max(0.f, center.y - span_y / 2) + step &&
            (r.x + r.width) * step >= std::min(float(width), center.x + span_x / 2) - step &&
            (r.y + r.height) * step >= std::min(float(height), center.y + span_y / 2) - step)
            return;
        const int w = (width + step - 1) / step, h = (height + step - 1) / step;
        int rw = std::min({w, 4096, int(std::ceil(1.5f * span_x / step))});
        int rh = std::min({h, 4096, int(std::ceil(1.5f * span_y / step))});
        int x = std::clamp(int(center.x / step) - rw / 2, 0, w - rw);
        int y = std::clamp(int(center.y / step) - rh / 2, 0, h - rh);
        request({x, y, rw, rh, step});
    }

    // SDL's first finger is already the ImGui pointer. Use the distance and
    // midpoint of a second contact for simultaneous zoom and pan.
    bool pinch(ImVec2 mid, ImVec2& anchor, ImVec2& delta, float& zoom) {
        if (ImGui::IsItemActive()) {
            for (int i = 0; i < SDL_GetNumTouchDevices(); ++i) {
                auto id = SDL_GetTouchDevice(i);
                if (SDL_GetNumTouchFingers(id) != 2) continue;
                auto* a = SDL_GetTouchFinger(id, 0);
                auto* b = SDL_GetTouchFinger(id, 1);
                if (!a || !b) continue;
                auto size = ImGui::GetIO().DisplaySize;
                ImVec2 p((a->x + b->x) * size.x / 2, (a->y + b->y) * size.y / 2);
                float distance = std::hypot((a->x - b->x) * size.x, (a->y - b->y) * size.y);
                if (distance < 10) break;
                if (last_distance > 0) {
                    zoom *= distance / last_distance;
                    anchor = ImVec2(last_mid.x - mid.x, last_mid.y - mid.y);
                    delta = ImVec2(p.x - last_mid.x, p.y - last_mid.y);
                }
                last_distance = distance;
                last_mid = p;
                return true;
            }
        }
        last_distance = 0;
        return false;
    }

    void draw() {
        poll();
        if (!error.empty())
            ImGui::TextColored(ImVec4(1, .55f, .4f, 1), "Stack JPEG: %s", error.c_str());
        if (!overview.texture || !overview.region.step) {
            if (error.empty()) ImGui::TextDisabled("Loading stack...");
            return;
        }

        const ImVec2 button(88, 56);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(4, (button.y - ImGui::GetFontSize()) / 2));
        bool fit = ImGui::Button("Fit", button);
        ImGui::SameLine();
        bool actual = ImGui::Button("1:1", button);
        ImGui::SameLine();
        bool smaller = ImGui::Button("-", button);
        ImGui::SameLine();
        bool bigger = ImGui::Button("+", button);
        ImGui::SameLine(0, 18);
        ImGui::Text("%.1f%%   %d x %d", scale * 100, width, height);
        if (worker.valid()) {
            ImGui::SameLine();
            ImGui::TextDisabled("Loading detail...");
        }
        const char* hint = "Drag to pan   Pinch or scroll to zoom   Double-tap for 1:1 / fit";
        if (ImGui::GetWindowWidth() < 1620) hint = "Drag   Pinch / scroll   Double-tap";
        if (ImGui::GetWindowContentRegionMax().x - ImGui::GetItemRectMax().x >
            18 + ImGui::CalcTextSize(hint).x) {
            ImGui::SameLine(0, 18);
            ImGui::TextDisabled("%s", hint);
        }
        ImGui::PopStyleVar();

        ImVec2 size = ImGui::GetContentRegionAvail();
        if (size.x < 1 || size.y < 1) return;
        ImVec2 start = ImGui::GetCursorScreenPos();
        ImVec2 mid(start.x + size.x / 2, start.y + size.y / 2);
        ImGui::InvisibleButton("##stack", size);
        float minimum = std::min({1.f, size.x / width, size.y / height});
        if (scale == 0 || fit || (fitted && !actual && !bigger)) {
            scale = minimum;
            center = ImVec2(width / 2.f, height / 2.f);
        }
        float zoom = actual ? 1.f : smaller ? scale / 1.5f : bigger ? scale * 1.5f : scale;
        ImVec2 anchor{}, delta{};
        auto& io = ImGui::GetIO();
        if (!pinch(mid, anchor, delta, zoom)) {
            if (ImGui::IsItemActive() && ImGui::IsMouseDragging(0)) delta = io.MouseDelta;
            if (ImGui::IsItemHovered()) {
                ImVec2 cursor(io.MousePos.x - mid.x, io.MousePos.y - mid.y);
                if (ImGui::IsMouseDoubleClicked(0)) {
                    zoom = scale < 1.f ? 1.f : minimum;
                    center.x += cursor.x / scale;
                    center.y += cursor.y / scale;
                } else if (io.MouseWheel != 0) {
                    anchor = cursor;
                    zoom *= std::pow(1.25f, io.MouseWheel);
                }
            }
        }
        zoom = std::clamp(zoom, minimum, 4.f);
        if (scale != zoom || delta.x || delta.y || fit) settle = ImGui::GetTime() + 0.12;
        center.x += anchor.x / scale - (anchor.x + delta.x) / zoom;
        center.y += anchor.y / scale - (anchor.y + delta.y) / zoom;
        scale = zoom;
        fitted = scale == minimum;
        center.x = clamp_center(center.x, width, size.x / scale);
        center.y = clamp_center(center.y, height, size.y / scale);
        refine(size);

        auto* draw = ImGui::GetWindowDrawList();
        ImVec2 end(start.x + size.x, start.y + size.y);
        draw->AddRectFilled(start, end, IM_COL32(13, 16, 20, 255));
        ImVec2 origin(std::round(mid.x - center.x * scale),
                      std::round(mid.y - center.y * scale));
        draw->PushClipRect(ImVec2(std::max(start.x, origin.x), std::max(start.y, origin.y)),
                           ImVec2(std::min(end.x, origin.x + width * scale),
                                  std::min(end.y, origin.y + height * scale)), true);
        overview.draw(origin, scale);
        if (scale * overview.region.step > 1 && scale * detail.region.step > 0.5f)
            detail.draw(origin, scale);
        draw->PopClipRect();
    }

    std::filesystem::path path;
    std::atomic<bool> cancel{false};
    std::future<StackImage> worker;
    std::string error;
    Layer overview, detail;
    int width = 0, height = 0;
    ImVec2 center{}, last_mid{};
    float scale = 0, last_distance = 0;
    double settle = 0;
    bool fitted = true;
};

StackViewer::StackViewer() = default;
StackViewer::~StackViewer() = default;
void StackViewer::open(const std::filesystem::path& path) {
    close();
    impl_ = std::make_unique<Impl>(path);
}
void StackViewer::close() { impl_.reset(); }
void StackViewer::draw() { impl_->draw(); }

}  // namespace nectar
