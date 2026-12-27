#pragma once

#include <chrono>
#include <memory>

struct ImFont;

namespace nectar {

class ReviewController {
   public:
    explicit ReviewController(ImFont* label_font = nullptr);
    ~ReviewController();
    ReviewController(const ReviewController&) = delete;
    ReviewController& operator=(const ReviewController&) = delete;
    ReviewController(ReviewController&&) noexcept;
    ReviewController& operator=(ReviewController&&) noexcept;

    bool mode_is_listing() const;
    void close_capture();
    void update_job(bool recording);
    void update(std::chrono::steady_clock::time_point now);
    void render_listing();
    void render_review();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nectar
