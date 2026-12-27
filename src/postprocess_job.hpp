#pragma once

#include <sys/types.h>

#include <filesystem>
#include <string>

namespace nectar {

// The UI owns one worker across changes of capture and screen.
class PostprocessJob {
   public:
    enum class Layout { Automatic, Pad, Justify };
    PostprocessJob() = default;
    ~PostprocessJob();
    PostprocessJob(const PostprocessJob&) = delete;
    PostprocessJob& operator=(const PostprocessJob&) = delete;

    void start(const std::filesystem::path& capture, Layout layout, bool low_light);
    void update(bool recording);
    void cancel();
    bool running() const { return pid_ > 0; }
    bool cancelling() const { return cancelling_; }
    bool failed() const { return failed_; }
    const std::string& capture() const { return capture_; }
    const std::string& status() const { return status_; }

   private:
    void drain();
    pid_t pid_ = -1;
    int output_ = -1;
    bool paused_ = false;
    bool cancelling_ = false;
    bool failed_ = false;
    std::string capture_, status_, line_;
};

}  // namespace nectar
