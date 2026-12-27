#pragma once

#include <filesystem>
#include <memory>

namespace nectar {

// The caller owns the OpenGL context for the lifetime of an open stack.
class StackViewer {
   public:
    StackViewer();
    ~StackViewer();
    void open(const std::filesystem::path& path);
    void close();
    bool active() const { return impl_ != nullptr; }
    void draw();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nectar
