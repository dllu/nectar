#include "postprocess_job.hpp"

#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <vector>

namespace nectar {

PostprocessJob::~PostprocessJob() {
    if (!running()) return;
    cancel();
    // The child can still be unwinding a CUDA call. Drain until it finishes
    // so it can clean its staging directory even during application shutdown.
    while (running()) {
        update(false);
        if (running()) usleep(20000);
    }
}

void PostprocessJob::start(const std::filesystem::path& capture, Layout layout,
                           bool low_light) {
    if (running()) return;
    capture_ = capture.filename();
    failed_ = true;
    line_.clear();
    std::vector<std::string> args{NECTAR_POSTPROCESS, "--profile", "--output-dir",
                                  capture.parent_path() / "raw"};
    if (low_light) args.emplace_back("--low-light");
    if (layout == Layout::Pad) args.emplace_back("--pad-output-to-equal-widths");
    if (layout == Layout::Justify) {
        args.insert(args.end(), {"--justify", "--justify-padding", "original"});
    }
    args.emplace_back(capture);
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);

    int pipefd[2];
    if (pipe2(pipefd, O_CLOEXEC) < 0) {
        status_ = std::strerror(errno);
        return;
    }
    posix_spawn_file_actions_t actions;
    int error = posix_spawn_file_actions_init(&actions);
    if (!error) {
        if (fcntl(pipefd[0], F_SETFL, O_NONBLOCK) < 0) error = errno;
        if (!error) error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
        if (!error) error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
#if defined(__GLIBC__) && __GLIBC_PREREQ(2, 34)
        if (!error) error = posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#endif
        if (!error) error = posix_spawn(&pid_, argv[0], &actions, nullptr, argv.data(), environ);
        posix_spawn_file_actions_destroy(&actions);
    }
    close(pipefd[1]);
    if (error) {
        pid_ = -1;
        close(pipefd[0]);
        status_ = std::string("Cannot launch ") + argv[0] + " - " + std::strerror(error);
        return;
    }
    setpriority(PRIO_PROCESS, pid_, 10);
    output_ = pipefd[0];
    status_ = "Starting CUDA";
    failed_ = paused_ = cancelling_ = false;
}

void PostprocessJob::drain() {
    char buffer[2048];
    for (;;) {
        const ssize_t size = read(output_, buffer, sizeof(buffer));
        if (size <= 0) break;
        for (ssize_t i = 0; i < size; ++i) {
            if (buffer[i] == '\n' || buffer[i] == '\r') {
                if (!line_.empty() && !cancelling_) status_ = line_;
                line_.clear();
            } else if (line_.size() < 512) {
                line_.push_back(buffer[i]);
            }
        }
    }
}

void PostprocessJob::update(bool recording) {
    if (!running()) return;
    if (!cancelling_ && paused_ != recording) {
        if (kill(pid_, recording ? SIGSTOP : SIGCONT) == 0) paused_ = recording;
    }
    drain();
    int result = 0;
    pid_t child = waitpid(pid_, &result, WNOHANG);
    if (child == 0 || (child < 0 && errno == EINTR)) return;
    drain();
    close(output_);
    output_ = -1;
    pid_ = -1;
    if (child > 0 && WIFEXITED(result) && WEXITSTATUS(result) == 0) {
        status_ = "Saved DNGs, JPEGs and stack in raw/";
    } else if (cancelling_) {
        status_ = "Cancelled";
    } else {
        failed_ = true;
        if (child > 0 && WIFSIGNALED(result)) {
            status_ = "Worker stopped by signal " + std::to_string(WTERMSIG(result));
        } else {
            status_ = "Failed - " + status_;
        }
    }
    cancelling_ = false;
}

void PostprocessJob::cancel() {
    if (!running() || cancelling_) return;
    cancelling_ = true;
    status_ = "Cancelling";
    kill(pid_, SIGINT);
    if (paused_) kill(pid_, SIGCONT);
}

}  // namespace nectar
