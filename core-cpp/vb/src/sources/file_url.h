// Controlled local file:// URI policy and TOCTOU-resistant Linux fd opener
// (W1-1c M05). Compiled unconditionally into vb_core (no GStreamer dependency).
#pragma once

#include <sys/types.h>
#include <unistd.h>

#include <cstdint>
#include <string>

namespace vb {

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd) {}
    ~UniqueFd() { reset(); }

    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;

    UniqueFd(UniqueFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    UniqueFd& operator=(UniqueFd&& other) noexcept {
        if (this != &other) {
            reset();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    int get() const noexcept { return fd_; }
    bool valid() const noexcept { return fd_ >= 0; }
    explicit operator bool() const noexcept { return valid(); }

    int release() noexcept {
        int fd = fd_;
        fd_ = -1;
        return fd;
    }

    void reset(int fd = -1) noexcept {
        if (fd_ >= 0) ::close(fd_);
        fd_ = fd;
    }

private:
    int fd_ = -1;
};

struct ValidatedFileSource {
    UniqueFd read_fd;
    std::string proc_fd_path;
    std::string canonical_path;
    dev_t dev = 0;
    ino_t ino = 0;
};

// True iff url begins with ASCII case-insensitive "file:" (regardless of
// whether the rest is well-formed). Every such string enters the file policy
// branch and can never fall back to DevPipeline or RTSP.
bool is_file_uri_prefix(const std::string& url);

// Strict lexical check + single-pass percent decode for file:///... URIs.
// Rejects whitespace, control chars, non-empty authority, query/fragment,
// backslashes, %00, %2f/%5c, empty segments, and . / .. segments.
bool parse_file_uri(const std::string& url, std::string& decoded_path, std::string& err);

// Re-anchors the process-wide AllowDirAnchor from the current VB_ALLOW_FILE_DIR
// environment variable (clearing the anchor if unset). Intended for tests and
// explicit operator root reload.
bool reload_allow_file_dir(std::string* err = nullptr);

// Clears the pinned AllowDirAnchor without reading VB_ALLOW_FILE_DIR (test aid).
void reset_allow_file_dir_for_test();

// Validates a file:/// URI against the pinned AllowDirAnchor, walks from the
// pinned root_fd with O_NOFOLLOW, verifies S_ISREG via non-blocking O_PATH,
// opens a fresh read fd via /proc/self/fd/<path_fd>, and re-verifies
// (st_dev, st_ino) + lseek == 0.
bool open_controlled_file(const std::string& url, ValidatedFileSource& out, std::string& err);

// Validates a controlled file:/// URI (full anchor + O_PATH + read_fd check,
// immediately releasing the fd).
bool validate_controlled_file_url(const std::string& url, std::string& err);

}  // namespace vb
