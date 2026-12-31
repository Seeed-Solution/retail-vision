// Controlled local file:// URI policy and Linux AllowDirAnchor / O_PATH opener
// (W1-1c M05).
#include "sources/file_url.h"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <vector>

namespace vb {
namespace {

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool has_ctrl_or_space(const std::string& s) {
    for (unsigned char c : s) {
        if (c < 0x20 || c == 0x7f || std::isspace(c)) return true;
    }
    return false;
}

bool split_strict_segments(const std::string& abs_path,
                           std::vector<std::string>& segs,
                           std::string& err,
                           bool allow_trailing_slash) {
    segs.clear();
    if (abs_path.empty() || abs_path[0] != '/') {
        err = "path must be absolute";
        return false;
    }
    size_t end = abs_path.size();
    if (allow_trailing_slash) {
        while (end > 1 && abs_path[end - 1] == '/') --end;
    }
    if (end <= 1) {
        err = "root '/' is not allowed";
        return false;
    }
    size_t pos = 1;
    while (pos <= end) {
        size_t slash = abs_path.find('/', pos);
        if (slash == std::string::npos || slash > end) slash = end;
        std::string seg = abs_path.substr(pos, slash - pos);
        if (seg.empty()) {
            err = "path contains empty segment";
            return false;
        }
        if (seg == "." || seg == "..") {
            err = "path contains '.' or '..' segment";
            return false;
        }
        segs.push_back(std::move(seg));
        if (slash == end) break;
        pos = slash + 1;
        if (pos == end) {
            err = "path must not end with '/'";
            return false;
        }
    }
    if (segs.empty()) {
        err = "path has no segments";
        return false;
    }
    return true;
}

struct AllowDirAnchor {
    std::mutex mu;
    bool initialized = false;
    UniqueFd root_fd;
    std::string root_prefix;
    dev_t root_dev = 0;
    ino_t root_ino = 0;

    void clear_locked() {
        initialized = false;
        root_fd.reset();
        root_prefix.clear();
        root_dev = 0;
        root_ino = 0;
    }

    bool init_from_env_locked(std::string& err) {
        clear_locked();
        const char* env = std::getenv("VB_ALLOW_FILE_DIR");
        if (!env || !*env) {
            err = "controlled file:// disabled: VB_ALLOW_FILE_DIR is not set";
            return false;
        }
        std::string raw(env);
        for (unsigned char c : raw) {
            if (c < 0x20 || c == 0x7f) {
                err = "VB_ALLOW_FILE_DIR contains control characters";
                return false;
            }
        }
        if (raw.find('\\') != std::string::npos) {
            err = "VB_ALLOW_FILE_DIR must not contain backslashes";
            return false;
        }
        std::vector<std::string> segs;
        if (!split_strict_segments(raw, segs, err, /*allow_trailing_slash=*/true)) {
            err = "invalid VB_ALLOW_FILE_DIR: " + err;
            return false;
        }

#if !defined(__linux__)
        err = "controlled file:// source requires Linux";
        return false;
#else
        UniqueFd cur(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        if (!cur) {
            err = std::string("failed to open '/': ") + std::strerror(errno);
            return false;
        }
        std::string canonical;
        for (const std::string& seg : segs) {
            UniqueFd next(::openat(cur.get(), seg.c_str(),
                                   O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
            if (!next) {
                err = "VB_ALLOW_FILE_DIR segment '" + seg + "' rejected (" +
                      std::strerror(errno) + ")";
                return false;
            }
            cur = std::move(next);
            canonical.push_back('/');
            canonical += seg;
        }
        struct stat st{};
        if (::fstat(cur.get(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            err = "VB_ALLOW_FILE_DIR is not a directory";
            return false;
        }
        root_fd = std::move(cur);
        root_prefix = std::move(canonical);
        root_dev = st.st_dev;
        root_ino = st.st_ino;
        initialized = true;
        return true;
#endif
    }
};

AllowDirAnchor& global_anchor() {
    static AllowDirAnchor anchor;
    return anchor;
}

}  // namespace

bool is_file_uri_prefix(const std::string& url) {
    if (url.size() < 5) return false;
    auto lo = [](char c) {
        return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    };
    return lo(url[0]) == 'f' && lo(url[1]) == 'i' && lo(url[2]) == 'l' &&
           lo(url[3]) == 'e' && url[4] == ':';
}

bool parse_file_uri(const std::string& url, std::string& decoded_path, std::string& err) {
    decoded_path.clear();
    err.clear();
    if (url.empty()) {
        err = "empty file url";
        return false;
    }
    if (has_ctrl_or_space(url)) {
        err = "file url contains whitespace or control characters";
        return false;
    }
    if (!is_file_uri_prefix(url)) {
        err = "url does not start with file:";
        return false;
    }
    if (url.size() < 8 || url[5] != '/' || url[6] != '/' || url[7] != '/') {
        err = "file url must use file:/// with empty authority and absolute path";
        return false;
    }
    const std::string raw = url.substr(7);  // begins with '/'
    if (raw.find('?') != std::string::npos || raw.find('#') != std::string::npos ||
        raw.find('\\') != std::string::npos) {
        err = "file url forbids query, fragment, and backslash";
        return false;
    }
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '%') {
            if (i + 2 >= raw.size()) {
                err = "file url has truncated percent-escape";
                return false;
            }
            const int hi = hex_val(raw[i + 1]);
            const int lo = hex_val(raw[i + 2]);
            if (hi < 0 || lo < 0) {
                err = "file url has invalid percent-escape";
                return false;
            }
            const unsigned char byte = static_cast<unsigned char>((hi << 4) | lo);
            if (byte == 0 || byte < 0x20 || byte == 0x7f) {
                err = "file url decoded NUL or control character";
                return false;
            }
            if (byte == '/' || byte == '\\') {
                err = "file url forbids encoded path separator (%2f/%5c)";
                return false;
            }
            out.push_back(static_cast<char>(byte));
            i += 2;
        } else {
            out.push_back(raw[i]);
        }
    }
    std::vector<std::string> segs;
    if (!split_strict_segments(out, segs, err, /*allow_trailing_slash=*/false)) {
        err = "invalid file url path: " + err;
        return false;
    }
    decoded_path = std::move(out);
    return true;
}

bool reload_allow_file_dir(std::string* err) {
    auto& a = global_anchor();
    std::lock_guard<std::mutex> lk(a.mu);
    std::string local_err;
    const char* env = std::getenv("VB_ALLOW_FILE_DIR");
    if (!env || !*env) {
        a.clear_locked();
        if (err) err->clear();
        return true;
    }
    const bool ok = a.init_from_env_locked(local_err);
    if (err) *err = local_err;
    return ok;
}

void reset_allow_file_dir_for_test() {
    auto& a = global_anchor();
    std::lock_guard<std::mutex> lk(a.mu);
    a.clear_locked();
}

bool open_controlled_file(const std::string& url, ValidatedFileSource& out, std::string& err) {
    out = ValidatedFileSource{};
    err.clear();
#if !defined(__linux__)
    (void)url;
    err = "controlled file:// source requires Linux /proc/self/fd";
    return false;
#else
    std::string decoded_path;
    if (!parse_file_uri(url, decoded_path, err)) return false;

    auto& anchor = global_anchor();
    std::lock_guard<std::mutex> lk(anchor.mu);
    if (!anchor.initialized) {
        if (!anchor.init_from_env_locked(err)) return false;
    }
    const std::string& prefix = anchor.root_prefix;
    if (decoded_path.size() <= prefix.size() + 1 ||
        decoded_path.compare(0, prefix.size(), prefix) != 0 ||
        decoded_path[prefix.size()] != '/') {
        err = "file path outside VB_ALLOW_FILE_DIR: " + decoded_path;
        return false;
    }
    const std::string rel = decoded_path.substr(prefix.size() + 1);
    std::vector<std::string> segs;
    {
        std::string seg_err;
        if (!split_strict_segments("/" + rel, segs, seg_err,
                                   /*allow_trailing_slash=*/false)) {
            err = "invalid relative file path: " + seg_err;
            return false;
        }
    }

    int cur_fd = anchor.root_fd.get();
    UniqueFd owned_dir;
    for (size_t i = 0; i + 1 < segs.size(); ++i) {
        UniqueFd next(::openat(cur_fd, segs[i].c_str(),
                               O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
        if (!next) {
            err = "cannot traverse directory segment '" + segs[i] + "': " +
                  std::strerror(errno);
            return false;
        }
        owned_dir = std::move(next);
        cur_fd = owned_dir.get();
    }

    const std::string& leaf = segs.back();
    UniqueFd path_fd(::openat(cur_fd, leaf.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC));
    if (!path_fd) {
        err = "cannot open file '" + leaf + "': " + std::strerror(errno);
        return false;
    }
    struct stat path_st{};
    if (::fstat(path_fd.get(), &path_st) != 0) {
        err = std::string("fstat on O_PATH failed: ") + std::strerror(errno);
        return false;
    }
    if (!S_ISREG(path_st.st_mode)) {
        err = "controlled file:// target must be a regular file";
        return false;
    }

    const std::string proc_path = "/proc/self/fd/" + std::to_string(path_fd.get());
    UniqueFd read_fd(::open(proc_path.c_str(), O_RDONLY | O_CLOEXEC));
    if (!read_fd) {
        err = std::string("failed to open verified inode via /proc/self/fd: ") +
              std::strerror(errno);
        return false;
    }
    struct stat read_st{};
    if (::fstat(read_fd.get(), &read_st) != 0 || !S_ISREG(read_st.st_mode) ||
        read_st.st_dev != path_st.st_dev || read_st.st_ino != path_st.st_ino) {
        err = "inode mismatch after /proc/self/fd open";
        return false;
    }
    if (::lseek(read_fd.get(), 0, SEEK_CUR) != 0) {
        err = "controlled file:// fd is not seekable at offset 0";
        return false;
    }

    out.proc_fd_path = "/proc/self/fd/" + std::to_string(read_fd.get());
    out.canonical_path = std::move(decoded_path);
    out.dev = read_st.st_dev;
    out.ino = read_st.st_ino;
    out.read_fd = std::move(read_fd);
    return true;
#endif
}

bool validate_controlled_file_url(const std::string& url, std::string& err) {
    ValidatedFileSource v;
    return open_controlled_file(url, v, err);
}

}  // namespace vb
