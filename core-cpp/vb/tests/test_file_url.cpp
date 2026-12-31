// Controlled file:// URL policy and Linux AllowDirAnchor / O_PATH unit tests
// (W1-1c M05). Compiled unconditionally (G1 + G4, zero GStreamer dependency).
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "check.h"
#include "sources/file_url.h"
#include "sources/gst_source.h"

namespace fs = std::filesystem;

namespace {

int count_open_fds() {
    int count = 0;
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') ++count;
    }
    ::closedir(d);
    return count;
}

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string old_val;
    explicit EnvGuard(const char* k) : key(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old_val = v;
        }
    }
    ~EnvGuard() {
        if (had) ::setenv(key.c_str(), old_val.c_str(), 1);
        else ::unsetenv(key.c_str());
        vb::reload_allow_file_dir();
    }
};

std::string make_temp_dir(const char* tag) {
    std::string tmpl = std::string("/tmp/vb_file_url_") + tag + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* res = ::mkdtemp(buf.data());
    CHECK(res != nullptr);
    return std::string(res);
}

void write_file(const fs::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary);
    f << content;
    CHECK(f.good());
}

void test_lexical_and_no_dev_fallback() {
    EnvGuard prod_guard("VB_PRODUCTION");
    ::unsetenv("VB_PRODUCTION");
    std::string path, err;

    // Every case-insensitive "file:" prefix enters file policy and never falls
    // back to DevPipeline even in dev mode.
    const char* bad_file_urls[] = {
        "file:/tmp/a.mp4", "file:a.mp4", "file://host/tmp/a.mp4", "file://",
        "FILE:///tmp/a.mp4?x=1", "file:///tmp/a.mp4#frag", "file:///tmp/a\\b.mp4",
        "file:///tmp/a%00b.mp4", "file:///tmp/a%2fb.mp4", "file:///tmp/a%2Fb.mp4",
        "file:///tmp/a%5cb.mp4", "file:///tmp/a%2", "file:///tmp/a%ZZ.mp4",
        "file:///tmp/a%0a.mp4", "file:///tmp//a.mp4", "file:///tmp/a/",
        "file:///tmp/./a.mp4", "file:///tmp/../etc/passwd", "file:///tmp/space file.mp4",
        " file:///tmp/a.mp4", "file:///tmp/a.mp4 ",
    };
    for (const char* u : bad_file_urls) {
        CHECK(!vb::parse_file_uri(u, path, err) && !err.empty());
        std::string cerr;
        CHECK(vb::classify_source_url(u, cerr) == vb::SourceUrlKind::Rejected && !cerr.empty());
    }

    CHECK(vb::parse_file_uri("FILE:///tmp/sub/clip%20name.mp4", path, err));
    CHECK(path == "/tmp/sub/clip name.mp4");
    std::printf("file_url: lexical rules & zero DevPipeline fallback OK\n");
}

void test_anchor_opath_fifo_symlinks_and_fd_hygiene() {
    EnvGuard allow_guard("VB_ALLOW_FILE_DIR");
    const fs::path base = make_temp_dir("anchor");
    const fs::path allow = base / "allow";
    const fs::path sibling = base / "allow_evil";
    const fs::path sub = allow / "sub";
    const fs::path outside = base / "outside.mp4";
    const fs::path inside = allow / "clip.mp4";
    const fs::path nested = sub / "nested.mp4";
    const fs::path fifo_path = allow / "hang.fifo";
    const fs::path sym_out = allow / "sym_out.mp4";
    const fs::path sym_in = allow / "sym_in.mp4";
    const fs::path sym_dir = allow / "sym_dir";
    const fs::path sym_root = base / "sym_allow";

    fs::create_directories(sub);
    fs::create_directories(sibling);
    write_file(inside, "valid-mp4-data");
    write_file(nested, "nested-mp4-data");
    write_file(outside, "secret-data");
    write_file(sibling / "clip.mp4", "sibling-data");
    CHECK(::mkfifo(fifo_path.c_str(), 0600) == 0);
    fs::create_symlink(outside, sym_out);
    fs::create_symlink(inside, sym_in);
    fs::create_directory_symlink(sub, sym_dir);
    fs::create_directory_symlink(allow, sym_root);

    std::string err;
    vb::ValidatedFileSource vf;

    // 1. Unset VB_ALLOW_FILE_DIR rejects all file:/// URIs.
    ::unsetenv("VB_ALLOW_FILE_DIR");
    vb::reload_allow_file_dir();
    CHECK(!vb::open_controlled_file("file://" + inside.string(), vf, err));

    // 2. Root '/' or symlinked VB_ALLOW_FILE_DIR is rejected.
    ::setenv("VB_ALLOW_FILE_DIR", "/", 1);
    CHECK(!vb::reload_allow_file_dir(&err));
    ::setenv("VB_ALLOW_FILE_DIR", sym_root.c_str(), 1);
    CHECK(!vb::reload_allow_file_dir(&err));

    // 3. Valid anchor accepts regular files inside, rejects everything else.
    ::setenv("VB_ALLOW_FILE_DIR", allow.c_str(), 1);
    CHECK(vb::reload_allow_file_dir(&err));

    const int fd_baseline = count_open_fds();
    CHECK(fd_baseline > 0);

    // Valid leaf & nested regular files succeed and release fd cleanly.
    {
        vb::ValidatedFileSource ok;
        CHECK(vb::open_controlled_file("file://" + inside.string(), ok, err));
        CHECK(ok.read_fd.valid());
        CHECK(ok.proc_fd_path == "/proc/self/fd/" + std::to_string(ok.read_fd.get()));
        char buf[32] = {};
        ssize_t n = ::read(ok.read_fd.get(), buf, sizeof(buf));
        CHECK(n == 14 && std::memcmp(buf, "valid-mp4-data", 14) == 0);
    }
    {
        vb::ValidatedFileSource ok;
        CHECK(vb::open_controlled_file("file://" + nested.string(), ok, err));
        CHECK(ok.read_fd.valid());
    }
    CHECK(count_open_fds() == fd_baseline);

    // Non-blocking FIFO rejection (no writer attached: must return immediately).
    {
        auto t0 = std::chrono::steady_clock::now();
        CHECK(!vb::open_controlled_file("file://" + fifo_path.string(), vf, err));
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        CHECK(ms < 500);
    }

    // Reject symlinks (inside, outside, intermediate dir), directory self,
    // sibling prefix, and missing files; zero FD leak.
    CHECK(!vb::open_controlled_file("file://" + sym_out.string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + sym_in.string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + (sym_dir / "nested.mp4").string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + allow.string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + sub.string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + (sibling / "clip.mp4").string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + outside.string(), vf, err));
    CHECK(!vb::open_controlled_file("file://" + (allow / "missing.mp4").string(), vf, err));
    CHECK(count_open_fds() == fd_baseline);

    // 4. Pinned root_fd isolation: swapping the directory on disk at the same
    //    path without reload_allow_file_dir() must NOT read the new dir's file.
    const fs::path moved = base / "allow_old";
    fs::rename(allow, moved);
    fs::create_directories(allow);
    write_file(allow / "swapped_only.mp4", "evil-new-dir-file");
    write_file(allow / "clip.mp4", "evil-replacement");

    CHECK(!vb::open_controlled_file("file://" + (allow / "swapped_only.mp4").string(), vf, err));
    {
        vb::ValidatedFileSource ok;
        CHECK(vb::open_controlled_file("file://" + inside.string(), ok, err));
        char buf[32] = {};
        ssize_t n = ::read(ok.read_fd.get(), buf, sizeof(buf));
        // Must read original inode content from pinned root_fd, not replacement!
        CHECK(n == 14 && std::memcmp(buf, "valid-mp4-data", 14) == 0);
    }
    CHECK(count_open_fds() == fd_baseline);

    vb::reset_allow_file_dir_for_test();
    fs::remove_all(base);
    std::printf("file_url: anchor, O_PATH FIFO, symlinks, root-swap & fd hygiene OK\n");
}

}  // namespace

int main() {
    test_lexical_and_no_dev_fallback();
    test_anchor_opath_fifo_symlinks_and_fd_hygiene();
    std::printf("test_file_url: all checks passed\n");
    return 0;
}
