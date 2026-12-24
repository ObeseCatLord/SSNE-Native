#include "updater.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <thread>
#include <vector>

#include "gc/sha256.h"
#include "gc/zip.h"
#include "platform.h"

namespace fs = std::filesystem;

namespace updater {
namespace {

fs::path P(const std::string& s) { return fs::u8path(s); }
std::string S(const fs::path& p) {
    auto u = p.u8string();
    return std::string(u.begin(), u.end());
}

const char* kLatestUrl = "https://api.github.com/repos/SashexSRB/SSNE-Native/releases/latest";
const char* kReleases = "https://github.com/SashexSRB/SSNE-Native/releases/download/";
#ifdef _WIN32
const char* kAssetSuffix = "-Windows-x64.zip";
const char* kLauncherName = "SSNE-Native.exe";
#else
#if defined(__aarch64__)
const char* kAssetSuffix = "-Linux-aarch64.tar.gz";
#else
const char* kAssetSuffix = "-Linux-x86_64.tar.gz";
#endif
const char* kLauncherName = "SSNE-Native";
#endif
const char* kLeftovers = "update-leftovers.txt";

// The string value of the next "key": "..." at or after `from` (GitHub's JSON: no escapes in the values we read).
std::string json_string(const std::string& js, const std::string& key, size_t from, size_t* at = nullptr) {
    size_t k = js.find("\"" + key + "\"", from);
    if (k == std::string::npos) return {};
    size_t q = js.find('"', js.find(':', k) + 1);
    if (q == std::string::npos) return {};
    size_t e = js.find('"', q + 1);
    if (e == std::string::npos) return {};
    if (at) *at = e;
    return js.substr(q + 1, e - q - 1);
}

std::vector<int> parse_version(const std::string& v) {
    std::vector<int> out;
    std::stringstream ss(v[0] == 'v' ? v.substr(1) : v);
    std::string part;
    while (std::getline(ss, part, '.')) out.push_back(atoi(part.c_str()));
    return out;
}
bool newer(const std::string& a, const std::string& b) {  // a > b
    std::vector<int> x = parse_version(a), y = parse_version(b);
    x.resize(std::max(x.size(), y.size())); y.resize(x.size());
    return x > y;
}

// Puts the new files in place. The old ones are moved aside (a file in use, like the running launcher on Windows, can't
// be replaced but can be renamed) and only deleted when all the new ones are there; otherwise they go back. What can't
// be deleted yet is left to cleanup() after the restart.
bool replace_files(const std::vector<std::pair<fs::path, fs::path>>& moves, std::vector<std::string>& leftovers, std::string& error) {
    std::error_code ec, ignored;
    struct Done { fs::path to, old; };  // old: empty if there was none
    std::vector<Done> done;
    auto undo = [&] {
        for (auto it = done.rbegin(); it != done.rend(); ++it) {
            fs::remove(it->to, ignored);
            if (!it->old.empty()) fs::rename(it->old, it->to, ignored);
        }
    };
    for (const auto& [from, to] : moves) {
        fs::create_directories(to.parent_path(), ec);
        fs::path old;
        if (fs::exists(to, ec)) {
            old = to;
            old += ".old";
            fs::remove(old, ec);
            fs::rename(to, old, ec);
            if (ec) { error = "cannot replace " + S(to) + ": " + ec.message(); undo(); return false; }
        }
        done.push_back({to, old});
        fs::rename(from, to, ec);
        if (ec) { error = "cannot move " + S(to) + " into place: " + ec.message(); undo(); return false; }
    }
    for (const Done& d : done) {
        if (d.old.empty()) continue;
        fs::remove(d.old, ec);
        if (ec) leftovers.push_back(S(d.old));
    }
    return true;
}

} // namespace

const char* current_version() { return SSNE_VERSION; }

bool check(Release& r, const std::string& base_dir, const std::function<bool()>& go_on, std::string& error) {
    const char* url = getenv("SSNE_UPDATE_URL");  // testing: another release feed
    fs::path tmp = P(base_dir) / "latest-release.json";  // (not the shared temporary folder: others could put a file there)
    const bool got = platform::download(url ? url : kLatestUrl, S(tmp), [&](uint64_t, uint64_t) { return go_on(); }, error);
    if (!got) {
        std::error_code ec;
        fs::remove(tmp, ec);
        fs::remove(P(S(tmp) + ".log"), ec);
        return false;
    }
    std::ifstream in(tmp, std::ios::binary);
    std::string js((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::error_code ec;
    fs::remove(tmp, ec);
    fs::remove(P(S(tmp) + ".log"), ec);
    std::string tag = json_string(js, "tag_name", 0);
    if (tag.empty()) { error = "no release information"; return false; }
    r.version = tag[0] == 'v' ? tag.substr(1) : tag;
    if (!newer(r.version, current_version())) return false;
    for (size_t at = 0;;) {
        const size_t asset = at;
        std::string u = json_string(js, "browser_download_url", at, &at);
        if (u.empty()) break;
        if (u.size() > strlen(kAssetSuffix) && u.compare(u.size() - strlen(kAssetSuffix), std::string::npos, kAssetSuffix) == 0) {
            if (!url && u.compare(0, strlen(kReleases), kReleases) != 0) { error = "unexpected download address"; return false; }
            r.asset_url = u;
            size_t end = 0;  // GitHub's checksum of the package is in the same entry, before the address
            const std::string sum = json_string(js, "digest", asset, &end);
            r.sha256 = end && end < at && sum.compare(0, 7, "sha256:") == 0 ? sum.substr(7) : "";
            r.asset_name = u.substr(u.rfind('/') + 1);
            return true;
        }
    }
    return false;  // no package for this OS
}

bool install(const Release& r, const std::string& base_dir,
             const std::function<bool(const std::string&, double)>& progress, std::string& launcher, std::string& error) {
    std::error_code ec;
    fs::path base = P(base_dir), dir = base / "update", files = dir / "files";
    fs::remove_all(dir, ec);
    fs::create_directories(files, ec);
    if (ec) { error = "cannot create " + S(dir) + ": " + ec.message(); return false; }
    fs::path pkg = dir / P(r.asset_name), part = pkg;
    part += ".part";
    std::string label = "Downloading SSNE-Native " + r.version;
    if (!platform::download(r.asset_url, S(part), [&](uint64_t d, uint64_t t) {
            char buf[64];
            snprintf(buf, sizeof(buf), "  %.1f MB", d / 1048576.0);
            return progress(label + buf, t ? double(d) / double(t) : 0.0);
        }, error)) {
        error = "download failed: " + error;
        return false;
    }
    if (!r.sha256.empty() && gc::sha256_file(S(part)) != r.sha256) { error = "the download is damaged (wrong checksum); try again"; return false; }
    fs::rename(part, pkg, ec);
    if (!progress("Unpacking", 0)) { error = "cancelled"; return false; }
#ifdef _WIN32
    if (!gc::zip::extract(S(pkg), S(files), [](const std::string& n) { return n; },
                          [&](uint64_t d, uint64_t t) { return progress("Unpacking", t ? double(d) / double(t) : 0.0); }, error))
        return false;
#else
    {
        std::string tar = fs::exists("/usr/bin/tar") ? "/usr/bin/tar" : "/bin/tar";
        platform::Process* p = platform::spawn({tar, "-xzf", S(pkg), "-C", S(files)}, S(dir), S(dir / "tar.log"), error);
        if (!p) return false;
        int code = 1;
        while (!platform::poll(p, code)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        platform::release(p);
        if (code != 0) { error = "unpacking failed (tar exit " + std::to_string(code) + ")"; return false; }
    }
#endif
    // The package has one top folder (SSNE-Native-<version>-<os>/).
    fs::path root = files;
    {
        int n = 0;
        fs::path only;
        for (auto& e : fs::directory_iterator(files, ec)) { n++; only = e.path(); }
        if (n == 1 && fs::is_directory(only, ec)) root = only;
    }
    if (!fs::exists(root / kLauncherName, ec)) { error = "the package has no " + std::string(kLauncherName); return false; }
    progress("Installing", 0);
    std::vector<std::string> leftovers;
    std::vector<std::pair<fs::path, fs::path>> moves;
    for (auto it = fs::recursive_directory_iterator(root, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file(ec)) moves.push_back({it->path(), base / it->path().lexically_relative(root)});
    if (ec) { error = "cannot read the unpacked files: " + ec.message(); return false; }
    if (!replace_files(moves, leftovers, error)) return false;
    if (!leftovers.empty()) {
        std::ofstream out(base / kLeftovers, std::ios::app);
        for (auto& l : leftovers) out << l << "\n";
    }
    fs::remove_all(dir, ec);
    launcher = S(base / kLauncherName);
    return true;
}

void cleanup(const std::string& base_dir) {
    std::error_code ec;
    fs::path base = P(base_dir), list = base / kLeftovers;
    fs::remove_all(base / "update", ec);
    std::ifstream in(list);
    if (!in) return;
    std::string line;
    while (std::getline(in, line))
        if (!line.empty()) fs::remove(P(line), ec);
    in.close();
    fs::remove(list, ec);
}

} // namespace updater
