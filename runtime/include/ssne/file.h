// fopen, remove and rename for UTF-8 paths. (Windows takes them in the system's code page otherwise: a user or folder
// name with other letters would not be found.)
#pragma once
#include <cstdio>
#include <filesystem>
#include <string>

namespace ssne {

inline FILE* open_file(const std::string& path, const char* mode) {
#ifdef _WIN32
    const std::wstring m(mode, mode + std::char_traits<char>::length(mode));
    return _wfopen(std::filesystem::u8path(path).c_str(), m.c_str());
#else
    return fopen(path.c_str(), mode);
#endif
}
inline bool remove_file(const std::string& path) {
    std::error_code ec;
    return std::filesystem::remove(std::filesystem::u8path(path), ec);
}
inline bool replace_file(const std::string& from, const std::string& to) {
    std::error_code ec;
    std::filesystem::rename(std::filesystem::u8path(from), std::filesystem::u8path(to), ec);
    return !ec;
}

} // namespace ssne
