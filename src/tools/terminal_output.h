#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace terminal {

inline constexpr char kResetColor[] = "\033[0m";

inline bool supportsColor() {
#if defined(__unix__) || defined(__APPLE__)
    const char* term = std::getenv("TERM");
    return ::isatty(STDOUT_FILENO) && term && std::strcmp(term, "dumb") != 0 &&
           std::getenv("NO_COLOR") == nullptr;
#else
    return false;
#endif
}

inline void printHeading(const char* title, bool color = supportsColor()) {
    std::printf("\n%s%s%s\n", color ? "\033[1;36m" : "", title, color ? kResetColor : "");
}

inline std::string formatCount(uint64_t count) {
    std::string text = std::to_string(count);
    for (std::size_t pos = text.size(); pos > 3; pos -= 3) {
        text.insert(pos - 3, 1, ',');
    }
    return text;
}

inline std::string formatBytes(uint64_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + " B";

    constexpr const char* units[] = {"KiB", "MiB", "GiB", "TiB", "PiB", "EiB"};
    double size = double(bytes) / 1024.0;
    std::size_t unit = 0;
    while (size >= 1024.0 && unit + 1 < std::size(units)) {
        size /= 1024.0;
        ++unit;
    }
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f %s", size, units[unit]);
    return text;
}

}  // namespace terminal
