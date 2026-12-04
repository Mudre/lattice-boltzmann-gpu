#pragma once

#include <fstream>
#include <string>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace lbm {

// Name of the CPU, e.g. "Apple M1", for the device column of result CSVs.
// macOS reports it via sysctl, Linux in /proc/cpuinfo.
inline std::string cpu_name() {
#ifdef __APPLE__
    char buffer[256];
    std::size_t size = sizeof(buffer);
    if (sysctlbyname("machdep.cpu.brand_string", buffer, &size, nullptr, 0) == 0) {
        return std::string(buffer);
    }
#else
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpuinfo, line)) {
        if (line.rfind("model name", 0) == 0) {  // line starts with "model name"
            std::size_t colon = line.find(':');
            if (colon != std::string::npos && colon + 2 <= line.size()) {
                return line.substr(colon + 2);
            }
        }
    }
#endif
    return "unknown CPU";
}

}  // namespace lbm
