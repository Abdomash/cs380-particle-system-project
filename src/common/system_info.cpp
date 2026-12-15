#include "common/system_info.h"

#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <intrin.h>
#define popen _popen
#define pclose _pclose
#else
#include <cpuid.h>
#endif

namespace {

std::string run(const std::string& cmd) {
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return out;
    std::array<char, 256> buf;
    while (std::fgets(buf.data(), (int)buf.size(), p)) out += buf.data();
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

std::string cpuBrand() {
    int regs[12] = {};
#ifdef _WIN32
    __cpuid(regs, 0x80000002);
    __cpuid(regs + 4, 0x80000003);
    __cpuid(regs + 8, 0x80000004);
#else
    __get_cpuid(0x80000002, (unsigned*)&regs[0], (unsigned*)&regs[1], (unsigned*)&regs[2], (unsigned*)&regs[3]);
    __get_cpuid(0x80000003, (unsigned*)&regs[4], (unsigned*)&regs[5], (unsigned*)&regs[6], (unsigned*)&regs[7]);
    __get_cpuid(0x80000004, (unsigned*)&regs[8], (unsigned*)&regs[9], (unsigned*)&regs[10], (unsigned*)&regs[11]);
#endif
    char s[49] = {};
    std::memcpy(s, regs, 48);
    std::string r(s);
    while (!r.empty() && r.back() == ' ') r.pop_back();
    while (!r.empty() && r.front() == ' ') r.erase(r.begin());
    return r;
}

std::string compilerName() {
#if defined(_MSC_FULL_VER)
    return "MSVC " + std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
    return std::string("Clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("GCC ") + __VERSION__;
#else
    return "unknown";
#endif
}

}  // namespace

std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (c == '\n') { o += "\\n"; continue; }
        o += c;
    }
    return o;
}

std::string gpuName() {
    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    return prop.name;
}

std::string systemInfoJson() {
    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    int driver = 0, runtime = 0, clockKHz = 0, memClockKHz = 0, busWidth = 0;
    cudaDriverGetVersion(&driver);
    cudaRuntimeGetVersion(&runtime);
    cudaDeviceGetAttribute(&clockKHz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&busWidth, cudaDevAttrGlobalMemoryBusWidth, dev);
    // The repository in the working directory, where results/ is written. Needs
    // git on the PATH. Without it the commit is empty and dirty is null (unknown).
#ifdef _WIN32
    const std::string quiet = " 2>nul";
#else
    const std::string quiet = " 2>/dev/null";
#endif
    std::string commit = run("git rev-parse --short HEAD" + quiet);
    std::string dirty = run("git status --porcelain --untracked-files=no" + quiet);
#ifdef NDEBUG
    const char* buildType = "Release";
#else
    const char* buildType = "Debug";
#endif
    std::ostringstream j;
    j << "{\n";
    j << "  \"gpu\": {\"name\": \"" << jsonEscape(prop.name) << "\", \"compute_capability\": \"" << prop.major << "."
      << prop.minor << "\", \"sm_count\": " << prop.multiProcessorCount
      << ", \"global_mem_mib\": " << (prop.totalGlobalMem >> 20) << ", \"clock_mhz\": " << clockKHz / 1000
      << ", \"mem_clock_mhz\": " << memClockKHz / 1000 << ", \"mem_bus_bits\": " << busWidth
      << ", \"peak_bandwidth_gbs\": " << 2.0 * memClockKHz * 1e3 * (busWidth / 8) / 1e9 << "},\n";
    j << "  \"cpu\": {\"name\": \"" << jsonEscape(cpuBrand()) << "\", \"threads\": "
      << std::thread::hardware_concurrency() << "},\n";
    j << "  \"cuda\": {\"driver\": " << driver << ", \"runtime\": " << runtime << ", \"toolkit\": " << CUDART_VERSION
      << "},\n";
    j << "  \"build\": {\"type\": \"" << buildType << "\", \"cxx_compiler\": \"" << compilerName() << "\"},\n";
    j << "  \"git\": {\"commit\": \"" << jsonEscape(commit) << "\", \"dirty\": " << (commit.empty() ? "null" : dirty.empty() ? "false" : "true")
      << "}\n";
    j << "}";
    return j.str();
}
