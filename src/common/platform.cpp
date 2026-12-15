#include "common/platform.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace fs = std::filesystem;

void fatalError(const std::string& message) {
    std::fprintf(stderr, "%s\n", message.c_str());
#ifdef _WIN32
    // Only when the console belongs to this process alone, i.e. the program
    // was double-clicked. Run from a terminal, the printed message is enough.
    DWORD pids[2];
    if (GetConsoleProcessList(pids, 2) <= 1)
        MessageBoxA(nullptr, message.c_str(), "CS380 particles", MB_OK | MB_ICONERROR);
#endif
    std::exit(1);
}

void requireGpu() {
    const std::string needs =
        "\n\nThis program needs an NVIDIA GPU (GeForce RTX 20 series or newer) and an NVIDIA driver from version "
        "580 on, from nvidia.com/drivers.";
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    // Also what CUDA reports when no NVIDIA driver is installed at all.
    if (err == cudaErrorInsufficientDriver) fatalError("The NVIDIA driver is missing or too old." + needs);
    if (err != cudaSuccess || count == 0)
        fatalError(std::string("No usable NVIDIA GPU was found (") +
                   (err != cudaSuccess ? cudaGetErrorString(err) : "no devices") + ")." + needs);
    std::string tooOld;
    for (int dev = 0; dev < count; ++dev) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) continue;
        if (prop.major * 10 + prop.minor >= 75 && cudaSetDevice(dev) == cudaSuccess) return;
        tooOld = prop.name;
    }
    fatalError("The GPU (" + tooOld + ") is not supported." + needs);
}

// Creating a file is the only reliable test: Windows permissions and read-only
// shares are not visible in the directory's attributes.
static bool canWrite(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path probe = dir / ".write-test";
    FILE* f = std::fopen(probe.string().c_str(), "wb");
    if (!f) return false;
    std::fclose(f);
    fs::remove(probe, ec);
    return true;
}

std::string writableDir(const std::string& name) {
    if (canWrite(name)) return name;
#ifdef _WIN32
    const char* home = std::getenv("USERPROFILE");
#else
    const char* home = std::getenv("HOME");
#endif
    if (!home) return "";
    const fs::path dir = fs::path(home) / "CS380-Particles" / name;
    return canWrite(dir) ? dir.string() : "";
}
