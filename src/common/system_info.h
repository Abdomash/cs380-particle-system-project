#pragma once
#include <string>

// JSON object (no trailing newline) describing GPU, CPU, toolchain and git
// state, for results/<run>/meta.json.
std::string systemInfoJson();
std::string gpuName();
std::string jsonEscape(const std::string& s);
