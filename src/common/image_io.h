#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Writes an RGBA8 image as PNG. rows are bottom-up (OpenGL order) when flipY.
bool writePng(const std::string& path, const std::vector<uint8_t>& rgba, int width, int height, bool flipY);
