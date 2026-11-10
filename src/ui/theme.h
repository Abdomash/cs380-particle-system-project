// Palette, fonts and UI scaling.
//
// The UI scale is the monitor scale (OS DPI setting, or resolution for
// 1440p/4K screens left at 100%) times the user's zoom. Fonts and style
// sizes are rebuilt whenever it changes.
#pragma once
#include <imgui.h>

namespace ui {

constexpr ImVec4 rgb(int hex, float a = 1.f) {
    return ImVec4(((hex >> 16) & 255) / 255.f, ((hex >> 8) & 255) / 255.f, (hex & 255) / 255.f, a);
}

constexpr ImVec4 withAlpha(ImVec4 c, float a) { return ImVec4(c.x, c.y, c.z, a); }

inline constexpr ImVec4 kText = rgb(0xE8EBF0);
inline constexpr ImVec4 kMuted = rgb(0x8F99AB);
inline constexpr ImVec4 kAccent = rgb(0x6EA8FE);
inline constexpr ImVec4 kAccentHover = rgb(0x8FBCFF);
inline constexpr ImVec4 kGood = rgb(0x6BD98C);
inline constexpr ImVec4 kWarn = rgb(0xFFB84D);
inline constexpr ImVec4 kBad = rgb(0xFF6E6E);
inline constexpr ImVec4 kPanelBg = rgb(0x111318);
inline constexpr ImVec4 kSurface = rgb(0x1E222B);  // inputs, buttons, bars
inline constexpr ImVec4 kSurfaceHover = rgb(0x2A303C);
inline constexpr ImVec4 kBorder = rgb(0x2A2F3A);

void initTheme();
// Call before ImGui::NewFrame(). Rebuilds fonts and style if the scale changed;
// maxScale caps it so the panels fit a small window.
void updateTheme(float maxScale);

float scale();  // current UI scale; multiply pixel sizes by it
float zoom();   // the user's part of the scale, 1 = 100%
void setZoom(float zoom);

ImFont* bigFont();  // for headline numbers; the body font is ImGui's default

}  // namespace ui
