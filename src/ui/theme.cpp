#include "ui/theme.h"

#include <GLFW/glfw3.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ui {
namespace {

ImFont* gBig = nullptr;
float gMonitorScale = 1.f;
float gZoom = 1.f;
float gScale = 0.f;  // scale the fonts and style were built for; 0 = not built yet

// The OS DPI setting, or the resolution relative to 1200p so 4K screens left
// at 100% still get a readable UI (4K -> 1.8x).
float monitorScale() {
    GLFWmonitor* mon = glfwGetPrimaryMonitor();
    if (!mon) return 1.f;
    float xs = 1.f, ys = 1.f;
    glfwGetMonitorContentScale(mon, &xs, &ys);
    const GLFWvidmode* mode = glfwGetVideoMode(mon);
    float res = mode ? mode->height / 1200.f : 1.f;
    return std::clamp(std::max(ys, res), 1.f, 4.f);
}

void applyStyle(float s) {
    ImGuiStyle& st = ImGui::GetStyle();
    st = ImGuiStyle();
    st.WindowPadding = ImVec2(18, 16);
    st.FramePadding = ImVec2(10, 6);
    st.ItemSpacing = ImVec2(10, 7);
    st.ItemInnerSpacing = ImVec2(8, 6);
    st.CellPadding = ImVec2(6, 4);
    st.ScrollbarSize = 10;
    st.GrabMinSize = 12;
    st.FrameBorderSize = 0;
    st.WindowRounding = 12;
    st.FrameRounding = 7;
    st.PopupRounding = 8;
    st.GrabRounding = 6;
    st.ScrollbarRounding = 6;
    st.SeparatorTextBorderSize = 1;
    st.SeparatorTextPadding = ImVec2(0, 4);
    st.ScaleAllSizes(s);

    ImVec4* c = st.Colors;
    c[ImGuiCol_Text] = kText;
    c[ImGuiCol_TextDisabled] = kMuted;
    c[ImGuiCol_WindowBg] = withAlpha(kPanelBg, 0.94f);
    c[ImGuiCol_PopupBg] = rgb(0x171A21, 0.98f);
    c[ImGuiCol_Border] = kBorder;
    c[ImGuiCol_FrameBg] = kSurface;
    c[ImGuiCol_FrameBgHovered] = rgb(0x272C37);
    c[ImGuiCol_FrameBgActive] = rgb(0x2E3441);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = rgb(0x2E3441);
    c[ImGuiCol_ScrollbarGrabHovered] = rgb(0x3A4150);
    c[ImGuiCol_ScrollbarGrabActive] = rgb(0x465063);
    c[ImGuiCol_CheckMark] = kAccent;
    c[ImGuiCol_SliderGrab] = kAccent;
    c[ImGuiCol_SliderGrabActive] = kAccentHover;
    c[ImGuiCol_Button] = kSurface;
    c[ImGuiCol_ButtonHovered] = kSurfaceHover;
    c[ImGuiCol_ButtonActive] = rgb(0x343B4A);
    c[ImGuiCol_Header] = withAlpha(kAccent, 0.18f);  // combo items
    c[ImGuiCol_HeaderHovered] = withAlpha(kAccent, 0.26f);
    c[ImGuiCol_HeaderActive] = withAlpha(kAccent, 0.34f);
    c[ImGuiCol_Separator] = kBorder;
    c[ImGuiCol_ResizeGrip] = rgb(0xFFFFFF, 0.06f);
    c[ImGuiCol_ResizeGripHovered] = withAlpha(kAccent, 0.4f);
    c[ImGuiCol_ResizeGripActive] = kAccent;
    c[ImGuiCol_PlotLines] = kAccent;
    c[ImGuiCol_PlotLinesHovered] = kAccentHover;
    c[ImGuiCol_TableRowBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_TableRowBgAlt] = rgb(0xFFFFFF, 0.025f);
    c[ImGuiCol_NavHighlight] = kAccent;
}

// Loads a font bundled with Dear ImGui, falling back to its built-in bitmap font.
ImFont* addFont(const char* file, float px) {
    ImGuiIO& io = ImGui::GetIO();
    char path[1024];
    std::snprintf(path, sizeof(path), "%s/%s", IMGUI_FONT_DIR, file);
    ImFontConfig cfg;
    cfg.SizePixels = std::round(px);
    if (std::FILE* f = std::fopen(path, "rb")) {
        std::fclose(f);
        return io.Fonts->AddFontFromFileTTF(path, cfg.SizePixels, &cfg);
    }
    return io.Fonts->AddFontDefault(&cfg);
}

void build(float s) {
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->Clear();
    io.FontDefault = addFont("Roboto-Medium.ttf", 17.f * s);
    gBig = addFont("Roboto-Medium.ttf", 34.f * s);
    ImGui_ImplOpenGL3_DestroyFontsTexture();  // the next NewFrame uploads the new atlas
    applyStyle(s);
    gScale = s;
}

}  // namespace

void initTheme() { gMonitorScale = monitorScale(); }

void updateTheme(float maxScale) {
    // 5% steps, so resizing the window doesn't rebuild fonts on every pixel.
    float target = std::min(gMonitorScale * gZoom, maxScale);
    target = std::max(0.5f, std::floor(target * 20.f) / 20.f);
    if (target != gScale) build(target);
}

float scale() { return gScale; }
float zoom() { return gZoom; }
void setZoom(float zoom) { gZoom = std::clamp(zoom, 0.5f, 2.5f); }
ImFont* bigFont() { return gBig; }

}  // namespace ui
