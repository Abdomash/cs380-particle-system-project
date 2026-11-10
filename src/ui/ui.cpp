#include "ui/ui.h"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <cstdio>

#include "ui/panels.h"
#include "ui/theme.h"

namespace ui {
namespace {

char gToast[128] = "";
double gToastTime = -1e9;  // glfwGetTime() when the toast was shown

void handleZoomKeys() {
    ImGuiIO& io = ImGui::GetIO();
    if (!io.KeyCtrl || io.WantTextInput) return;
    if (ImGui::IsKeyPressed(ImGuiKey_Equal) || ImGui::IsKeyPressed(ImGuiKey_KeypadAdd)) zoomBy(0.1f);
    if (ImGui::IsKeyPressed(ImGuiKey_Minus) || ImGui::IsKeyPressed(ImGuiKey_KeypadSubtract)) zoomBy(-0.1f);
    if (ImGui::IsKeyPressed(ImGuiKey_0)) zoomBy(0.f);
}

// The toast is a pill near the bottom of the screen that fades out.
void drawToast() {
    const double life = 2.2, fade = 0.5;
    double age = glfwGetTime() - gToastTime;
    if (age > life || !gToast[0]) return;
    float alpha = age > life - fade ? (float)((life - age) / fade) : 1.f;

    float s = scale();
    ImVec2 display = ImGui::GetIO().DisplaySize;
    ImVec2 text = ImGui::CalcTextSize(gToast);
    ImVec2 pad(20 * s, 11 * s);
    ImVec2 size(text.x + 2 * pad.x, text.y + 2 * pad.y);
    ImVec2 p0((display.x - size.x) * 0.5f, display.y - size.y - 40 * s);
    ImVec2 p1(p0.x + size.x, p0.y + size.y);
    float round = size.y * 0.5f;

    ImDrawList* dl = ImGui::GetForegroundDrawList();
    dl->AddRectFilled(p0, p1, ImGui::GetColorU32(withAlpha(kPanelBg, 0.92f * alpha)), round);
    dl->AddRect(p0, p1, ImGui::GetColorU32(withAlpha(rgb(0x3D4452), alpha)), round, 0, s);
    dl->AddText(ImVec2(p0.x + pad.x, p0.y + pad.y), ImGui::GetColorU32(withAlpha(kText, alpha)), gToast);
}

}  // namespace

void FrameStats::add(const StageTimes& s, double frame) {
    const double k = 0.05;  // exponential moving average weight
    t.sim += k * (s.sim - t.sim);
    t.keys += k * (s.keys - t.keys);
    t.sort += k * (s.sort - t.sort);
    t.transfer += k * (s.transfer - t.transfer);
    t.draw += k * (s.draw - t.draw);
    frameMs += k * (frame - frameMs);
    history[head] = (float)frame;
    head = (head + 1) % kHistory;
}

void init(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 460");
    initTheme();
}

void shutdown() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void toast(const char* message) {
    std::snprintf(gToast, sizeof(gToast), "%s", message);
    gToastTime = glfwGetTime();
}

void drawFrame(Model& m) {
    // Shrink the UI if the window is too narrow for both panels. DisplaySize
    // is last frame's (it is not set before the first frame).
    float displayW = ImGui::GetIO().DisplaySize.x;
    updateTheme(displayW > 0 ? 0.75f * displayW / kPanelsWidth : 100.f);

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    handleZoomKeys();
    if (m.showPanels) drawPanels(m);
    drawToast();
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}

}  // namespace ui
