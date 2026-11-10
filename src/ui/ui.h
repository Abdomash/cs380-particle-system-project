// UI layer: the Dear ImGui panels drawn over the interactive viewer.
//
// This is the only header the app needs. The rest of src/ui is internal:
//   theme    palette, fonts and UI scaling
//   widgets  reusable controls (toggles, segmented buttons, keycaps, ...)
//   panels   the controls and performance panels
#pragma once
#include "app/pipeline.h"

struct GLFWwindow;

namespace ui {

// Smoothed stage timings plus a short frame-time history for the graph.
struct FrameStats {
    static constexpr int kHistory = 240;
    StageTimes t;
    double frameMs = 0;
    float history[kHistory] = {};
    int head = 0;  // next slot to write in history
    void add(const StageTimes& s, double frameMs);
};

// The app state the panels show and edit.
struct Model {
    Pipeline& pipe;
    SceneId& scene;
    int& n;
    bool& restart;
    bool& paused;
    float& alphaScale;
    float& sizeScale;
    const FrameStats& stats;
    bool showPanels;  // false while hidden with H; toasts still show
};

void init(GLFWwindow* window);
void shutdown();
// Draws the panels and toasts into the current framebuffer.
void drawFrame(Model& m);
// Shows a short message at the bottom of the screen.
void toast(const char* message);

}  // namespace ui
