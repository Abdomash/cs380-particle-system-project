// UI layer: the Dear ImGui panels and keyboard shortcuts of the interactive viewer.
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
    // simulated: this frame ran a simulation step. The simulate time averages
    // over those frames only, so it shows the cost of one step.
    void add(const StageTimes& s, double frameMs, bool simulated);
};

// What the user asked for this frame; the app applies it before the next one.
struct Requests {
    bool restart = false;      // restart the simulation (new scene or count)
    bool resetCamera = false;  // back to the scene's preset framing
    bool fullscreen = false;   // toggle fullscreen
    bool screenshot = false;   // save the window, panels included, as a PNG
};

// The app state the panels show and edit.
struct Model {
    Pipeline& pipe;
    PipelineConfig& cfg;  // applied with Pipeline::setConfig after the frame
    SceneId& scene;
    int& n;
    bool& paused;
    bool& showPanels;
    float& alphaScale;
    float& sizeScale;
    const FrameStats& stats;
    Requests& requests;
};

// Largest particle count the UI allows in CPU mode (about 14 fps at 1M).
constexpr int kMaxCpuParticles = 1 << 20;

void init(GLFWwindow* window);
void shutdown();
// Handles shortcuts, then draws the panels and toasts into the current framebuffer.
void drawFrame(Model& m);
// Shows a short message at the bottom of the screen.
void toast(const char* message);

}  // namespace ui
