#include "ui/panels.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "ui/theme.h"
#include "ui/widgets.h"

namespace ui {
namespace {

// ---------------------------------------------------------------- panel frame

// A window pinned to a screen corner, with a title row that collapses it to a
// thin bar. The user can drag its width; its height follows the content.
struct Panel {
    const char* id;
    const char* title;
    float width;         // unscaled, so it survives zoom changes
    float height = 0.f;  // content height measured last frame; 0 = auto-fit on the first frame
    bool expanded = true;
    float paddingY = 0.f;

    // Begins the window and draws the title row; the caller may add items on
    // the right of that row, then the content if expanded, then call end().
    void begin(ImVec2 pos, ImVec2 pivot) {
        ImGuiIO& io = ImGui::GetIO();
        float s = scale(), margin = 16 * s;
        float minW = 300 * s, maxW = std::max(minW, io.DisplaySize.x * 0.6f);
        ImVec2 padding = ImGui::GetStyle().WindowPadding;
        if (!expanded) padding = ImVec2(padding.x * 0.6f, 4 * s);
        paddingY = padding.y;

        // The height comes from last frame's content rather than auto-fit,
        // because ImGui disables edge resizing on auto-fitting windows.
        ImGui::SetNextWindowPos(pos, ImGuiCond_Always, pivot);
        ImGui::SetNextWindowSize(ImVec2(std::clamp(width * s, minW, maxW), height), ImGuiCond_Always);
        ImGui::SetNextWindowSizeConstraints(ImVec2(minW, 0), ImVec2(maxW, io.DisplaySize.y - 2 * margin));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, withAlpha(kPanelBg, expanded ? 0.94f : 0.75f));
        ImGui::Begin(id, nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                         ImGuiWindowFlags_NoSavedSettings | (expanded ? 0 : ImGuiWindowFlags_NoScrollbar));
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
        width = ImGui::GetWindowWidth() / s;  // picks up edge drags

        if (iconButton("##collapse", expanded ? Icon::ChevronDown : Icon::ChevronRight,
                       expanded ? "Collapse" : "Expand"))
            expanded = !expanded;
        ImGui::SameLine(0, 4 * s);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(kMuted, "%s", title);
        if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) expanded = !expanded;
    }

    void end() {
        height = ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y + paddingY;
        ImGui::End();
    }
};

Panel gControls{"##controls", "PARTICLE SYSTEM", 460.f};
Panel gPerf{"##perf", "PERFORMANCE", kPanelsWidth - 460.f};
bool gShowHelp = false;

const char* const kSceneNames[] = {"Fountain", "Galaxy", "Smoke", "Swarm"};
const char* const kAlgoNames[] = {"CPU std::sort (download)", "Bitonic (global)",   "Bitonic (shared)",
                                  "Radix split",              "Radix block (smem)", "Radix block (warp)",
                                  "Radix block (coarse)",     "CUB radix sort"};

// CPU mode simulates and sorts on one core; cap the count so the UI stays responsive.
void capForCpu(Model& m) {
    if (m.cfg.mode != PipelineMode::Cpu || m.n <= kMaxCpuParticles) return;
    m.n = kMaxCpuParticles;
    m.requests.restart = true;
    toast("CPU mode is limited to 1,048,576 particles");
}

// ---------------------------------------------------------------- controls panel

void drawScene(Model& m) {
    sectionHeader("Scene");
    if (!beginProps("scene")) return;

    prop("Preset", "Keys 1-4");
    int scene = (int)m.scene;
    if (segmented("scene", &scene, kSceneNames, 4)) setScene(m, (SceneId)scene);

    prop("Particles", "Number of simulated particles. Changing it restarts the simulation.");
    const char* counts[] = {"64K", "256K", "1M", "4M", "16M"};
    int log2n = (int)std::lround(std::log2((double)m.n));
    int preset = (1 << log2n) == m.n && log2n >= 16 && log2n <= 24 && log2n % 2 == 0 ? (log2n - 16) / 2 : -1;
    if (segmented("count", &preset, counts, 5)) {
        m.n = 1 << (16 + 2 * preset);
        m.requests.restart = true;
        capForCpu(m);
    }
    ImGui::SetItemTooltip("%s particles", withThousands(m.n).c_str());

    prop("Playback", "Space pauses, R restarts. The depth sort keeps following the camera while paused.");
    float half = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    if (ImGui::Button(m.paused ? "Resume" : "Pause", ImVec2(half, 0))) m.paused = !m.paused;
    ImGui::SameLine();
    if (ImGui::Button("Restart", ImVec2(half, 0))) m.requests.restart = true;
    ImGui::EndTable();
}

void drawPipeline(Model& m) {
    sectionHeader("Pipeline");
    if (!beginProps("pipeline")) return;
    PipelineConfig& cfg = m.cfg;

    prop("Mode", "CPU: simulate, sort and upload on the host.\n"
                 "Round trip: CUDA computes, then copies to the host and OpenGL uploads.\n"
                 "Interop: CUDA writes the OpenGL buffers directly.");
    const char* modes[] = {"CPU", "Round trip", "Interop"};
    int mode = (int)cfg.mode;
    if (segmented("mode", &mode, modes, 3)) {
        cfg.mode = (PipelineMode)mode;
        capForCpu(m);
    }

    prop("Blending", "How overlapping sprites are composited (key S cycles):\n"
                     "Sorted: sort back to front every frame, then alpha blend. Correct.\n"
                     "Unsorted: alpha blend in memory order. Shows the artifacts sorting fixes.\n"
                     "OIT: weighted blended order-independent transparency. No sort, approximate.");
    const char* blends[] = {"Sorted", "Unsorted", "OIT"};
    int blend = (int)cfg.transparency;
    if (segmented("blend", &blend, blends, 3)) cfg.transparency = (Transparency)blend;

    if (cfg.mode != PipelineMode::Cpu && cfg.sorting()) {
        prop("Sort");
        int algo = (int)cfg.sortAlgo;
        ImGui::Combo("##algo", &algo, kAlgoNames, IM_ARRAYSIZE(kAlgoNames));
        cfg.sortAlgo = (SortAlgo)algo;
    }
    ImGui::EndTable();

    const bool sortKnobs = cfg.mode != PipelineMode::Cpu && cfg.sorting();
    const bool oitKnobs = cfg.transparency == Transparency::Oit;
    if (!sortKnobs && !oitKnobs) return;
    ImGui::Dummy(ImVec2(0, 2 * scale()));
    ImGui::PushStyleColor(ImGuiCol_Text, kMuted);
    const bool open =
        ImGui::TreeNodeEx("Advanced", ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_NoTreePushOnOpen);
    ImGui::PopStyleColor();
    if (!open || !beginProps("advanced")) return;
    if (sortKnobs) {
        if (cfg.sortAlgo == SortAlgo::RadixBlockCoarse) {
            prop("Digit bits", "Bits per radix pass for the coarse block sort.");
            const char* bits[] = {"1", "2", "4", "8"};
            int bitsLog2 = (int)std::log2(cfg.radixBits);
            segmented("bits", &bitsLog2, bits, 4);
            cfg.radixBits = 1 << bitsLog2;
        }
        prop("Fused keys", "Compute depth keys inside the simulation kernel.");
        toggle("##fused", &cfg.fusedKeys);
        prop("16-bit keys", "Half-width depth keys: half the radix passes, coarser ordering.");
        bool keys16 = cfg.keyBits == 16;
        toggle("##k16", &keys16);
        cfg.keyBits = keys16 ? 16 : 32;
    }
    if (oitKnobs) {
        prop("OIT weight", "How much more a sprite at the front of the scene counts than one at the back.\n"
                           "1 is a plain average of the overlapping colours.");
        ImGui::SliderFloat("##oitw", &cfg.oit.weightRatio, 1.f, 1000.f, "%.0f x", ImGuiSliderFlags_Logarithmic);
        prop("32-bit OIT", "Accumulate in 32-bit floats instead of 16-bit.");
        toggle("##oit32", &cfg.oit.fp32);
    }
    ImGui::EndTable();
}

void drawRendering(Model& m) {
    sectionHeader("Rendering");
    if (!beginProps("render")) return;
    prop("Opacity");
    ImGui::SliderFloat("##alpha", &m.alphaScale, 0.05f, 4.f, "%.2f x", ImGuiSliderFlags_Logarithmic);
    prop("Point size");
    ImGui::SliderFloat("##size", &m.sizeScale, 0.2f, 5.f, "%.2f x", ImGuiSliderFlags_Logarithmic);
    ImGui::EndTable();
}

// The shortcut list shown by the help window. handleShortcuts() in ui.cpp implements them.
void drawShortcuts() {
    struct Shortcut {
        const char* keys[2];
        const char* action;
    };
    const Shortcut shortcuts[] = {
        {{"Drag"}, "Orbit"},          {{"Right drag"}, "Pan"},     {{"Wheel"}, "Zoom"},
        {{"1", "4"}, "Scene"},        {{"S"}, "Blending mode"},    {{"C"}, "Reset camera"},
        {{"Space"}, "Pause"},         {{"R"}, "Restart"},          {{"H"}, "Hide panels"},
        {{"F11"}, "Fullscreen"},      {{"F12"}, "Screenshot"},     {{"Ctrl", "+/-"}, "UI size"},
    };
    float s = scale(), keyGap = 4 * s;

    // Every description starts at the same offset, just past the widest key group.
    float descX = 0;
    for (const Shortcut& sc : shortcuts) {
        float w = keycapWidth(sc.keys[0]);
        if (sc.keys[1]) w += keyGap + keycapWidth(sc.keys[1]);
        descX = std::max(descX, w);
    }
    descX += 12 * s;

    if (!ImGui::BeginTable("shortcuts", 2, ImGuiTableFlags_SizingStretchSame)) return;
    for (const Shortcut& sc : shortcuts) {
        ImGui::TableNextColumn();
        ImVec2 start = ImGui::GetCursorPos();
        keycap(sc.keys[0]);
        if (sc.keys[1]) {
            ImGui::SameLine(0, keyGap);
            keycap(sc.keys[1]);
        }
        ImGui::SameLine();  // then center the description on the keycap face
        ImGui::SetCursorPos(ImVec2(start.x + descX, start.y + (keycapFaceHeight() - ImGui::GetTextLineHeight()) * 0.5f));
        ImGui::TextColored(kMuted, "%s", sc.action);
    }
    ImGui::EndTable();
}

void drawControlsPanel(Model& m, float margin) {
    gControls.begin(ImVec2(margin, margin), ImVec2(0, 0));

    // Help and zoom controls on the right of the title row.
    char percent[16];
    std::snprintf(percent, sizeof(percent), "%d%%", (int)std::lround(zoom() * 100));
    float button = ImGui::GetFrameHeight(), gap = 2 * scale();
    alignRight(3 * button + 3 * gap + ImGui::CalcTextSize(percent).x + 8 * scale());
    if (iconButton("##help", Icon::Help, "Keyboard shortcuts  (F1)")) toggleHelp();
    ImGui::SameLine(0, gap + 8 * scale());
    if (iconButton("##smaller", Icon::Minus, "Smaller UI  (Ctrl -)")) zoomBy(-0.1f);
    ImGui::SameLine(0, gap);
    ImGui::TextColored(kMuted, "%s", percent);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("UI size. Ctrl 0 resets.");
    ImGui::SameLine(0, gap);
    if (iconButton("##larger", Icon::Plus, "Larger UI  (Ctrl +)")) zoomBy(0.1f);

    if (gControls.expanded) {
        drawScene(m);
        drawPipeline(m);
        drawRendering(m);
    }
    gControls.end();
}

// ---------------------------------------------------------------- performance panel

struct Stage {
    const char* name;
    double StageTimes::*ms;
    ImVec4 color;
};
constexpr Stage kStages[] = {
    {"Simulate", &StageTimes::sim, rgb(0x4FD1C5)},   {"Depth keys", &StageTimes::keys, rgb(0xA78BFA)},
    {"Sort", &StageTimes::sort, rgb(0xF6AD55)},      {"Transfer", &StageTimes::transfer, rgb(0xF687B3)},
    {"Draw", &StageTimes::draw, rgb(0x68D391)},
};

// "Interop · Radix block (coarse) · 32-bit keys", for screenshots of the panel.
std::string configSummary(const PipelineConfig& cfg) {
    const char* modes[] = {"CPU", "Round trip", "Interop"};
    std::string out = modes[(int)cfg.mode];
    const char* dot = "  \xC2\xB7  ";
    if (cfg.transparency == Transparency::Oit) return out + dot + "OIT, no sort";
    if (cfg.transparency == Transparency::Unsorted) return out + dot + "unsorted";
    if (cfg.mode == PipelineMode::Cpu) return out + dot + "std::sort";
    out += dot + std::string(kAlgoNames[(int)cfg.sortAlgo]);
    return out + dot + std::to_string(cfg.keyBits) + "-bit keys";
}

double fpsOf(const FrameStats& s) { return s.frameMs > 0 ? 1000.0 / s.frameMs : 0.0; }
ImVec4 fpsColor(double fps) { return fps >= 55 ? kGood : fps >= 25 ? kWarn : kBad; }

// Big fps number, frame time and particle count, then the frame-time graph.
void drawSummary(Model& m) {
    const FrameStats& st = m.stats;
    float s = scale();
    double fps = fpsOf(st);

    // Smaller text after the big number shares its baseline.
    float baseline = bigFont()->Ascent - ImGui::GetFont()->Ascent;
    auto sameLineOnBaseline = [&](float spacing) {
        ImGui::SameLine(0, spacing);
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + baseline);
    };
    ImGui::PushFont(bigFont());
    ImGui::TextColored(fpsColor(fps), "%.0f", fps);
    ImGui::PopFont();
    sameLineOnBaseline(6 * s);
    ImGui::TextColored(kMuted, "fps");
    sameLineOnBaseline(20 * s);
    ImGui::Text("%.2f", st.frameMs);
    sameLineOnBaseline(4 * s);
    ImGui::TextColored(kMuted, "ms / frame");

    // Particle count: right-aligned on the same line, or on its own line if narrow.
    std::string count = withThousands(m.pipe.size());
    float countW = ImGui::CalcTextSize(count.c_str()).x + ImGui::CalcTextSize(" particles").x;
    ImGui::SameLine();
    bool fits = ImGui::GetContentRegionAvail().x >= countW + 8 * s;
    if (fits) {
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + baseline);
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - countW);
    } else {
        ImGui::NewLine();
    }
    ImGui::TextUnformatted(count.c_str());
    if (fits) sameLineOnBaseline(0);
    else ImGui::SameLine(0, 0);
    ImGui::TextColored(kMuted, " particles");

    float peak = *std::max_element(st.history, st.history + FrameStats::kHistory);
    char peakText[32];
    std::snprintf(peakText, sizeof(peakText), "peak %.1f ms", peak);
    ImGui::TextColored(kMuted, "Frame time");
    alignRight(ImGui::CalcTextSize(peakText).x);
    ImGui::TextColored(kMuted, "%s", peakText);
    ImGui::PushStyleColor(ImGuiCol_FrameBg, rgb(0x171A21));
    ImGui::PlotLines("##frametime", st.history, FrameStats::kHistory, st.head, nullptr, 0.f,
                     std::max(peak, 1.f) * 1.25f, ImVec2(-FLT_MIN, 40 * s));
    ImGui::PopStyleColor();
    ImGui::TextColored(kMuted, "%s", configSummary(m.cfg).c_str());
}

// A bar splitting the frame into stages, then a table of their times.
void drawStageTimings(Model& m) {
    sectionHeader("Stage timings");
    const StageTimes& t = m.stats.t;
    float s = scale();
    double total = 0;
    for (const Stage& stage : kStages) total += t.*stage.ms;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    float barH = 10 * s, barW = ImGui::GetContentRegionAvail().x;
    ImVec2 p = ImGui::GetCursorScreenPos();
    dl->AddRectFilled(p, ImVec2(p.x + barW, p.y + barH), ImGui::GetColorU32(kSurface), barH * 0.5f);
    float x = p.x;
    for (const Stage& stage : kStages) {
        float w = total > 0 ? (float)(t.*stage.ms / total) * barW : 0.f;
        if (w >= 1.f) dl->AddRectFilled(ImVec2(x, p.y), ImVec2(x + w, p.y + barH), ImGui::GetColorU32(stage.color));
        x += w;
    }
    ImGui::Dummy(ImVec2(barW, barH + 4 * s));

    if (!ImGui::BeginTable("timings", 3, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) return;
    ImGui::TableSetupColumn("stage", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("ms", ImGuiTableColumnFlags_WidthFixed, 84 * s);
    ImGui::TableSetupColumn("share", ImGuiTableColumnFlags_WidthFixed, 52 * s);
    auto rightAligned = [](const ImVec4& color, const char* text) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text).x);
        ImGui::TextColored(color, "%s", text);
    };
    // Stages that did no work this frame say why instead of showing ~0 ms.
    const PipelineConfig& cfg = m.cfg;
    const bool gpu = cfg.mode != PipelineMode::Cpu;
    auto noteFor = [&](const Stage& stage) -> const char* {
        if (!cfg.sorting() && (stage.ms == &StageTimes::keys || stage.ms == &StageTimes::sort)) return "off";
        if (m.paused && stage.ms == &StageTimes::sim) return "paused";
        return nullptr;
    };
    auto row = [&](const char* name, double ms, const ImVec4* dot, const char* note = nullptr) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        if (dot) {
            float r = 4.5f * s;
            ImVec2 c = ImGui::GetCursorScreenPos();
            dl->AddCircleFilled(ImVec2(c.x + r, c.y + ImGui::GetTextLineHeight() * 0.5f), r, ImGui::GetColorU32(*dot));
            ImGui::Dummy(ImVec2(2 * r, 0));
            ImGui::SameLine();
        }
        ImGui::TextColored(dot ? kMuted : kText, "%s", name);  // the total row has no dot and brighter text
        char text[32];
        ImGui::TableSetColumnIndex(1);
        if (note) {
            rightAligned(kMuted, note);
            return;
        }
        std::snprintf(text, sizeof(text), "%.3f ms", ms);
        rightAligned(kText, text);
        ImGui::TableSetColumnIndex(2);
        std::snprintf(text, sizeof(text), "%.0f%%", total > 0 ? 100.0 * ms / total : 0.0);
        rightAligned(kMuted, text);
    };
    for (const Stage& stage : kStages) row(stage.name, t.*stage.ms, &stage.color, noteFor(stage));
    row("Total", total, nullptr);
    ImGui::EndTable();
}

void drawPerfPanel(Model& m, float margin) {
    gPerf.begin(ImVec2(ImGui::GetIO().DisplaySize.x - margin, margin), ImVec2(1, 0));

    // On the right of the title row: PAUSED, and fps while collapsed.
    double fps = fpsOf(m.stats);
    char status[48] = "";
    if (!gPerf.expanded) std::snprintf(status, sizeof(status), "%.0f fps  %.1f ms", fps, m.stats.frameMs);
    float gap = 12 * scale();
    float statusW = status[0] ? ImGui::CalcTextSize(status).x : 0.f;
    float pausedW = m.paused ? ImGui::CalcTextSize("PAUSED").x : 0.f;
    if (statusW > 0 || pausedW > 0) {
        alignRight(statusW + pausedW + (statusW > 0 && pausedW > 0 ? gap : 0));
        if (m.paused) ImGui::TextColored(kWarn, "PAUSED");
        if (m.paused && statusW > 0) ImGui::SameLine(0, gap);
        if (statusW > 0) ImGui::TextColored(fpsColor(fps), "%s", status);
    }

    if (gPerf.expanded) {
        drawSummary(m);
        drawStageTimings(m);
    }
    gPerf.end();
}

}  // namespace

void drawPanels(Model& m) {
    float margin = 16 * scale();
    drawControlsPanel(m, margin);
    drawPerfPanel(m, margin);
}

void drawStatusLine(const Model& m) {
    const double fps = fpsOf(m.stats);
    char text[160];
    std::snprintf(text, sizeof text, "%s  \xC2\xB7  %s particles  \xC2\xB7  %s  \xC2\xB7  %.0f fps%s",
                  kSceneNames[(int)m.scene], withThousands(m.pipe.size()).c_str(),
                  transparencyLabel(m.cfg.transparency), fps, m.paused ? "  \xC2\xB7  paused" : "");
    float s = scale();
    ImVec2 pad(12 * s, 7 * s), size = ImGui::CalcTextSize(text);
    ImVec2 p0(16 * s, 16 * s), p1(p0.x + size.x + 2 * pad.x, p0.y + size.y + 2 * pad.y);
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    dl->AddRectFilled(p0, p1, ImGui::GetColorU32(withAlpha(kPanelBg, 0.7f)), (p1.y - p0.y) * 0.5f);
    dl->AddText(ImVec2(p0.x + pad.x, p0.y + pad.y), ImGui::GetColorU32(kText), text);
}

void toggleHelp() { gShowHelp = !gShowHelp; }

void drawHelp() {
    if (!gShowHelp) return;
    ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.5f), ImGuiCond_Always,
                            ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(520 * scale(), 0));
    ImGui::Begin("Keyboard shortcuts", &gShowHelp,
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize);
    drawShortcuts();
    ImGui::Dummy(ImVec2(0, 4 * scale()));
    ImGui::TextColored(kMuted, "F1 or Esc closes this window.");
    if (ImGui::IsKeyPressed(ImGuiKey_Escape)) gShowHelp = false;
    ImGui::End();
}

void setScene(Model& m, SceneId scene) {
    m.scene = scene;
    m.requests.restart = true;
    m.requests.resetCamera = true;
}

const char* transparencyLabel(Transparency t) {
    switch (t) {
        case Transparency::Sorted: return "Sorted back to front";
        case Transparency::Unsorted: return "Unsorted";
        case Transparency::Oit: return "Order-independent (OIT)";
    }
    return "?";
}

void zoomBy(float delta) {
    setZoom(delta == 0.f ? 1.f : zoom() + delta);
    char message[32];
    std::snprintf(message, sizeof(message), "UI size %d%%", (int)std::lround(zoom() * 100));
    toast(message);
}

}  // namespace ui
