// Interactive viewer.
//
//   particles [--scene fountain|galaxy|smoke|swarm] [--n 1000000]
//             [--mode cpu|gpu_roundtrip|gpu_interop] [--sort <algo>|none]
//             [--key-bits 32|16] [--no-fused] [--attractors K]
//             [--frames N] [--screenshot out.png] [--hidden]
//   particles --selftest [--hidden]
//
// Mouse: left-drag orbits, wheel zooms. Space pauses, R restarts, H hides the UI.
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "app/pipeline.h"
#include "common/image_io.h"

int runSelfTest(GLFWwindow* window);

namespace {

struct Options {
    SceneId scene = SceneId::Galaxy;
    int n = 1 << 20;
    PipelineConfig cfg;
    int attractors = -1;
    int frames = -1;  // run this many frames, then exit
    std::string screenshot;
    bool hidden = false;
    bool selftest = false;
};

[[noreturn]] void usage(const char* msg) {
    std::fprintf(stderr, "%s\nsee the comment at the top of src/app/main.cpp for options\n", msg);
    std::exit(2);
}

Options parseArgs(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) usage(("missing value for " + a).c_str());
            return argv[++i];
        };
        if (a == "--scene") {
            if (!parseScene(next(), &o.scene)) usage("unknown scene");
        } else if (a == "--n") {
            o.n = std::atoi(next());
        } else if (a == "--mode") {
            std::string m = next();
            if (m == "cpu") o.cfg.mode = PipelineMode::Cpu;
            else if (m == "gpu_roundtrip") o.cfg.mode = PipelineMode::GpuRoundTrip;
            else if (m == "gpu_interop") o.cfg.mode = PipelineMode::GpuInterop;
            else usage("unknown mode");
        } else if (a == "--sort") {
            const char* s = next();
            if (std::strcmp(s, "none") == 0) o.cfg.sortEnabled = false;
            else if (!parseSortAlgo(s, &o.cfg.sortAlgo)) usage("unknown sort algorithm");
        } else if (a == "--key-bits") {
            o.cfg.keyBits = std::atoi(next());
            if (o.cfg.keyBits != 16 && o.cfg.keyBits != 32) usage("--key-bits must be 16 or 32");
        } else if (a == "--no-fused") {
            o.cfg.fusedKeys = false;
        } else if (a == "--attractors") {
            o.attractors = std::atoi(next());
        } else if (a == "--frames") {
            o.frames = std::atoi(next());
        } else if (a == "--screenshot") {
            o.screenshot = next();
        } else if (a == "--hidden") {
            o.hidden = true;
        } else if (a == "--selftest") {
            o.selftest = true;
        } else {
            usage(("unknown option " + a).c_str());
        }
    }
    return o;
}

struct Viewer {
    Camera cam;
    bool dragging = false;
    double lastX = 0, lastY = 0;
    bool paused = false, showUi = true, restart = false;
};

void applySceneCamera(Camera& cam, const Scene& s) {
    cam.target = glm::vec3(s.cameraTarget.x, s.cameraTarget.y, s.cameraTarget.z);
    cam.distance = s.cameraDistance;
    cam.yaw = s.cameraYaw;
    cam.pitch = s.cameraPitch;
}

// Rolling average of the stage times for a readable UI.
struct Smoothed {
    StageTimes t;
    double frameMs = 0;
    void add(const StageTimes& s, double frame) {
        const double k = 0.05;
        t.sim += k * (s.sim - t.sim);
        t.keys += k * (s.keys - t.keys);
        t.sort += k * (s.sort - t.sort);
        t.transfer += k * (s.transfer - t.transfer);
        t.draw += k * (s.draw - t.draw);
        frameMs += k * (frame - frameMs);
    }
};

void drawUi(Pipeline& pipe, Options& o, Viewer& v, const Smoothed& sm, float& alphaScale, float& sizeScale) {
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, 0), ImGuiCond_FirstUseEver);
    ImGui::Begin("Particles");

    int sceneIdx = (int)o.scene;
    const char* sceneNames[] = {"fountain", "galaxy", "smoke", "swarm"};
    if (ImGui::Combo("scene", &sceneIdx, sceneNames, 4)) {
        o.scene = (SceneId)sceneIdx;
        v.restart = true;
    }
    int log2n = 0;
    while ((1 << (log2n + 1)) <= o.n) ++log2n;
    if (ImGui::SliderInt("log2(particles)", &log2n, 12, 24)) {
        o.n = 1 << log2n;
        v.restart = true;
    }
    ImGui::Text("%d particles", pipe.size());

    PipelineConfig cfg = pipe.config();
    int mode = (int)cfg.mode;
    const char* modes[] = {"CPU (sim + std::sort + upload)", "GPU + host round trip", "GPU + CUDA-GL interop"};
    ImGui::Combo("pipeline", &mode, modes, 3);
    cfg.mode = (PipelineMode)mode;
    ImGui::Checkbox("depth sort", &cfg.sortEnabled);
    if (cfg.mode != PipelineMode::Cpu) {
        int algo = (int)cfg.sortAlgo;
        const char* algos[] = {"cpu_std_sort (download)", "bitonic_global", "bitonic_shared", "radix_split",
                               "radix_block_smem", "radix_block_warp", "radix_block_coarse", "cub"};
        ImGui::Combo("sort algorithm", &algo, algos, 8);
        cfg.sortAlgo = (SortAlgo)algo;
        if (cfg.sortAlgo == SortAlgo::RadixBlockCoarse) {
            int bitsIdx = cfg.radixBits == 1 ? 0 : cfg.radixBits == 2 ? 1 : cfg.radixBits == 4 ? 2 : 3;
            const char* bitsNames[] = {"1", "2", "4", "8"};
            ImGui::Combo("radix digit bits", &bitsIdx, bitsNames, 4);
            cfg.radixBits = 1 << bitsIdx;
        }
        ImGui::Checkbox("fuse key generation into sim", &cfg.fusedKeys);
        bool k16 = cfg.keyBits == 16;
        ImGui::Checkbox("16-bit depth keys", &k16);
        cfg.keyBits = k16 ? 16 : 32;
    }
    pipe.setConfig(cfg);
    ImGui::SliderFloat("opacity", &alphaScale, 0.05f, 4.f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("point size", &sizeScale, 0.2f, 5.f, "%.2f", ImGuiSliderFlags_Logarithmic);

    ImGui::Separator();
    ImGui::Text("frame   %7.2f ms (%5.0f fps)", sm.frameMs, sm.frameMs > 0 ? 1000.0 / sm.frameMs : 0.0);
    ImGui::Text("sim     %7.3f ms", sm.t.sim);
    ImGui::Text("keys    %7.3f ms", sm.t.keys);
    ImGui::Text("sort    %7.3f ms", sm.t.sort);
    ImGui::Text("transfer%7.3f ms", sm.t.transfer);
    ImGui::Text("draw    %7.3f ms", sm.t.draw);
    ImGui::Separator();
    ImGui::TextWrapped("Drag: orbit  Wheel: zoom  Space: pause  R: restart  H: hide UI");
    ImGui::TextWrapped("Turn off depth sort to see the blending artifacts it fixes.");
    ImGui::End();
}

}  // namespace

int main(int argc, char** argv) {
    Options o = parseArgs(argc, argv);
    const int width = 1280, height = 720;
    GLFWwindow* window = createGlWindow(width, height, "CS380 particles", !o.hidden);

    if (o.selftest) {
        int rc = runSelfTest(window);
        destroyGlWindow(window);
        return rc;
    }

    Renderer renderer;
    renderer.init(width, height);
    Viewer v;
    glfwSetWindowUserPointer(window, &v);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double dy) {
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* vw = (Viewer*)glfwGetWindowUserPointer(w);
        vw->cam.distance *= (float)std::pow(0.9, dy);
    });

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 460");

    Pipeline pipe(renderer);
    pipe.reset(o.scene, o.n, o.cfg, o.attractors);
    applySceneCamera(v.cam, pipe.scene());
    Smoothed sm;
    float alphaScale = 1.f, sizeScale = 1.f;
    double last = glfwGetTime();
    bool prevSpace = false, prevR = false, prevH = false;

    for (int frame = 0; !glfwWindowShouldClose(window); ++frame) {
        glfwPollEvents();
        int fbw, fbh;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        if (fbw > 0 && fbh > 0) {
            renderer.resizeTarget(fbw, fbh);
            v.cam.aspect = (float)fbw / fbh;
        }

        // Input.
        bool space = glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
        bool r = glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS;
        bool h = glfwGetKey(window, GLFW_KEY_H) == GLFW_PRESS;
        if (!ImGui::GetIO().WantCaptureKeyboard) {
            if (space && !prevSpace) v.paused = !v.paused;
            if (r && !prevR) v.restart = true;
            if (h && !prevH) v.showUi = !v.showUi;
        }
        prevSpace = space;
        prevR = r;
        prevH = h;
        double mx, my;
        glfwGetCursorPos(window, &mx, &my);
        bool down = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
        if (down && !v.dragging && !ImGui::GetIO().WantCaptureMouse) v.dragging = true;
        if (!down) v.dragging = false;
        if (v.dragging) {
            v.cam.yaw -= (float)(mx - v.lastX) * 0.005f;
            v.cam.pitch = glm::clamp(v.cam.pitch + (float)(my - v.lastY) * 0.005f, -1.5f, 1.5f);
        }
        v.lastX = mx;
        v.lastY = my;

        if (v.restart) {
            pipe.reset(o.scene, o.n, pipe.config(), o.attractors);
            applySceneCamera(v.cam, pipe.scene());
            v.restart = false;
        }

        if (!v.paused) pipe.update(v.cam);
        pipe.draw(v.cam, alphaScale, sizeScale);
        const StageTimes& st = pipe.times();
        double now = glfwGetTime();
        sm.add(st, (now - last) * 1000.0);
        last = now;

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, fbw, fbh);
        renderer.blitToScreen(fbw, fbh);

        if (o.frames > 0 && frame + 1 >= o.frames) {
            if (!o.screenshot.empty()) {
                std::vector<uint8_t> px;
                renderer.readPixels(px);
                if (!writePng(o.screenshot, px, renderer.width(), renderer.height(), true))
                    std::fprintf(stderr, "could not write %s\n", o.screenshot.c_str());
                else std::printf("wrote %s\n", o.screenshot.c_str());
            }
            break;
        }

        if (v.showUi) {
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            drawUi(pipe, o, v, sm, alphaScale, sizeScale);
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        }
        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    destroyGlWindow(window);
    return 0;
}
