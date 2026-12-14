// Interactive viewer.
//
//   particles [--scene fountain|galaxy|smoke|swarm] [--n 1000000]
//             [--mode cpu|gpu_roundtrip|gpu_interop] [--sort <algo>|none] [--oit]
//             [--key-bits 32|16] [--no-fused] [--attractors K]
//             [--frames N] [--screenshot out.png] [--hidden]
//   particles --selftest [--hidden]
//
// Mouse: left-drag orbits, right-drag pans, wheel zooms. Press F1 in the
// viewer for the keyboard shortcuts.
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>

#include "app/pipeline.h"
#include "common/image_io.h"
#include "ui/ui.h"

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
            if (o.n < 1) usage("--n must be a positive particle count");
        } else if (a == "--mode") {
            std::string m = next();
            if (m == "cpu") o.cfg.mode = PipelineMode::Cpu;
            else if (m == "gpu_roundtrip") o.cfg.mode = PipelineMode::GpuRoundTrip;
            else if (m == "gpu_interop") o.cfg.mode = PipelineMode::GpuInterop;
            else usage("unknown mode");
        } else if (a == "--sort") {
            const char* s = next();
            if (std::strcmp(s, "none") == 0) o.cfg.transparency = Transparency::Unsorted;
            else if (!parseSortAlgo(s, &o.cfg.sortAlgo)) usage("unknown sort algorithm");
        } else if (a == "--oit") {
            o.cfg.transparency = Transparency::Oit;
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

// Exits with a readable message when there is no usable NVIDIA GPU.
void checkGpu() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    char msg[512];
    if (err == cudaErrorInsufficientDriver) {
        fatalError("The NVIDIA driver is too old for this build. Install the latest driver from nvidia.com.");
    } else if (err != cudaSuccess || count == 0) {
        std::snprintf(msg, sizeof msg,
                      "No CUDA-capable NVIDIA GPU was found (%s).\n\n"
                      "This program needs an NVIDIA GPU, GeForce RTX 20 series or newer.",
                      err != cudaSuccess ? cudaGetErrorString(err) : "no devices");
        fatalError(msg);
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major * 10 + prop.minor < 75) {
        std::snprintf(msg, sizeof msg,
                      "%s (compute capability %d.%d) is too old. This program needs an NVIDIA GPU with "
                      "compute capability 7.5 or newer (GeForce RTX 20 series or newer).",
                      prop.name, prop.major, prop.minor);
        fatalError(msg);
    }
}

struct Viewer {
    Camera cam;
    double lastX = 0, lastY = 0;
    bool orbiting = false, panning = false;
    bool paused = false, showUi = true;
};

// Left-drag orbits, right-drag pans, the wheel zooms within limits.
void handleMouse(GLFWwindow* window, Viewer& v, float sceneDistance) {
    double mx, my;
    glfwGetCursorPos(window, &mx, &my);
    const bool uiHasMouse = ImGui::GetIO().WantCaptureMouse;
    const bool left = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    const bool right = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (left && !v.orbiting && !uiHasMouse) v.orbiting = true;
    if (right && !v.panning && !uiHasMouse) v.panning = true;
    if (!left) v.orbiting = false;
    if (!right) v.panning = false;
    const float dx = (float)(mx - v.lastX), dy = (float)(my - v.lastY);
    if (v.orbiting) {
        v.cam.yaw -= dx * 0.005f;
        v.cam.pitch = glm::clamp(v.cam.pitch + dy * 0.005f, -1.5f, 1.5f);
    }
    if (v.panning) {
        int h = 1;
        glfwGetWindowSize(window, nullptr, &h);
        const float perPixel = 2.f * std::tan(v.cam.fovY * 0.5f) / (float)std::max(h, 1);
        v.cam.pan(-dx * perPixel, dy * perPixel);
    }
    v.lastX = mx;
    v.lastY = my;
    v.cam.distance = glm::clamp(v.cam.distance, 0.2f * sceneDistance, 5.f * sceneDistance);
}

// Resizes the window to ~75% of the primary monitor (16:9) and centers it.
void fitWindowToMonitor(GLFWwindow* window) {
    GLFWmonitor* mon = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = mon ? glfwGetVideoMode(mon) : nullptr;
    if (!mode) return;
    int w = mode->width * 3 / 4, h = w * 9 / 16;
    if (h > mode->height * 3 / 4) {
        h = mode->height * 3 / 4;
        w = h * 16 / 9;
    }
    if (w <= 1280) return;
    glfwSetWindowSize(window, w, h);
    glfwSetWindowPos(window, (mode->width - w) / 2, (mode->height - h) / 2);
}

void toggleFullscreen(GLFWwindow* window) {
    static int savedX = 100, savedY = 100, savedW = 1280, savedH = 720;
    if (glfwGetWindowMonitor(window)) {
        glfwSetWindowMonitor(window, nullptr, savedX, savedY, savedW, savedH, 0);
        return;
    }
    GLFWmonitor* mon = glfwGetPrimaryMonitor();
    const GLFWvidmode* mode = mon ? glfwGetVideoMode(mon) : nullptr;
    if (!mode) return;
    glfwGetWindowPos(window, &savedX, &savedY);
    glfwGetWindowSize(window, &savedW, &savedH);
    glfwSetWindowMonitor(window, mon, 0, 0, mode->width, mode->height, mode->refreshRate);
}

void updateTitle(GLFWwindow* window, const Pipeline& pipe) {
    std::string name = pipe.scene().name;
    name[0] = (char)std::toupper((unsigned char)name[0]);
    char title[128];
    std::snprintf(title, sizeof title, "CS380 particles  \xC2\xB7  %s  \xC2\xB7  %d particles", name.c_str(),
                  pipe.size());
    glfwSetWindowTitle(window, title);
}

// Saves the window as shown, panels included, to screenshots/<time>.png.
void saveWindowScreenshot(int width, int height) {
    std::vector<uint8_t> px((size_t)width * height * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    for (size_t i = 3; i < px.size(); i += 4) px[i] = 255;  // the window is opaque

    std::error_code ec;
    std::filesystem::create_directories("screenshots", ec);
    char stamp[32];
    std::time_t t = std::time(nullptr);
    std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&t));
    const std::string path = std::string("screenshots/particles-") + stamp + ".png";
    const bool ok = writePng(path, px, width, height, true);
    ui::toast(ok ? ("Saved " + path).c_str() : "Could not save the screenshot");
}

int runViewer(GLFWwindow* window, Options& o) {
    // Interactive runs open at a size that suits the monitor; scripted runs keep 1280x720.
    if (!o.hidden && o.frames < 0) fitWindowToMonitor(window);

    Renderer renderer;
    renderer.init(1280, 720);
    Viewer v;
    glfwSetWindowUserPointer(window, &v);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double dy) {
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* vw = (Viewer*)glfwGetWindowUserPointer(w);
        vw->cam.distance *= (float)std::pow(0.9, dy);
    });

    ui::init(window);

    Pipeline pipe(renderer);
    PipelineConfig cfg = o.cfg;
    pipe.reset(o.scene, o.n, cfg, o.attractors);
    v.cam = sceneCamera(pipe.scene());
    updateTitle(window, pipe);
    ui::FrameStats stats;
    ui::Requests req;
    float alphaScale = 1.f, sizeScale = 1.f;
    double last = glfwGetTime();
    // The simulation advances in fixed steps of SimParams::dt, at most one per
    // frame: real time at 60 fps or more, slow motion below that (the CPU mode).
    // Frames in between still re-sort for the current camera.
    const double stepSeconds = pipe.scene().params.dt;
    double simClock = 0;

    for (int frame = 0; !glfwWindowShouldClose(window); ++frame) {
        glfwPollEvents();
        if (glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {  // minimized: sleep until something happens
            glfwWaitEvents();
            last = glfwGetTime();
            continue;
        }
        int fbw, fbh;
        glfwGetFramebufferSize(window, &fbw, &fbh);
        if (fbw > 0 && fbh > 0) {
            renderer.resizeTarget(fbw, fbh);
            v.cam.aspect = (float)fbw / fbh;
        }

        // Apply what the UI asked for last frame.
        if (req.restart) {
            pipe.reset(o.scene, o.n, cfg, o.attractors);
            updateTitle(window, pipe);
        } else {
            pipe.setConfig(cfg);
        }
        if (req.resetCamera) {
            float aspect = v.cam.aspect;
            v.cam = sceneCamera(pipe.scene(), aspect);
        }
        if (req.fullscreen) toggleFullscreen(window);
        req = {};
        handleMouse(window, v, pipe.scene().cameraDistance);

        const double now = glfwGetTime();
        simClock = v.paused ? 0 : std::min(simClock + (now - last), 4 * stepSeconds);
        // Scripted runs (--frames) step every frame so they are reproducible.
        const bool step = o.frames > 0 ? !v.paused : simClock >= stepSeconds;
        if (step) simClock -= stepSeconds;
        pipe.update(v.cam, step);
        pipe.draw(v.cam, alphaScale, sizeScale);
        stats.add(pipe.times(), (now - last) * 1000.0, step);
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

        ui::Model m{pipe, cfg, o.scene, o.n, v.paused, v.showUi, alphaScale, sizeScale, stats, req};
        ui::drawFrame(m);
        if (req.screenshot) saveWindowScreenshot(fbw, fbh);
        glfwSwapBuffers(window);
    }

    ui::shutdown();
    return 0;
}  // the pipeline unregisters its interop buffers here, while the GL context still exists

}  // namespace

int main(int argc, char** argv) {
    Options o = parseArgs(argc, argv);
    checkGpu();
    GLFWwindow* window = createGlWindow(1280, 720, "CS380 particles", !o.hidden);
    int rc = o.selftest ? runSelfTest(window) : runViewer(window, o);
    destroyGlWindow(window);
    return rc;
}
