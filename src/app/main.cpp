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

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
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

    // Interactive runs open at a size that suits the monitor; scripted runs keep 1280x720.
    if (!o.hidden && o.frames < 0) fitWindowToMonitor(window);

    Renderer renderer;
    renderer.init(width, height);
    Viewer v;
    glfwSetWindowUserPointer(window, &v);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double dy) {
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* vw = (Viewer*)glfwGetWindowUserPointer(w);
        vw->cam.distance *= (float)std::pow(0.9, dy);
    });

    ui::init(window);

    Pipeline pipe(renderer);
    pipe.reset(o.scene, o.n, o.cfg, o.attractors);
    applySceneCamera(v.cam, pipe.scene());
    ui::FrameStats sm;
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
            if (space && !prevSpace) {
                v.paused = !v.paused;
                ui::toast(v.paused ? "Paused" : "Resumed");
            }
            if (r && !prevR) {
                v.restart = true;
                ui::toast("Restarted");
            }
            if (h && !prevH) {
                v.showUi = !v.showUi;
                ui::toast(v.showUi ? "Panels shown" : "Panels hidden  \xC2\xB7  press H to show them");
            }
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

        ui::Model m{pipe, o.scene, o.n, v.restart, v.paused, alphaScale, sizeScale, sm, v.showUi};
        ui::drawFrame(m);
        glfwSwapBuffers(window);
    }

    ui::shutdown();
    destroyGlWindow(window);
    return 0;
}
