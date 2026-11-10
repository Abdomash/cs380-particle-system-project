// End-to-end test of the full pipeline with a real OpenGL context:
//
//   1. Order: for every scene and GPU sort, after several frames the draw
//      order is a permutation of all particles and goes back to front. Keys
//      are recomputed on the CPU from the downloaded positions.
//   2. Image: rendering with the GPU radix order produces exactly the same
//      pixels as rendering with a CPU std::stable_sort order of the same state.
//      Rendering unsorted must differ (otherwise the test proves nothing).
//   3. Modes: CPU, round-trip and interop pipelines run and produce sorted
//      output; round trip and interop render identical images.
#include <algorithm>
#include <cstdio>
#include <numeric>

#include "app/pipeline.h"

namespace {

int g_failures = 0;
#define EXPECT(cond, ...)                                  \
    do {                                                   \
        if (!(cond)) {                                     \
            ++g_failures;                                  \
            std::printf("  FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                      \
            std::printf("\n");                             \
        }                                                  \
    } while (0)

Camera sceneCamera(const Scene& s) {
    Camera c;
    c.target = glm::vec3(s.cameraTarget.x, s.cameraTarget.y, s.cameraTarget.z);
    c.distance = s.cameraDistance;
    c.yaw = s.cameraYaw;
    c.pitch = s.cameraPitch;
    return c;
}

// Checks the draw order against keys recomputed from the positions.
void checkOrder(Pipeline& pipe, const Camera& cam, const char* label) {
    std::vector<float4> pos;
    std::vector<uint32_t> keys, idx;
    pipe.downloadState(pos, keys, idx);
    const int n = pipe.size();
    std::vector<char> seen(n, 0);
    bool perm = true;
    for (uint32_t i : idx) {
        if (i >= (uint32_t)n || seen[i]) { perm = false; break; }
        seen[i] = 1;
    }
    EXPECT(perm, "%s: draw order is not a permutation", label);
    if (!perm) return;
    KeyParams kp = cam.keyParams(pipe.config().keyBits, pipe.scene().boundsRadius);
    int bad = 0;
    uint32_t prev = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t k = depthKey(xyz(pos[idx[i]]), kp);
        if (k < prev) ++bad;
        prev = k;
    }
    EXPECT(bad == 0, "%s: %d out-of-order neighbours", label, bad);
}

double meanAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += std::abs((int)a[i] - (int)b[i]);
    return s / a.size();
}

}  // namespace

int runSelfTest(GLFWwindow*) {
    Renderer renderer;
    renderer.init(640, 360);
    const int n = 200003;  // not a multiple of any tile size
    const int frames = 30;

    std::printf("[order] every scene x GPU sort\n");
    for (SceneId id : allScenes()) {
        for (SortAlgo algo : allSortAlgos()) {
            for (int bits : {32, 16}) {
                if (bits == 16 && !isStable(algo)) continue;  // bitonic sorts all 32 bits
                Pipeline pipe(renderer);
                PipelineConfig cfg;
                cfg.sortAlgo = algo;
                cfg.keyBits = bits;
                pipe.reset(id, n, cfg);
                Camera cam = sceneCamera(pipe.scene());
                cam.aspect = 640.f / 360.f;
                for (int f = 0; f < frames; ++f) {
                    cam.yaw += 0.01f;  // moving camera: order changes each frame
                    pipe.update(cam);
                }
                char label[128];
                std::snprintf(label, sizeof label, "%s/%s/%dbit", sceneName(id), sortAlgoName(algo), bits);
                checkOrder(pipe, cam, label);
            }
        }
        std::printf("  %s done\n", sceneName(id));
    }

    std::printf("[image] GPU radix order == CPU stable_sort order, != unsorted\n");
    for (SceneId id : allScenes()) {
        Pipeline pipe(renderer);
        PipelineConfig cfg;
        pipe.reset(id, n, cfg);
        Camera cam = sceneCamera(pipe.scene());
        cam.aspect = 640.f / 360.f;
        for (int f = 0; f < 60; ++f) pipe.update(cam);

        std::vector<uint8_t> gpuImg, cpuImg, unsortedImg;
        pipe.draw(cam);
        renderer.readPixels(gpuImg);

        std::vector<float4> pos;
        std::vector<uint32_t> keys, idx;
        pipe.downloadState(pos, keys, idx);
        KeyParams kp = cam.keyParams(cfg.keyBits, pipe.scene().boundsRadius);
        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return depthKey(xyz(pos[a]), kp) < depthKey(xyz(pos[b]), kp);
        });
        pipe.overrideOrder(order);
        pipe.draw(cam);
        renderer.readPixels(cpuImg);

        PipelineConfig unsorted = cfg;
        unsorted.sortEnabled = false;
        pipe.setConfig(unsorted);
        pipe.draw(cam);
        renderer.readPixels(unsortedImg);

        double same = meanAbsDiff(gpuImg, cpuImg), diff = meanAbsDiff(gpuImg, unsortedImg);
        EXPECT(same == 0.0, "%s: GPU and CPU order render differently (mean abs diff %.4f)", sceneName(id), same);
        EXPECT(diff > 0.01, "%s: unsorted render is identical to sorted", sceneName(id));
        std::printf("  %-8s sorted vs unsorted mean |diff| = %.3f / 255\n", sceneName(id), diff);
    }

    std::printf("[modes] cpu, gpu_roundtrip, gpu_interop\n");
    {
        std::vector<uint8_t> images[3];
        const PipelineMode modes[] = {PipelineMode::Cpu, PipelineMode::GpuRoundTrip, PipelineMode::GpuInterop};
        for (int m = 0; m < 3; ++m) {
            Pipeline pipe(renderer);
            PipelineConfig cfg;
            cfg.mode = modes[m];
            pipe.reset(SceneId::Smoke, 50000, cfg);
            Camera cam = sceneCamera(pipe.scene());
            cam.aspect = 640.f / 360.f;
            for (int f = 0; f < 20; ++f) pipe.update(cam);
            checkOrder(pipe, cam, pipelineModeName(modes[m]));
            pipe.draw(cam);
            renderer.readPixels(images[m]);
        }
        double d = meanAbsDiff(images[1], images[2]);
        EXPECT(d == 0.0, "round trip and interop render differently (%.4f)", d);
        // The CPU simulates with different rounding (no FMA); allow small drift.
        double c = meanAbsDiff(images[0], images[2]);
        EXPECT(c < 2.0, "CPU and GPU pipelines diverge too much (%.4f)", c);
        std::printf("  cpu vs gpu mean |diff| = %.4f / 255\n", c);
    }

    std::printf(g_failures ? "SELFTEST FAILED (%d)\n" : "SELFTEST PASSED\n", g_failures);
    return g_failures ? 1 : 0;
}
