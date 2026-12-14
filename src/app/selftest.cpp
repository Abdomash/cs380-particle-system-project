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
//   4. OIT: a single sprite composites exactly like sorted "over" blending,
//      the same draw order gives the same image, and reversing or shuffling
//      the order changes it by no more than fp16 rounding.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>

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

int maxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs((int)a[i] - (int)b[i]));
    return m;
}

std::vector<uint8_t> render(Renderer& r, Pipeline& pipe, const Camera& cam) {
    std::vector<uint8_t> img;
    pipe.draw(cam);
    r.readPixels(img);
    return img;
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
                Pipeline pipe(renderer);
                PipelineConfig cfg;
                cfg.sortAlgo = algo;
                cfg.keyBits = bits;
                pipe.reset(id, n, cfg);
                Camera cam = sceneCamera(pipe.scene(), 640.f / 360.f);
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
        Camera cam = sceneCamera(pipe.scene(), 640.f / 360.f);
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
        unsorted.transparency = Transparency::Unsorted;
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
            Camera cam = sceneCamera(pipe.scene(), 640.f / 360.f);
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

    std::printf("[oit] single sprite == sorted, order independence\n");
    {
        // One particle: OIT resolves to exactly "over" blending, up to rounding.
        Pipeline pipe(renderer);
        PipelineConfig cfg;
        pipe.reset(SceneId::Galaxy, 1, cfg);
        Camera cam = sceneCamera(pipe.scene(), 640.f / 360.f);
        for (int f = 0; f < 60; ++f) pipe.update(cam);
        std::vector<uint8_t> over = render(renderer, pipe, cam);
        cfg.transparency = Transparency::Oit;
        pipe.setConfig(cfg);
        std::vector<uint8_t> oit = render(renderer, pipe, cam);
        int d = maxAbsDiff(over, oit);
        EXPECT(d <= 2, "single sprite: OIT differs from over blending by %d / 255", d);
    }
    for (SceneId id : {SceneId::Fountain, SceneId::Smoke}) {
        Pipeline pipe(renderer);
        PipelineConfig cfg;
        cfg.transparency = Transparency::Oit;
        pipe.reset(id, n, cfg);
        Camera cam = sceneCamera(pipe.scene(), 640.f / 360.f);
        for (int f = 0; f < 60; ++f) pipe.update(cam);

        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        pipe.overrideOrder(order);
        std::vector<uint8_t> forward = render(renderer, pipe, cam), again = render(renderer, pipe, cam);
        std::reverse(order.begin(), order.end());
        pipe.overrideOrder(order);
        std::vector<uint8_t> reversed = render(renderer, pipe, cam);
        std::shuffle(order.begin(), order.end(), std::mt19937(7));
        pipe.overrideOrder(order);
        std::vector<uint8_t> shuffled = render(renderer, pipe, cam);

        double rev = meanAbsDiff(forward, reversed), shuf = meanAbsDiff(forward, shuffled);
        EXPECT(meanAbsDiff(forward, again) == 0.0, "%s: OIT is not deterministic", sceneName(id));
        EXPECT(rev < 0.5 && shuf < 0.5, "%s: OIT depends on draw order (reversed %.4f, shuffled %.4f)",
               sceneName(id), rev, shuf);
        std::printf("  %-8s OIT forward vs reversed %.4f, vs shuffled %.4f / 255\n", sceneName(id), rev, shuf);
    }

    std::printf(g_failures ? "SELFTEST FAILED (%d)\n" : "SELFTEST PASSED\n", g_failures);
    return g_failures ? 1 : 0;
}
