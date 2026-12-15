// Benchmark runner. Writes one result directory in the canonical format
// described in results.h; plot it with analysis/plot.py.
//
//   particles_bench [--out DIR] [--experiments a,b,...] [--quick]
//                   [--reps R] [--warmup W] [--max-log2 K]
//
// Experiments (default: all):
//   scan            every scan variant vs n
//   sort            every sort variant vs n, on scene depth keys and uniform keys
//   sort_dist       sort variants on five key distributions at a fixed n
//   radix_bits      digit width 1/2/4/8 of radix_block_coarse vs n
//   key_bits        32-bit vs 16-bit depth keys vs n
//   sim             every simulation variant vs n (16 attractors)
//   sim_attractors  simulation variants vs attractor count at 2^20 particles
//   pipeline        full frame (sim, keys, sort, transfer, draw) per pipeline mode,
//                   including unsorted and OIT drawing (galaxy and smoke scenes)
//   visual          sorted vs unsorted, 16-bit keys and OIT screenshots with image
//                   differences per scene, plus an OIT weight sweep
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "app/pipeline.h"
#include "bench/results.h"
#include "common/image_io.h"
#include "common/platform.h"
#include "common/system_info.h"
#include "scan/scan.h"
#include "sim/scenes.h"
#include "sim/sim.h"
#include "sort/keys.h"
#include "sort/sort.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Settings {
    std::string out;
    std::set<std::string> experiments;
    bool quick = false;
    int reps = 20, warmup = 3, cpuReps = 5;
    int maxLog2 = 24;
    std::string commandLine;
};

const std::vector<std::string> kAllExperiments = {"scan",           "sort", "sort_dist", "radix_bits", "key_bits",
                                                  "sim",            "sim_attractors", "pipeline", "visual"};

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<long long> sizes(const Settings& s, int lo, int hi) {
    std::vector<long long> v;
    hi = std::min(hi, s.maxLog2);
    for (int k = lo; k <= hi; k += s.quick ? 2 : 1) v.push_back(1LL << k);
    return v;
}

constexpr double kSpinUpMs = 250.0;

// Overwrites a buffer twice the size of L2. Without this, inputs up to ~1M
// elements stay in the 64 MB L2 of recent GPUs between repetitions and the
// timings measure cache bandwidth instead of memory bandwidth.
void flushL2() {
    static DeviceBuffer<uint8_t> scratch;
    static size_t bytes = 0;
    static int counter = 0;
    if (!bytes) {
        int l2 = 0;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        bytes = std::max<size_t>(2 * (size_t)l2, 16u << 20);
        scratch.resize(bytes);
    }
    CUDA_CHECK(cudaMemset(scratch.get(), ++counter & 0xff, bytes));
}

// Times `op` reps times after warmup. `prepare` runs before each call, untimed.
// GPU ops are timed with CUDA events after an L2 flush, CPU ops with a steady clock.
std::vector<double> timeIt(int warmup, int reps, bool gpu, const std::function<void()>& prepare,
                           const std::function<void()>& op) {
    std::vector<double> out;
    GpuTimer timer;
    if (gpu) {
        // GPUs drop their core and memory clocks when idle and ramp up under
        // sustained load. Short bursts of work would be timed at whatever clock
        // the GPU happened to be in, so keep it busy for a while first.
        auto t0 = Clock::now();
        while (std::chrono::duration<double, std::milli>(Clock::now() - t0).count() < kSpinUpMs) {
            prepare();
            op();
            CUDA_CHECK(cudaDeviceSynchronize());
        }
    }
    for (int r = 0; r < warmup + reps; ++r) {
        prepare();
        double ms;
        if (gpu) {
            flushL2();
            CUDA_CHECK(cudaDeviceSynchronize());
            timer.start();
            op();
            timer.stop();
            ms = timer.elapsedMs();
        } else {
            auto t0 = Clock::now();
            op();
            ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        if (r >= warmup) out.push_back(ms);
    }
    return out;
}

void record(ResultWriter& w, const std::string& exp, const std::string& variant, long long n,
            const std::string& dist, const std::string& param, const std::string& pv, const std::string& metric,
            const std::vector<double>& samples) {
    for (size_t r = 0; r < samples.size(); ++r) w.add(exp, variant, n, dist, param, pv, metric, (int)r, samples[r]);
    w.flush();
    std::fprintf(stderr, "  %-16s %-22s n=%-9lld %-12s %s=%-6s median %10.4f ms\n", exp.c_str(), variant.c_str(), n,
                 dist.c_str(), param.c_str(), pv.c_str(), median(samples));
}

// ---------------------------------------------------------------- input data

// Particle positions of the galaxy scene after `frames` GPU steps.
std::vector<float4> scenePositions(int n, int frames = 60) {
    Scene scene = makeScene(SceneId::Galaxy);
    ParticlesHost h = initParticles(n, scene.params);
    DeviceBuffer<float4> pos, vel, attr(kMaxAttractors);
    pos.upload(h.pos.data(), n);
    vel.upload(h.vel.data(), n);
    std::vector<float4> a;
    for (int f = 0; f < frames; ++f) {
        SimParams P = scene.params;
        advanceFrame(P, f);
        sceneAttractors(scene, P.time, -1, a);
        P.numAttractors = (int)a.size();
        attr.upload(a.data(), a.size());
        simStepSoA(SimVariant::SoASharedFast, pos.get(), vel.get(), n, P, attr.get());
    }
    pos.download(h.pos.data(), n);
    return h.pos;
}

std::vector<uint32_t> sceneKeys(const std::vector<float4>& pos, int bits, float yawOffset = 0.f) {
    Scene scene = makeScene(SceneId::Galaxy);
    Camera cam = sceneCamera(scene);
    cam.yaw += yawOffset;
    std::vector<uint32_t> keys(pos.size()), idx(pos.size());
    computeKeysCpu(pos.data(), (int)pos.size(), cam.keyParams(bits, scene.boundsRadius), keys.data(), idx.data());
    return keys;
}

// Keys of the next frame when the previous frame's order is kept: sort by the
// current camera, rotate the camera slightly, recompute in that order.
std::vector<uint32_t> nearlySortedKeys(const std::vector<float4>& pos) {
    std::vector<uint32_t> keys = sceneKeys(pos, 32), order(pos.size());
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return keys[a] < keys[b]; });
    std::vector<float4> reordered(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) reordered[i] = pos[order[i]];
    return sceneKeys(reordered, 32, 0.01f);
}

std::vector<uint32_t> makeKeys(const std::string& dist, long long n, std::mt19937& rng) {
    std::vector<uint32_t> k(n);
    if (dist == "uniform") for (auto& x : k) x = rng();
    else if (dist == "all_equal") std::fill(k.begin(), k.end(), 0x5eed5eedu);
    else if (dist == "few_unique") for (auto& x : k) x = (rng() % 16) * 0x10000001u;
    else if (dist == "scene") k = sceneKeys(scenePositions((int)n), 32);
    else if (dist == "scene16") k = sceneKeys(scenePositions((int)n), 16);
    else if (dist == "nearly_sorted") k = nearlySortedKeys(scenePositions((int)n));
    return k;
}

// ---------------------------------------------------------------- experiments

void benchScan(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[scan]\n");
    Scanner scanner;
    std::mt19937 rng(7);
    for (long long n : sizes(s, 14, 24)) {
        std::vector<uint32_t> h(n), ho(n);
        for (auto& x : h) x = rng() % 16;
        DeviceBuffer<uint32_t> in, out(n);
        in.upload(h.data(), n);
        if (n <= (1LL << 22))
            record(w, "scan", "cpu", n, "uniform", "-", "-", "time_ms",
                   timeIt(1, s.cpuReps, false, [] {}, [&] { scanExclusiveCpu(h.data(), ho.data(), n); }));
        for (ScanAlgo a : allScanAlgos())
            record(w, "scan", scanAlgoName(a), n, "uniform", "-", "-", "time_ms",
                   timeIt(s.warmup, s.reps, true, [] {}, [&] { scanner.exclusive(a, in.get(), out.get(), n); }));
    }
}

// Sorts copies of `keys` with `algo`; returns per-rep times.
std::vector<double> timeSort(const Settings& s, Sorter& sorter, SortAlgo algo, const std::vector<uint32_t>& keys,
                             int endBit = 32, int radixBits = 4) {
    const size_t n = keys.size();
    std::vector<uint32_t> vals(n);
    std::iota(vals.begin(), vals.end(), 0u);
    if (algo == SortAlgo::CpuStdSort) {
        std::vector<uint32_t> k, v;
        return timeIt(1, s.cpuReps, false, [&] { k = keys; v = vals; }, [&] { sortPairsCpu(k.data(), v.data(), n); });
    }
    DeviceBuffer<uint32_t> srcK, srcV, k(n), v(n);
    srcK.upload(keys.data(), n);
    srcV.upload(vals.data(), n);
    return timeIt(
        s.warmup, s.reps, true,
        [&] {
            CUDA_CHECK(cudaMemcpy(k.get(), srcK.get(), n * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(v.get(), srcV.get(), n * 4, cudaMemcpyDeviceToDevice));
        },
        [&] { sorter.sort(algo, k.get(), v.get(), n, 0, endBit, radixBits); });
}

void benchSort(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[sort]\n");
    Sorter sorter;
    std::mt19937 rng(11);
    for (const char* dist : {"scene", "uniform"}) {
        for (long long n : sizes(s, 14, 24)) {
            std::vector<uint32_t> keys = makeKeys(dist, n, rng);
            for (SortAlgo a : allSortAlgos()) {
                if (a == SortAlgo::CpuStdSort && n > (1LL << 22)) continue;
                record(w, "sort", sortAlgoName(a), n, dist, "-", "-", "time_ms", timeSort(s, sorter, a, keys));
            }
            // Last custom step: 8-bit digits (chosen from the radix_bits experiment).
            record(w, "sort", "radix_block_coarse_8bit", n, dist, "-", "-", "time_ms",
                   timeSort(s, sorter, SortAlgo::RadixBlockCoarse, keys, 32, 8));
        }
    }
}

void benchSortDist(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[sort_dist]\n");
    Sorter sorter;
    std::mt19937 rng(13);
    const long long n = 1LL << std::min(22, s.maxLog2);
    for (const char* dist : {"uniform", "scene", "nearly_sorted", "few_unique", "all_equal"}) {
        std::vector<uint32_t> keys = makeKeys(dist, n, rng);
        for (SortAlgo a : allSortAlgos())
            record(w, "sort_dist", sortAlgoName(a), n, dist, "-", "-", "time_ms", timeSort(s, sorter, a, keys));
        record(w, "sort_dist", "radix_block_coarse_8bit", n, dist, "-", "-", "time_ms",
               timeSort(s, sorter, SortAlgo::RadixBlockCoarse, keys, 32, 8));
    }
}

void benchRadixBits(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[radix_bits]\n");
    Sorter sorter;
    std::mt19937 rng(17);
    for (long long n : sizes(s, 16, 24)) {
        std::vector<uint32_t> keys = makeKeys("scene", n, rng);
        for (int bits : {1, 2, 4, 8})
            record(w, "radix_bits", "radix_block_coarse", n, "scene", "radix_bits", std::to_string(bits), "time_ms",
                   timeSort(s, sorter, SortAlgo::RadixBlockCoarse, keys, 32, bits));
    }
}

void benchKeyBits(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[key_bits]\n");
    Sorter sorter;
    std::mt19937 rng(19);
    for (long long n : sizes(s, 14, 24)) {
        std::vector<float4> pos = scenePositions((int)n);
        for (int bits : {32, 16}) {
            std::vector<uint32_t> keys = sceneKeys(pos, bits);
            for (SortAlgo a : {SortAlgo::RadixSplit, SortAlgo::RadixBlockCoarse, SortAlgo::Cub})
                record(w, "key_bits", sortAlgoName(a), n, "scene", "key_bits", std::to_string(bits), "time_ms",
                       timeSort(s, sorter, a, keys, bits));
            record(w, "key_bits", "radix_block_coarse_8bit", n, "scene", "key_bits", std::to_string(bits), "time_ms",
                   timeSort(s, sorter, SortAlgo::RadixBlockCoarse, keys, bits, 8));
        }
    }
}

// Runs `variant` on a fresh copy of the swarm scene; returns per-step times.
std::vector<double> timeSim(const Settings& s, SimVariant variant, int n, int numAttractors) {
    Scene scene = makeScene(SceneId::Swarm);
    ParticlesHost init = initParticles(n, scene.params);
    SimParams P = scene.params;
    advanceFrame(P, 10);
    std::vector<float4> attr;
    sceneAttractors(scene, P.time, numAttractors, attr);
    P.numAttractors = (int)attr.size();
    // Particles keep evolving across reps, as in the real app. The step
    // count is small, so the state stays representative.
    if (variant == SimVariant::Cpu) {
        ParticlesHost h = init;
        return timeIt(1, s.cpuReps, false, [] {},
                      [&] { simStepCpu(h.pos.data(), h.vel.data(), n, P, attr.data()); });
    }
    DeviceBuffer<float4> attrD(kMaxAttractors);
    if (!attr.empty()) attrD.upload(attr.data(), attr.size());
    uploadConstAttractors(attr.data(), (int)attr.size());
    if (variant == SimVariant::AoS) {
        std::vector<ParticleAoS> a = toAoS(init);
        DeviceBuffer<ParticleAoS> d;
        d.upload(a.data(), n);
        return timeIt(s.warmup, s.reps, true, [] {}, [&] { simStepAoS(d.get(), n, P, attrD.get()); });
    }
    DeviceBuffer<float4> pos, vel;
    pos.upload(init.pos.data(), n);
    vel.upload(init.vel.data(), n);
    return timeIt(s.warmup, s.reps, true, [] {},
                  [&] { simStepSoA(variant, pos.get(), vel.get(), n, P, attrD.get()); });
}

void benchSim(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[sim]\n");
    for (long long n : sizes(s, 14, 24))
        for (SimVariant v : allSimVariants()) {
            if (v == SimVariant::Cpu && n > (1LL << 22)) continue;
            record(w, "sim", simVariantName(v), n, "swarm", "attractors", "16", "time_ms",
                   timeSim(s, v, (int)n, 16));
        }
}

void benchSimAttractors(const Settings& s, ResultWriter& w) {
    std::fprintf(stderr, "[sim_attractors]\n");
    const int n = 1 << std::min(20, s.maxLog2);
    for (int k : {0, 1, 4, 16, 64, 256, 1024})
        for (SimVariant v : allSimVariants()) {
            if (v == SimVariant::Cpu) continue;
            record(w, "sim_attractors", simVariantName(v), n, "swarm", "attractors", std::to_string(k), "time_ms",
                   timeSim(s, v, n, k));
        }
}

// ---------------------------------------------------------------- GL experiments

struct PipelineVariant {
    const char* name;
    PipelineConfig cfg;
    bool shuffled = false;  // draw through a fixed random permutation instead of buffer order
};

std::vector<PipelineVariant> pipelineVariants() {
    auto make = [](PipelineMode m, Transparency t, SortAlgo a, bool fused, int bits, bool fp32 = false) {
        PipelineConfig c;
        c.mode = m;
        c.transparency = t;
        c.sortAlgo = a;
        c.fusedKeys = fused;
        c.keyBits = bits;
        c.oit.fp32 = fp32;
        return c;
    };
    const SortAlgo best = SortAlgo::RadixBlockCoarse;
    const auto sorted = Transparency::Sorted, unsorted = Transparency::Unsorted, oit = Transparency::Oit;
    const auto interop = PipelineMode::GpuInterop;
    return {
        {"cpu", make(PipelineMode::Cpu, sorted, best, false, 32)},
        {"gpu_roundtrip", make(PipelineMode::GpuRoundTrip, sorted, best, false, 32)},
        {"gpu_interop", make(interop, sorted, best, false, 32)},
        {"gpu_interop_fused", make(interop, sorted, best, true, 32)},
        {"gpu_interop_fused_16bit", make(interop, sorted, best, true, 16)},
        {"gpu_interop_cub_16bit", make(interop, sorted, SortAlgo::Cub, true, 16)},
        {"gpu_interop_nosort", make(interop, unsorted, best, true, 32)},
        {"gpu_interop_nosort_shuffled", make(interop, unsorted, best, true, 32), true},
        {"gpu_interop_oit", make(interop, oit, best, true, 32)},
        {"gpu_interop_oit_shuffled", make(interop, oit, best, true, 32), true},
        {"gpu_interop_oit_fp32", make(interop, oit, best, true, 32, true)},
    };
}

std::vector<uint32_t> shuffledOrder(int n) {
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(1234));
    return order;
}

void benchPipeline(const Settings& s, ResultWriter& w, Renderer& renderer) {
    std::fprintf(stderr, "[pipeline]\n");
    const int frames = s.reps, warm = 10;
    for (SceneId scene : {SceneId::Galaxy, SceneId::Smoke})
    for (long long n : sizes(s, 16, 22)) {
        for (const PipelineVariant& pv : pipelineVariants()) {
            if (pv.cfg.mode == PipelineMode::Cpu && n > (1LL << 20)) continue;
            if (pv.cfg.mode == PipelineMode::GpuInterop && !interopAvailable()) continue;
            Pipeline pipe(renderer);
            pipe.reset(scene, (int)n, pv.cfg);
            if (pv.shuffled) pipe.overrideOrder(shuffledOrder((int)n));
            Camera cam = sceneCamera(pipe.scene(), (float)renderer.width() / renderer.height());
            const int reps = pv.cfg.mode == PipelineMode::Cpu ? s.cpuReps : frames;
            std::vector<double> sim, keys, sort, transfer, draw, frame;
            // Spin up the GPU clocks (see timeIt), then the timed frames.
            for (auto t0 = Clock::now();
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count() < kSpinUpMs;) {
                pipe.update(cam);
                pipe.draw(cam);
                glFinish();
            }
            for (int f = 0; f < warm + reps; ++f) {
                cam.yaw += 0.003f;
                glFinish();
                CUDA_CHECK(cudaDeviceSynchronize());
                auto t0 = Clock::now();
                pipe.update(cam);
                pipe.draw(cam);
                glFinish();
                double frameMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const StageTimes& t = pipe.times();
                if (f < warm) continue;
                sim.push_back(t.sim);
                keys.push_back(t.keys);
                sort.push_back(t.sort);
                transfer.push_back(t.transfer);
                draw.push_back(t.draw);
                frame.push_back(frameMs);
            }
            const char* d = sceneName(scene);
            for (auto& [metric, v] : std::vector<std::pair<const char*, std::vector<double>*>>{
                     {"sim_ms", &sim}, {"keys_ms", &keys}, {"sort_ms", &sort}, {"transfer_ms", &transfer},
                     {"draw_ms", &draw}})
                for (size_t r = 0; r < v->size(); ++r) w.add("pipeline", pv.name, n, d, "-", "-", metric, (int)r, (*v)[r]);
            record(w, "pipeline", pv.name, n, d, "-", "-", "frame_ms", frame);
        }
    }
}

double meanAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, double* changedFraction) {
    double s = 0;
    size_t changed = 0;
    for (size_t p = 0; p < a.size(); p += 4) {
        int m = 0;
        for (int c = 0; c < 3; ++c) {
            int d = std::abs((int)a[p + c] - (int)b[p + c]);
            s += d;
            m = std::max(m, d);
        }
        if (m > 8) ++changed;
    }
    *changedFraction = (double)changed / (a.size() / 4);
    return s / (a.size() / 4 * 3);
}

void benchVisual(const Settings& s, ResultWriter& w, Renderer& renderer) {
    std::fprintf(stderr, "[visual]\n");
    const std::string imgDir = w.dir() + "/images";
    makeDirs(imgDir);
    const int n = 1 << std::min(20, s.maxLog2);
    for (SceneId id : allScenes()) {
        Pipeline pipe(renderer);
        PipelineConfig cfg;
        pipe.reset(id, n, cfg);
        Camera cam = sceneCamera(pipe.scene(), (float)renderer.width() / renderer.height());
        for (int f = 0; f < 240; ++f) pipe.update(cam);
        auto render = [&](const PipelineConfig& c) {
            pipe.setConfig(c);
            pipe.draw(cam);
            std::vector<uint8_t> img;
            renderer.readPixels(img);
            return img;
        };
        const std::string name = sceneName(id);
        auto save = [&](const char* kind, const std::vector<uint8_t>& img) {
            writePng(imgDir + "/" + name + "_" + kind + ".png", img, renderer.width(), renderer.height(), true);
        };
        auto compare = [&](const char* variant, const std::string& param, const std::string& value,
                           const std::vector<uint8_t>& sorted, const std::vector<uint8_t>& img) {
            double frac = 0, d = meanAbsDiff(sorted, img, &frac);
            w.add("visual", variant, n, name, param, value, "mean_abs_diff", 0, d);
            w.add("visual", variant, n, name, param, value, "changed_pixel_fraction", 0, frac);
            return d;
        };

        const std::vector<uint8_t> sorted = render(cfg);
        save("sorted", sorted);
        PipelineConfig c = cfg;
        c.transparency = Transparency::Unsorted;
        const std::vector<uint8_t> unsorted = render(c);
        save("unsorted", unsorted);
        const double dUnsorted = compare("unsorted", "-", "-", sorted, unsorted);

        // Same particles sorted with 16-bit keys: is the quantization visible?
        c = cfg;
        c.keyBits = 16;
        pipe.setConfig(c);
        std::vector<float4> pos;
        std::vector<uint32_t> keys, idx;
        pipe.downloadState(pos, keys, idx);
        std::vector<uint32_t> k16(n), order(n);
        computeKeysCpu(pos.data(), n, cam.keyParams(16, pipe.scene().boundsRadius), k16.data(), order.data());
        sortPairsCpu(k16.data(), order.data(), n);
        pipe.overrideOrder(order);
        pipe.draw(cam);
        std::vector<uint8_t> sorted16;
        renderer.readPixels(sorted16);
        save("sorted16", sorted16);
        const double d16 = compare("sorted16", "-", "-", sorted, sorted16);

        // Weighted blended OIT at the default weight, a weight sweep and fp32 accumulation.
        c = cfg;
        c.transparency = Transparency::Oit;
        const std::vector<uint8_t> oit = render(c);
        save("oit", oit);
        const double dOit = compare("oit", "-", "-", sorted, oit);
        for (float ratio : {1.f, 10.f, 100.f, 1000.f}) {
            c.oit.weightRatio = ratio;
            compare("oit", "weight_ratio", std::to_string((int)ratio), sorted, render(c));
        }
        c.oit = OitOptions{};
        c.oit.fp32 = true;
        compare("oit_fp32", "-", "-", sorted, render(c));
        w.flush();
        std::fprintf(stderr, "  %-8s mean |sorted - x|: unsorted %.3f, 16-bit keys %.3f, OIT %.3f\n", name.c_str(),
                     dUnsorted, d16, dOit);
    }
}

Settings parseArgs(int argc, char** argv) {
    Settings s;
    for (int i = 0; i < argc; ++i) s.commandLine += (i ? " " : "") + std::string(argv[i]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--out") s.out = next();
        else if (a == "--experiments") {
            std::stringstream ss(next());
            std::string e;
            while (std::getline(ss, e, ',')) {
                if (std::find(kAllExperiments.begin(), kAllExperiments.end(), e) == kAllExperiments.end()) {
                    std::fprintf(stderr, "unknown experiment %s\n", e.c_str());
                    std::exit(2);
                }
                s.experiments.insert(e);
            }
        } else if (a == "--quick") s.quick = true;
        else if (a == "--reps") s.reps = std::stoi(next());
        else if (a == "--warmup") s.warmup = std::stoi(next());
        else if (a == "--max-log2") s.maxLog2 = std::stoi(next());
        else {
            std::fprintf(stderr, 
                         "unknown option %s\n\n"
                         "particles_bench [--out DIR] [--experiments a,b,...] [--quick]\n"
                         "                [--reps R] [--warmup W] [--max-log2 K]\n\nexperiments:",
                         a.c_str());
            for (const auto& e : kAllExperiments) std::fprintf(stderr, " %s", e.c_str());
            std::fprintf(stderr, "\n");
            std::exit(2);
        }
    }
    if (s.experiments.empty()) s.experiments.insert(kAllExperiments.begin(), kAllExperiments.end());
    if (s.quick) {
        s.reps = std::min(s.reps, 5);
        s.cpuReps = 2;
        s.warmup = std::min(s.warmup, 2);
    }
    return s;
}

std::string defaultOutDir() {
    const std::string results = writableDir("results");
    if (results.empty()) fatalError("Cannot write results here. Choose a folder with --out.");
    std::string gpu = gpuName();
    for (char& c : gpu) c = std::isalnum((unsigned char)c) ? (char)std::tolower((unsigned char)c) : '-';
    return results + "/" + timestampForPath() + "_" + gpu;
}

}  // namespace

int main(int argc, char** argv) {
    Settings s = parseArgs(argc, argv);
    auto want = [&](const char* e) { return s.experiments.count(e) > 0; };

    // The window comes first because it decides which GPU every experiment runs on.
    requireGpu();
    GLFWwindow* window = nullptr;
    if (want("pipeline") || want("visual")) {
        window = createGlWindow(1280, 720, "particles_bench", false);
        if (!connectCudaToGl()) std::fprintf(stderr, "Skipping the interop variants of the pipeline experiment.\n");
    }
    if (s.out.empty()) s.out = defaultOutDir();
    if (!makeDirs(s.out)) fatalError("Cannot create " + s.out + ". Choose another folder with --out.");
    ResultWriter w(s.out);
    std::fprintf(stderr, "writing results to %s\n", s.out.c_str());

    std::ostringstream meta;
    std::string exps;
    for (const auto& e : s.experiments) exps += (exps.empty() ? "\"" : ", \"") + e + "\"";
    meta << "{\n\"run\": {\"started\": \"" << timestampIso() << "\", \"command\": \"" << jsonEscape(s.commandLine)
         << "\", \"experiments\": [" << exps << "], \"quick\": " << (s.quick ? "true" : "false")
         << ", \"reps\": " << s.reps << ", \"warmup\": " << s.warmup << ", \"cpu_reps\": " << s.cpuReps
         << ", \"max_log2\": " << s.maxLog2 << "},\n\"system\": " << systemInfoJson() << "\n}";
    w.writeMeta(meta.str());

    if (want("scan")) benchScan(s, w);
    if (want("sort")) benchSort(s, w);
    if (want("sort_dist")) benchSortDist(s, w);
    if (want("radix_bits")) benchRadixBits(s, w);
    if (want("key_bits")) benchKeyBits(s, w);
    if (want("sim")) benchSim(s, w);
    if (want("sim_attractors")) benchSimAttractors(s, w);
    if (window) {
        {
            Renderer renderer;
            renderer.init(1280, 720);
            if (want("pipeline")) benchPipeline(s, w, renderer);
            if (want("visual")) benchVisual(s, w, renderer);
        }
        destroyGlWindow(window);
    }
    std::fprintf(stderr, "done: %s\n", s.out.c_str());
    std::printf("%s\n", s.out.c_str());
    return 0;
}
