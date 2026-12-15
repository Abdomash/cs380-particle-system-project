// Unit tests for every component, against CPU references. No OpenGL needed.
//
//   particles_tests [filter]     runs tests whose name contains filter
//
// scan   each GPU scan == CPU exclusive scan, for sizes around tile boundaries
// sort   each GPU sort on several key distributions and sizes:
//          keys sorted, values a permutation carrying their keys, and for
//          stable algorithms values identical to std::stable_sort
//        partial bit ranges (16-bit keys) and every radix digit width
// keys   floatToSortable preserves float order; depth keys go back to front
// sim    every GPU variant matches the CPU reference after several steps;
//        the fused sim+keys kernel matches sim followed by the keys kernel
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common/platform.h"
#include "scan/scan.h"
#include "sim/scenes.h"
#include "sim/sim.h"
#include "sort/keys.h"
#include "sort/sort.h"

namespace {

int g_checks = 0, g_failures = 0;
std::string g_current;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_failures;                                                      \
            std::printf("  FAIL [%s] line %d: ", g_current.c_str(), __LINE__); \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

const std::vector<size_t> kSizes = {1,    2,    3,    31,    32,    33,     255,    256,   257,
                                    1000, 1023, 1024, 1025,  2047,  2048,   2049,   4097,  65536,
                                    65537, 100003, (1u << 20) + 13, 3000017};

// ---------------------------------------------------------------- scan
void testScan() {
    Scanner scanner;
    std::mt19937 rng(1);
    for (ScanAlgo algo : allScanAlgos()) {
        g_current = std::string("scan/") + scanAlgoName(algo);
        for (size_t n : kSizes) {
            std::vector<uint32_t> in(n), expect(n), got(n);
            for (auto& x : in) x = rng() % 7;
            scanExclusiveCpu(in.data(), expect.data(), n);
            DeviceBuffer<uint32_t> dIn, dOut(n);
            dIn.upload(in.data(), n);
            scanner.exclusive(algo, dIn.get(), dOut.get(), n);
            dOut.download(got.data(), n);
            size_t firstBad = n;
            for (size_t i = 0; i < n; ++i)
                if (got[i] != expect[i]) { firstBad = i; break; }
            CHECK(firstBad == n, "n=%zu first mismatch at %zu (got %u, want %u)", n, firstBad,
                  firstBad < n ? got[firstBad] : 0, firstBad < n ? expect[firstBad] : 0);
        }
        // In place (out == in), as used for the recursive block sums.
        size_t n = 100003;
        std::vector<uint32_t> in(n, 1), expect(n), got(n);
        scanExclusiveCpu(in.data(), expect.data(), n);
        DeviceBuffer<uint32_t> d;
        d.upload(in.data(), n);
        scanner.exclusive(algo, d.get(), d.get(), n);
        d.download(got.data(), n);
        CHECK(got == expect, "in-place scan differs");
    }
}

// ---------------------------------------------------------------- sort
using KeyGen = std::function<uint32_t(size_t i, size_t n, std::mt19937& rng)>;
struct Distribution {
    const char* name;
    KeyGen gen;
};

const std::vector<Distribution>& distributions() {
    static const std::vector<Distribution> d = {
        {"uniform", [](size_t, size_t, std::mt19937& r) { return (uint32_t)r(); }},
        {"all_equal", [](size_t, size_t, std::mt19937&) { return 0x12345678u; }},
        {"sorted", [](size_t i, size_t, std::mt19937&) { return (uint32_t)i * 3u; }},
        {"reverse", [](size_t i, size_t n, std::mt19937&) { return (uint32_t)(n - i) * 3u; }},
        {"few_unique", [](size_t, size_t, std::mt19937& r) { return (uint32_t)(r() % 4) << 28; }},
        {"max_keys", [](size_t, size_t, std::mt19937& r) { return 0xffffffffu - (r() % 3); }},
    };
    return d;
}

// Sorts on the device (or host for the CPU baseline) and checks the result.
void checkSort(Sorter& sorter, SortAlgo algo, const std::vector<uint32_t>& keys, int beginBit, int endBit,
               int radixBits, const char* what) {
    const size_t n = keys.size();
    std::vector<uint32_t> vals(n);
    std::iota(vals.begin(), vals.end(), 0u);
    std::vector<uint32_t> gotK = keys, gotV = vals;
    if (algo == SortAlgo::CpuStdSort) {
        sortPairsCpu(gotK.data(), gotV.data(), n);
    } else {
        DeviceBuffer<uint32_t> dK, dV;
        dK.upload(keys.data(), n);
        dV.upload(vals.data(), n);
        sorter.sort(algo, dK.get(), dV.get(), n, beginBit, endBit, radixBits);
        CUDA_CHECK(cudaDeviceSynchronize());
        dK.download(gotK.data(), n);
        dV.download(gotV.data(), n);
    }

    const uint32_t mask = (endBit - beginBit == 32) ? 0xffffffffu : (((1u << (endBit - beginBit)) - 1u) << beginBit);
    std::vector<uint32_t> expectV = vals;
    std::stable_sort(expectV.begin(), expectV.end(),
                     [&](uint32_t a, uint32_t b) { return (keys[a] & mask) < (keys[b] & mask); });

    std::vector<char> seen(n, 0);
    bool perm = true, carried = true, sorted = true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = gotV[i];
        if (v >= n || seen[v]) { perm = false; break; }
        seen[v] = 1;
        if (keys[v] != gotK[i]) carried = false;
        if (i > 0 && (gotK[i - 1] & mask) > (gotK[i] & mask)) sorted = false;
    }
    CHECK(perm, "%s n=%zu: values are not a permutation", what, n);
    CHECK(carried, "%s n=%zu: keys and values got separated", what, n);
    CHECK(sorted, "%s n=%zu: keys not sorted", what, n);
    if (isStable(algo)) CHECK(gotV == expectV, "%s n=%zu: differs from std::stable_sort", what, n);
}

void testSort() {
    Sorter sorter;
    std::mt19937 rng(2);
    for (SortAlgo algo : allSortAlgos()) {
        g_current = std::string("sort/") + sortAlgoName(algo);
        for (const auto& dist : distributions()) {
            for (size_t n : kSizes) {
                if (algo == SortAlgo::BitonicGlobal && n > 100003) continue;  // slow, covered by shared
                std::vector<uint32_t> keys(n);
                for (size_t i = 0; i < n; ++i) keys[i] = dist.gen(i, n, rng);
                checkSort(sorter, algo, keys, 0, 32, 4, dist.name);
            }
        }
    }

    // Partial bit ranges: the pipeline sorts 16-bit depth keys with endBit = 16.
    for (SortAlgo algo : {SortAlgo::RadixSplit, SortAlgo::RadixBlockSmem, SortAlgo::RadixBlockWarp,
                          SortAlgo::RadixBlockCoarse, SortAlgo::Cub}) {
        g_current = std::string("sort_bits/") + sortAlgoName(algo);
        for (size_t n : {size_t(1000), size_t(65537), size_t(1u << 20)}) {
            std::vector<uint32_t> keys(n);
            for (auto& k : keys) k = rng();  // upper bits are noise that must be ignored
            checkSort(sorter, algo, keys, 0, 16, 4, "bits[0,16)");
            checkSort(sorter, algo, keys, 0, 13, 4, "bits[0,13)");  // last digit is partial
        }
    }

    // Every digit width of the coarsened radix sort.
    g_current = "sort_radix_bits";
    for (int bits : {1, 2, 4, 8}) {
        for (size_t n : {size_t(5), size_t(4097), size_t(100003), size_t(1u << 20)}) {
            std::vector<uint32_t> keys(n);
            for (auto& k : keys) k = rng();
            char what[32];
            std::snprintf(what, sizeof what, "radix_bits=%d", bits);
            checkSort(sorter, SortAlgo::RadixBlockCoarse, keys, 0, 32, bits, what);
            checkSort(sorter, SortAlgo::RadixBlockCoarse, keys, 0, 16, bits, what);
        }
    }
}

// ---------------------------------------------------------------- keys
void testKeys() {
    g_current = "keys/float_to_sortable";
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1e4f, 1e4f);
    std::vector<float> fs = {-INFINITY, -1e30f, -1.f, -1e-30f, -0.f, 0.f, 1e-30f, 1.f, 1e30f, INFINITY};
    for (int i = 0; i < 100000; ++i) fs.push_back(u(rng));
    std::sort(fs.begin(), fs.end());
    bool ok = true;
    for (size_t i = 1; i < fs.size(); ++i)
        if (fs[i - 1] < fs[i] && !(floatToSortable(fs[i - 1]) < floatToSortable(fs[i]))) ok = false;
    CHECK(ok, "floatToSortable does not preserve order");

    g_current = "keys/back_to_front";
    for (int bits : {32, 16}) {
        KeyParams kp{make_float3(0, 0, 10), make_float3(0, 0, -1), 0.f, 20.f, bits};
        // Farther points (more negative z) must get smaller-or-equal keys.
        bool mono = true;
        uint32_t prev = 0;
        for (float z = -9.9f; z < 9.9f; z += 0.01f) {
            uint32_t k = depthKey(make_float3(0.3f, -0.2f, z), kp);
            if (k < prev) mono = false;
            prev = k;
        }
        CHECK(mono, "%d-bit keys are not back to front", bits);
        if (bits == 16) CHECK(depthKey(make_float3(0, 0, -50), kp) == 0, "16-bit keys must clamp beyond far");
    }

    g_current = "keys/gpu_vs_cpu";
    const int n = 100003;
    std::vector<float4> pos(n);
    for (auto& p : pos) p = make_float4(u(rng) * 1e-3f, u(rng) * 1e-3f, u(rng) * 1e-3f, 0);
    for (int bits : {32, 16}) {
        KeyParams kp{make_float3(1, 2, 12), make_float3(0, -0.164f, -0.986f), 2.f, 22.f, bits};
        std::vector<uint32_t> ck(n), ci(n), gk(n), gi(n);
        computeKeysCpu(pos.data(), n, kp, ck.data(), ci.data());
        DeviceBuffer<float4> dp;
        dp.upload(pos.data(), n);
        DeviceBuffer<uint32_t> dk(n), di(n);
        computeKeysGpu(dp.get(), n, kp, dk.get(), di.get());
        dk.download(gk.data(), n);
        di.download(gi.data(), n);
        int bad = 0;
        for (int i = 0; i < n; ++i)
            if (gi[i] != ci[i] || gk[i] != ck[i]) ++bad;
        CHECK(bad == 0, "%d-bit: %d keys differ", bits, bad);
    }
}

// ---------------------------------------------------------------- sim
double maxRelDiff(const std::vector<float4>& a, const std::vector<float4>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float* x = &a[i].x;
        const float* y = &b[i].x;
        for (int c = 0; c < 4; ++c) m = std::max(m, std::fabs((double)x[c] - y[c]) / (1.0 + std::fabs((double)y[c])));
    }
    return m;
}

void testSim() {
    const int n = 50021, steps = 8;
    for (SceneId id : allScenes()) {
        for (int attractors : {-1, 64}) {
            Scene scene = makeScene(id);
            ParticlesHost ref = initParticles(n, scene.params);
            std::vector<float4> attr;
            for (int s = 0; s < steps; ++s) {
                SimParams P = scene.params;
                advanceFrame(P, s);
                sceneAttractors(scene, P.time, attractors, attr);
                P.numAttractors = (int)attr.size();
                simStepCpu(ref.pos.data(), ref.vel.data(), n, P, attr.data());
            }
            for (SimVariant var : allSimVariants()) {
                if (var == SimVariant::Cpu) continue;
                g_current = std::string("sim/") + simVariantName(var) + "/" + sceneName(id);
                ParticlesHost init = initParticles(n, scene.params);
                DeviceBuffer<float4> dPos, dVel, dAttr(kMaxAttractors);
                DeviceBuffer<ParticleAoS> dAoS;
                std::vector<ParticleAoS> aos = toAoS(init);
                if (var == SimVariant::AoS) dAoS.upload(aos.data(), n);
                else {
                    dPos.upload(init.pos.data(), n);
                    dVel.upload(init.vel.data(), n);
                }
                for (int s = 0; s < steps; ++s) {
                    SimParams P = scene.params;
                    advanceFrame(P, s);
                    sceneAttractors(scene, P.time, attractors, attr);
                    P.numAttractors = (int)attr.size();
                    if (P.numAttractors) dAttr.upload(attr.data(), attr.size());
                    if (var == SimVariant::SoAConst) uploadConstAttractors(attr.data(), (int)attr.size());
                    if (var == SimVariant::AoS) simStepAoS(dAoS.get(), n, P, dAttr.get());
                    else simStepSoA(var, dPos.get(), dVel.get(), n, P, dAttr.get());
                }
                ParticlesHost got;
                if (var == SimVariant::AoS) {
                    dAoS.download(aos.data(), n);
                    got = fromAoS(aos);
                } else {
                    got.pos.resize(n);
                    got.vel.resize(n);
                    dPos.download(got.pos.data(), n);
                    dVel.download(got.vel.data(), n);
                }
                // GPU rounding differs (FMA contraction, rsqrtf), so compare
                // with a tolerance; a wrong force or index is orders larger.
                double dp = maxRelDiff(got.pos, ref.pos), dv = maxRelDiff(got.vel, ref.vel);
                CHECK(dp < 2e-3 && dv < 2e-3, "attractors=%d max rel diff pos %.2e vel %.2e", attractors, dp, dv);
            }
        }
    }

    g_current = "sim/fused_keys";
    Scene scene = makeScene(SceneId::Swarm);
    ParticlesHost init = initParticles(n, scene.params);
    std::vector<float4> attr;
    SimParams P = scene.params;
    advanceFrame(P, 3);
    sceneAttractors(scene, P.time, -1, attr);
    P.numAttractors = (int)attr.size();
    KeyParams kp{make_float3(3, 2, 12), make_float3(-0.24f, -0.16f, -0.96f), 2.f, 22.f, 32};
    DeviceBuffer<float4> aPos, aVel, bPos, bVel, dAttr;
    dAttr.upload(attr.data(), attr.size());
    aPos.upload(init.pos.data(), n);
    aVel.upload(init.vel.data(), n);
    bPos.upload(init.pos.data(), n);
    bVel.upload(init.vel.data(), n);
    DeviceBuffer<uint32_t> ak(n), ai(n), bk(n), bi(n);
    simStepSoA(SimVariant::SoASharedFast, aPos.get(), aVel.get(), n, P, dAttr.get());
    computeKeysGpu(aPos.get(), n, kp, ak.get(), ai.get());
    simStepFusedKeys(bPos.get(), bVel.get(), n, P, dAttr.get(), kp, bk.get(), bi.get());
    std::vector<uint32_t> hk1(n), hk2(n), hi1(n), hi2(n);
    ak.download(hk1.data(), n);
    bk.download(hk2.data(), n);
    ai.download(hi1.data(), n);
    bi.download(hi2.data(), n);
    int diff = 0;
    for (int i = 0; i < n; ++i) diff += hk1[i] != hk2[i] || hi1[i] != hi2[i];
    CHECK(diff == 0, "fused keys differ from sim + keys kernel at %d of %d particles", diff, n);
}

}  // namespace

int main(int argc, char** argv) {
    requireGpu();
    const std::string filter = argc > 1 ? argv[1] : "";
    struct Test { const char* name; void (*fn)(); };
    const Test tests[] = {{"scan", testScan}, {"sort", testSort}, {"keys", testKeys}, {"sim", testSim}};
    for (const Test& t : tests) {
        if (!filter.empty() && std::string(t.name).find(filter) == std::string::npos) continue;
        int before = g_failures;
        std::printf("[%s]\n", t.name);
        t.fn();
        std::printf("  %s\n", g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
