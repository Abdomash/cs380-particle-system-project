// glad must be included before cuda_gl_interop.h, which would otherwise pull
// in the system <GL/gl.h>.
#include "app/pipeline.h"

#include <cuda_gl_interop.h>

#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool gInterop = true;

PipelineConfig supported(PipelineConfig cfg) {
    if (cfg.mode == PipelineMode::GpuInterop && !gInterop) cfg.mode = PipelineMode::GpuRoundTrip;
    return cfg;
}
}  // namespace

bool connectCudaToGl() {
    unsigned count = 0;
    int dev = 0;
    cudaDeviceProp prop{};
    gInterop = cudaGLGetDevices(&count, &dev, 1, cudaGLDeviceListAll) == cudaSuccess && count > 0 &&
               cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major * 10 + prop.minor >= 75 &&
               cudaSetDevice(dev) == cudaSuccess;
    cudaGetLastError();  // a failed query is an answer here, not an error for the next CUDA_CHECK_LAST
    if (!gInterop)
        std::fprintf(stderr, "OpenGL runs on %s, which CUDA cannot share buffers with. Copying through the CPU instead.\n",
                     (const char*)glGetString(GL_RENDERER));
    return gInterop;
}

bool interopAvailable() { return gInterop; }

const char* pipelineModeName(PipelineMode m) {
    switch (m) {
        case PipelineMode::Cpu: return "cpu";
        case PipelineMode::GpuRoundTrip: return "gpu_roundtrip";
        case PipelineMode::GpuInterop: return "gpu_interop";
    }
    return "?";
}

const char* transparencyName(Transparency t) {
    switch (t) {
        case Transparency::Sorted: return "sorted";
        case Transparency::Unsorted: return "unsorted";
        case Transparency::Oit: return "oit";
    }
    return "?";
}

Pipeline::Pipeline(Renderer& renderer) : renderer_(renderer) {
    for (auto& e : ev_) CUDA_CHECK(cudaEventCreate(&e));
}

Pipeline::~Pipeline() {
    releaseGpu();
    for (auto& e : ev_) cudaEventDestroy(e);
}

void Pipeline::releaseGpu() {
    for (auto& r : resources_) {
        if (r) cudaGraphicsUnregisterResource(r);
        r = nullptr;
    }
    if (pinnedPos_) cudaFreeHost(pinnedPos_);
    if (pinnedVel_) cudaFreeHost(pinnedVel_);
    if (pinnedIdx_) cudaFreeHost(pinnedIdx_);
    pinnedPos_ = pinnedVel_ = nullptr;
    pinnedIdx_ = nullptr;
}

void Pipeline::reset(SceneId id, int n, const PipelineConfig& cfg, int numAttractors) {
    releaseGpu();
    cfg_ = supported(cfg);
    scene_ = makeScene(id);
    n_ = n;
    frame_ = 0;
    attractorCount_ = numAttractors;
    eventsPending_ = false;
    customOrder_ = false;
    times_ = {};

    host_ = initParticles(n, scene_.params);
    hostKeys_.assign(n, 0);
    hostIdx_.resize(n);
    for (int i = 0; i < n; ++i) hostIdx_[i] = i;

    renderer_.allocateParticles(n);
    renderer_.upload(host_.pos.data(), host_.vel.data(), hostIdx_.data(), n);
    dAttr_.resize(kMaxAttractors);

    if (cfg_.mode == PipelineMode::Cpu) return;
    dKeys_.resize(n);
    if (cfg_.mode == PipelineMode::GpuInterop) {
        GLuint bufs[3] = {renderer_.posBuffer(), renderer_.velBuffer(), renderer_.indexBuffer()};
        for (int i = 0; i < 3; ++i)
            CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&resources_[i], bufs[i], cudaGraphicsRegisterFlagsNone));
    } else {
        dPos_.upload(host_.pos.data(), n);
        dVel_.upload(host_.vel.data(), n);
        dIdx_.resize(n);
        CUDA_CHECK(cudaMallocHost(&pinnedPos_, (size_t)n * sizeof(float4)));
        CUDA_CHECK(cudaMallocHost(&pinnedVel_, (size_t)n * sizeof(float4)));
        CUDA_CHECK(cudaMallocHost(&pinnedIdx_, (size_t)n * sizeof(uint32_t)));
    }
}

void Pipeline::setConfig(const PipelineConfig& requested) {
    const PipelineConfig cfg = supported(requested);
    if (cfg.mode != cfg_.mode) {
        reset(scene_.id, n_, cfg, attractorCount_);
        return;
    }
    if (cfg.transparency != cfg_.transparency) customOrder_ = false;
    cfg_ = cfg;
}

void Pipeline::mapInterop(float4** pos, float4** vel, uint32_t** idx) {
    CUDA_CHECK(cudaGraphicsMapResources(3, resources_));
    size_t bytes = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)pos, &bytes, resources_[0]));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)vel, &bytes, resources_[1]));
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)idx, &bytes, resources_[2]));
}

void Pipeline::unmapInterop() { CUDA_CHECK(cudaGraphicsUnmapResources(3, resources_)); }

void Pipeline::sortKeys(uint32_t* keys, uint32_t* idx) {
    if (cfg_.sortAlgo == SortAlgo::CpuStdSort) {  // GPU keys, host sort
        auto t0 = Clock::now();
        CUDA_CHECK(cudaMemcpy(hostKeys_.data(), keys, (size_t)n_ * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hostIdx_.data(), idx, (size_t)n_ * 4, cudaMemcpyDeviceToHost));
        sortPairsCpu(hostKeys_.data(), hostIdx_.data(), n_);
        CUDA_CHECK(cudaMemcpy(keys, hostKeys_.data(), (size_t)n_ * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(idx, hostIdx_.data(), (size_t)n_ * 4, cudaMemcpyHostToDevice));
        hostSortMs_ = msSince(t0);
        return;
    }
    sorter_.sort(cfg_.sortAlgo, keys, idx, n_, 0, cfg_.keyBits, cfg_.radixBits);
}

void Pipeline::update(const Camera& cam, bool simulate) {
    SimParams P = scene_.params;
    advanceFrame(P, frame_);
    sceneAttractors(scene_, P.time, attractorCount_, attractors_);
    P.numAttractors = (int)attractors_.size();
    const KeyParams kp = cam.keyParams(cfg_.keyBits, scene_.boundsRadius);
    const bool sorting = cfg_.sorting();
    if (simulate) ++frame_;
    if (sorting) customOrder_ = false;
    times_ = {};
    hostTransferMs_ = hostSortMs_ = 0;

    if (cfg_.mode == PipelineMode::Cpu) {
        auto t0 = Clock::now();
        if (simulate) simStepCpu(host_.pos.data(), host_.vel.data(), n_, P, attractors_.data());
        times_.sim = msSince(t0);
        if (sorting) {
            t0 = Clock::now();
            computeKeysCpu(host_.pos.data(), n_, kp, hostKeys_.data(), hostIdx_.data());
            times_.keys = msSince(t0);
            t0 = Clock::now();
            sortPairsCpu(hostKeys_.data(), hostIdx_.data(), n_);
            times_.sort = msSince(t0);
        }
        t0 = Clock::now();
        renderer_.upload(host_.pos.data(), host_.vel.data(), sorting ? hostIdx_.data() : nullptr, n_);
        times_.transfer = msSince(t0);
        return;
    }

    auto t0 = Clock::now();
    float4 *pos, *vel;
    uint32_t* idx;
    if (cfg_.mode == PipelineMode::GpuInterop) {
        mapInterop(&pos, &vel, &idx);
    } else {
        pos = dPos_.get();
        vel = dVel_.get();
        idx = dIdx_.get();
    }
    hostTransferMs_ += msSince(t0);
    if (simulate && P.numAttractors > 0)
        CUDA_CHECK(cudaMemcpyAsync(dAttr_.get(), attractors_.data(), P.numAttractors * sizeof(float4),
                                   cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(ev_[0]));
    const bool fused = simulate && sorting && cfg_.fusedKeys;
    if (fused) simStepFusedKeys(pos, vel, n_, P, dAttr_.get(), kp, dKeys_.get(), idx);
    else if (simulate) simStepSoA(SimVariant::SoASharedFast, pos, vel, n_, P, dAttr_.get());
    CUDA_CHECK(cudaEventRecord(ev_[1]));
    if (sorting && !fused) computeKeysGpu(pos, n_, kp, dKeys_.get(), idx);
    CUDA_CHECK(cudaEventRecord(ev_[2]));
    if (sorting) sortKeys(dKeys_.get(), idx);
    CUDA_CHECK(cudaEventRecord(ev_[3]));
    eventsPending_ = true;

    // The round trip's first copy would otherwise wait for the kernels and
    // count their time again as transfer.
    if (cfg_.mode == PipelineMode::GpuRoundTrip) CUDA_CHECK(cudaEventSynchronize(ev_[3]));
    t0 = Clock::now();
    if (cfg_.mode == PipelineMode::GpuInterop) {
        unmapInterop();
    } else {
        CUDA_CHECK(cudaMemcpy(pinnedPos_, pos, (size_t)n_ * sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(pinnedVel_, vel, (size_t)n_ * sizeof(float4), cudaMemcpyDeviceToHost));
        if (sorting) CUDA_CHECK(cudaMemcpy(pinnedIdx_, idx, (size_t)n_ * 4, cudaMemcpyDeviceToHost));
        renderer_.upload(pinnedPos_, pinnedVel_, sorting ? pinnedIdx_ : nullptr, n_);
    }
    hostTransferMs_ += msSince(t0);
}

void Pipeline::draw(const Camera& cam, float alphaScale, float sizeScale) {
    DrawOptions opt;
    opt.indexed = cfg_.sorting() || customOrder_;
    opt.oit = cfg_.transparency == Transparency::Oit;
    opt.oitOptions = cfg_.oit;
    const KeyParams kp = cam.keyParams(32, scene_.boundsRadius);
    opt.nearDepth = kp.nearDepth;
    opt.farDepth = kp.farDepth;
    opt.alphaScale = alphaScale * countAlphaScale(n_);
    opt.sizeScale = sizeScale;
    renderer_.draw(n_, cam, scene_.style, opt);
}

const StageTimes& Pipeline::times() {
    if (eventsPending_) {
        float a = 0, b = 0, c = 0;
        CUDA_CHECK(cudaEventSynchronize(ev_[3]));
        CUDA_CHECK(cudaEventElapsedTime(&a, ev_[0], ev_[1]));
        CUDA_CHECK(cudaEventElapsedTime(&b, ev_[1], ev_[2]));
        CUDA_CHECK(cudaEventElapsedTime(&c, ev_[2], ev_[3]));
        times_.sim = a;
        times_.keys = b;
        times_.sort = cfg_.sortAlgo == SortAlgo::CpuStdSort ? hostSortMs_ : c;
        times_.transfer = hostTransferMs_;
        eventsPending_ = false;
    }
    double d = renderer_.lastDrawMs();
    if (d > 0) times_.draw = d;
    return times_;
}

void Pipeline::downloadState(std::vector<float4>& pos, std::vector<uint32_t>& keys, std::vector<uint32_t>& idx) {
    pos.resize(n_);
    keys.resize(n_);
    idx.resize(n_);
    if (cfg_.mode == PipelineMode::Cpu) {
        pos = host_.pos;
        keys = hostKeys_;
        idx = hostIdx_;
        return;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(keys.data(), dKeys_.get(), (size_t)n_ * 4, cudaMemcpyDeviceToHost));
    if (cfg_.mode == PipelineMode::GpuInterop) {
        float4 *p, *v;
        uint32_t* ix;
        mapInterop(&p, &v, &ix);
        CUDA_CHECK(cudaMemcpy(pos.data(), p, (size_t)n_ * 16, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(idx.data(), ix, (size_t)n_ * 4, cudaMemcpyDeviceToHost));
        unmapInterop();
    } else {
        dPos_.download(pos.data(), n_);
        dIdx_.download(idx.data(), n_);
    }
}

void Pipeline::overrideOrder(const std::vector<uint32_t>& idx) {
    renderer_.upload(nullptr, nullptr, idx.data(), n_);
    customOrder_ = true;
}
