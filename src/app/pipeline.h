// The per-frame particle pipeline: simulate -> depth keys -> sort -> draw.
//
// Modes are the end-to-end optimization ladder ("pipeline" experiment):
//   Cpu           simulate, compute keys and sort on the CPU; upload every frame
//   GpuRoundTrip  CUDA does the work, then copies state to the host and OpenGL
//                 uploads it again (what you get without interop)
//   GpuInterop    CUDA writes the OpenGL buffers directly (cudaGraphicsGLRegisterBuffer)
// On top of GpuInterop: fusedKeys (keys written by the sim kernel) and
// keyBits = 16 (half the radix passes).
#pragma once
#include <cstdint>
#include <vector>

#include "render/renderer.h"
#include "sim/scenes.h"
#include "sim/sim.h"
#include "sort/sort.h"

enum class PipelineMode { Cpu, GpuRoundTrip, GpuInterop };
const char* pipelineModeName(PipelineMode m);

struct PipelineConfig {
    PipelineMode mode = PipelineMode::GpuInterop;
    bool sortEnabled = true;
    SortAlgo sortAlgo = SortAlgo::RadixBlockCoarse;  // GPU modes; CpuStdSort = download, sort, upload
    bool fusedKeys = true;
    int keyBits = 32;
    int radixBits = 8;  // digit width of radix_block_coarse (fastest in the radix_bits experiment)
};

// Milliseconds spent in each stage of the last update()/draw().
struct StageTimes {
    double sim = 0, keys = 0, sort = 0, transfer = 0, draw = 0;
};

class Pipeline {
public:
    explicit Pipeline(Renderer& renderer);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Restarts the scene with n particles. numAttractors < 0 uses the scene default.
    void reset(SceneId scene, int n, const PipelineConfig& cfg, int numAttractors = -1);
    void setConfig(const PipelineConfig& cfg);  // restarts the scene if the mode changes
    const PipelineConfig& config() const { return cfg_; }

    void update(const Camera& cam);  // advances one frame (fixed dt)
    void draw(const Camera& cam, float alphaScale = 1.f, float sizeScale = 1.f);
    // Waits for the GPU and returns the stage times of the last frame.
    const StageTimes& times();

    int size() const { return n_; }
    int frame() const { return frame_; }
    const Scene& scene() const { return scene_; }

    // For tests: current positions, sorted keys and draw order (after update).
    void downloadState(std::vector<float4>& pos, std::vector<uint32_t>& keys, std::vector<uint32_t>& idx);
    // Replaces the draw order in the index buffer.
    void overrideOrder(const std::vector<uint32_t>& idx);

private:
    void releaseGpu();
    void mapInterop(float4** pos, float4** vel, uint32_t** idx);
    void unmapInterop();
    void sortKeys(uint32_t* keys, uint32_t* idx);

    Renderer& renderer_;
    PipelineConfig cfg_;
    Scene scene_{};
    int n_ = 0, frame_ = 0, attractorCount_ = -1;
    std::vector<float4> attractors_;

    // CPU mode / staging for the round trip.
    ParticlesHost host_;
    std::vector<uint32_t> hostKeys_, hostIdx_;
    float4 *pinnedPos_ = nullptr, *pinnedVel_ = nullptr;
    uint32_t* pinnedIdx_ = nullptr;

    // GPU state. In interop mode pos/vel/idx come from the mapped GL buffers.
    DeviceBuffer<float4> dPos_, dVel_, dAttr_;
    DeviceBuffer<uint32_t> dKeys_, dIdx_;
    Sorter sorter_;
    struct cudaGraphicsResource* resources_[3] = {};
    cudaEvent_t ev_[4] = {};
    StageTimes times_;
    double hostTransferMs_ = 0, hostSortMs_ = 0;
    bool eventsPending_ = false;
};
