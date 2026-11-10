#include "common/cuda_utils.h"
#include "sim/sim.h"

namespace {

constexpr int kSimThreads = 256;
__constant__ float4 c_attractors[kMaxAttractors];

// ---------------------------------------------------------------- step: AoS
// Each field is a separate 4-byte load at a 64-byte stride: one warp-wide
// load instruction touches 32 different cache sectors, and the sectors carry
// render attributes the update does not need.
__global__ void simAoSKernel(ParticleAoS* ps, int n, SimParams P, const float4* attractors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    ParticleAoS& q = ps[i];
    float3 p = make_float3(q.px, q.py, q.pz), v = make_float3(q.vx, q.vy, q.vz);
    float age = q.age, life = q.life;
    updateParticle<false>(i, P, [attractors](int k) { return attractors[k]; }, p, v, age, life);
    q.px = p.x; q.py = p.y; q.pz = p.z;
    q.vx = v.x; q.vy = v.y; q.vz = v.z;
    q.age = age; q.life = life;
}

// ---------------------------------------------------------------- step: SoA, float4
__global__ void simSoAKernel(float4* __restrict__ pos, float4* __restrict__ vel, int n, SimParams P,
                             const float4* attractors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p4 = pos[i], v4 = vel[i];
    float3 p = xyz(p4), v = xyz(v4);
    float age = p4.w, life = v4.w;
    updateParticle<false>(i, P, [attractors](int k) { return attractors[k]; }, p, v, age, life);
    pos[i] = make_float4(p.x, p.y, p.z, age);
    vel[i] = make_float4(v.x, v.y, v.z, life);
}

// ---------------------------------------------------------------- step: constant memory
// All threads of a warp read the same attractor at the same time: the
// constant cache serves that as a single broadcast.
__global__ void simSoAConstKernel(float4* __restrict__ pos, float4* __restrict__ vel, int n, SimParams P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p4 = pos[i], v4 = vel[i];
    float3 p = xyz(p4), v = xyz(v4);
    float age = p4.w, life = v4.w;
    updateParticle<false>(i, P, [](int k) { return c_attractors[k]; }, p, v, age, life);
    pos[i] = make_float4(p.x, p.y, p.z, age);
    vel[i] = make_float4(v.x, v.y, v.z, life);
}

// ---------------------------------------------------------------- step: shared memory (+ fast math, + fused keys)
template <bool FastMath, bool WriteKeys>
__global__ void simSoASharedKernel(float4* __restrict__ pos, float4* __restrict__ vel, int n, SimParams P,
                                   const float4* __restrict__ attractors, KeyParams kp, uint32_t* keys,
                                   uint32_t* idx) {
    extern __shared__ float4 s_attr[];
    for (int k = threadIdx.x; k < P.numAttractors; k += blockDim.x) s_attr[k] = attractors[k];
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p4 = pos[i], v4 = vel[i];
    float3 p = xyz(p4), v = xyz(v4);
    float age = p4.w, life = v4.w;
    const float4* sa = s_attr;
    updateParticle<FastMath>(i, P, [sa](int k) { return sa[k]; }, p, v, age, life);
    pos[i] = make_float4(p.x, p.y, p.z, age);
    vel[i] = make_float4(v.x, v.y, v.z, life);
    if (WriteKeys) {
        keys[i] = depthKey(p, kp);
        idx[i] = i;
    }
}

}  // namespace

void uploadConstAttractors(const float4* hostAttractors, int count) {
    if (count > 0) CUDA_CHECK(cudaMemcpyToSymbol(c_attractors, hostAttractors, count * sizeof(float4)));
}

void simStepAoS(ParticleAoS* d_particles, int n, const SimParams& P, const float4* d_attractors, cudaStream_t s) {
    simAoSKernel<<<divUp(n, kSimThreads), kSimThreads, 0, s>>>(d_particles, n, P, d_attractors);
    CUDA_CHECK_LAST();
}

void simStepSoA(SimVariant variant, float4* pos, float4* vel, int n, const SimParams& P, const float4* d_attractors,
                cudaStream_t s) {
    const unsigned blocks = divUp(n, kSimThreads);
    const size_t smem = P.numAttractors * sizeof(float4);
    switch (variant) {
        case SimVariant::SoA:
            simSoAKernel<<<blocks, kSimThreads, 0, s>>>(pos, vel, n, P, d_attractors);
            break;
        case SimVariant::SoAConst:
            simSoAConstKernel<<<blocks, kSimThreads, 0, s>>>(pos, vel, n, P);
            break;
        case SimVariant::SoAShared:
            simSoASharedKernel<false, false><<<blocks, kSimThreads, smem, s>>>(pos, vel, n, P, d_attractors, {},
                                                                               nullptr, nullptr);
            break;
        case SimVariant::SoASharedFast:
            simSoASharedKernel<true, false><<<blocks, kSimThreads, smem, s>>>(pos, vel, n, P, d_attractors, {},
                                                                              nullptr, nullptr);
            break;
        default:
            std::fprintf(stderr, "simStepSoA: not an SoA variant\n");
            std::exit(1);
    }
    CUDA_CHECK_LAST();
}

void simStepFusedKeys(float4* pos, float4* vel, int n, const SimParams& P, const float4* d_attractors,
                      const KeyParams& kp, uint32_t* keys, uint32_t* idx, cudaStream_t s) {
    const size_t smem = P.numAttractors * sizeof(float4);
    simSoASharedKernel<true, true><<<divUp(n, kSimThreads), kSimThreads, smem, s>>>(pos, vel, n, P, d_attractors,
                                                                                    kp, keys, idx);
    CUDA_CHECK_LAST();
}
