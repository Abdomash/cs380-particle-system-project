// Particle update variants, one per step of the simulation ladder:
//
//   Cpu            single-threaded reference
//   AoS            one thread per particle, array of structs with scalar fields,
//                  attractors read from global memory
//   SoA            structure of arrays with float4 (16-byte) loads
//   SoAConst       attractors in __constant__ memory (broadcast cache)
//   SoAShared      attractors staged once per block into shared memory
//   SoASharedFast  + hardware rsqrtf instead of 1/sqrtf
#pragma once
#include <vector>

#include "sim/particles.h"
#include "sort/keys.h"

enum class SimVariant { Cpu, AoS, SoA, SoAConst, SoAShared, SoASharedFast };

const char* simVariantName(SimVariant v);
const std::vector<SimVariant>& allSimVariants();

void simStepCpu(float4* pos, float4* vel, int n, const SimParams& P, const float4* attractors);
void simStepAoS(ParticleAoS* d_particles, int n, const SimParams& P, const float4* d_attractors, cudaStream_t s = 0);
// variant must be one of the SoA variants. SoAConst needs uploadConstAttractors first.
void simStepSoA(SimVariant variant, float4* d_pos, float4* d_vel, int n, const SimParams& P,
                const float4* d_attractors, cudaStream_t s = 0);
void uploadConstAttractors(const float4* hostAttractors, int count);

// Pipeline step: the fastest update with the depth-key kernel fused in, so
// positions are not read back from memory a second time.
void simStepFusedKeys(float4* d_pos, float4* d_vel, int n, const SimParams& P, const float4* d_attractors,
                      const KeyParams& kp, uint32_t* d_keys, uint32_t* d_idx, cudaStream_t s = 0);
