// Particle state, simulation parameters and the per-particle update shared by
// the CPU reference and every CUDA variant.
//
// The pool has a fixed size. A particle whose age passes its lifetime is
// respawned in place, so the live count is constant and there is no free list.
// Respawn randomness comes from a hash of (index, frame seed), so the CPU and
// GPU produce the same particles.
#pragma once
#include <cstdint>
#include <vector>

#include "common/vec_math.h"

constexpr int kMaxAttractors = 1024;

enum class EmitterShape : int { Point, Sphere, Disc };

struct EmitterParams {
    EmitterShape shape = EmitterShape::Point;
    float3 center{0, 0, 0};
    float radius = 0.f;      // sphere / disc radius
    float3 direction{0, 1, 0};
    float speed = 1.f;       // along direction
    float spread = 0.f;      // random velocity, as a fraction of speed
    float orbitSpeed = 0.f;  // disc: tangential velocity around +y
    float lifeMin = 1.f, lifeMax = 2.f;
};

struct SimParams {
    float dt = 1.f / 60.f;
    float time = 0.f;
    uint32_t seed = 0;  // changes every frame
    float3 gravity{0, -9.8f, 0};
    float drag = 0.f;
    float swirl = 0.f;       // acceleration around the +y axis
    float turbulence = 0.f;  // amplitude of the sin/cos force field
    float turbulenceFreq = 1.f;
    int floorEnabled = 0;
    float floorY = 0.f;
    float bounce = 0.5f;
    float attractorSoftening = 0.1f;
    int numAttractors = 0;
    EmitterParams emitter;
};

// Naive layout used only by the "aos" step of the simulation ladder: one
// 64-byte struct per particle holding everything a particle has, including
// render attributes the update never touches. The fields it does touch are
// spread over both 32-byte halves, so every update moves the whole struct
// through memory to use half of it. SoA keeps only the needed arrays.
struct ParticleAoS {
    float px, py, pz;
    float r, g, b, a;  // render attributes: not used by the update
    float vx, vy, vz;
    float size;        // render attribute
    float age, life;
    float rotation;    // render attribute
    float pad[2];
};
static_assert(sizeof(ParticleAoS) == 64, "ParticleAoS should be 64 bytes");

// Host copy of the structure-of-arrays state: pos = (xyz, age),
// vel = (xyz, lifetime). The GPU and the renderer use the same two arrays.
struct ParticlesHost {
    std::vector<float4> pos;
    std::vector<float4> vel;
    int size() const { return (int)pos.size(); }
};

HD float3 randomUnit(uint32_t& s) {
    float z = 2.f * rand01(s) - 1.f;
    float phi = 6.2831853f * rand01(s);
    float r = sqrtf(fmaxf(0.f, 1.f - z * z));
    return make_float3(r * cosf(phi), r * sinf(phi), z);
}

HD void respawn(uint32_t i, const SimParams& P, float3& p, float3& v, float& age, float& life) {
    uint32_t s = hash32(i * 0x9E3779B9u ^ hash32(P.seed + 0x632BE5ABu));
    const EmitterParams& E = P.emitter;
    p = E.center;
    if (E.shape == EmitterShape::Sphere) {
        // Separate statements: argument evaluation order differs between
        // MSVC and nvcc, and both calls advance the random state.
        float3 dir = randomUnit(s);
        float r = E.radius * cbrtf(rand01(s));
        p += dir * r;
    } else if (E.shape == EmitterShape::Disc) {
        float r = E.radius * sqrtf(rand01(s));
        float a = 6.2831853f * rand01(s);
        p += make_float3(r * cosf(a), 0.05f * E.radius * (rand01(s) - 0.5f), r * sinf(a));
    }
    v = E.direction * E.speed + randomUnit(s) * (E.spread * E.speed);
    if (E.orbitSpeed != 0.f) {
        float3 rel = p - E.center;
        v += cross(make_float3(0, 1, 0), rel) * E.orbitSpeed;
    }
    age = 0.f;
    life = E.lifeMin + (E.lifeMax - E.lifeMin) * rand01(s);
}

// One explicit Euler step. Fetch(k) returns attractor k as (xyz, strength);
// it is where the GPU variants differ (global, constant or shared memory).
template <bool FastMath, class Fetch>
HD void updateParticle(uint32_t i, const SimParams& P, Fetch fetch, float3& p, float3& v, float& age, float& life) {
    if (age >= life) {
        respawn(i, P, p, v, age, life);
        return;
    }
    float3 a = P.gravity;
    for (int k = 0; k < P.numAttractors; ++k) {
        float4 A = fetch(k);
        float3 d = make_float3(A.x - p.x, A.y - p.y, A.z - p.z);
        float inv = invSqrt<FastMath>(dot(d, d) + P.attractorSoftening);
        a += d * (A.w * inv * inv * inv);
    }
    if (P.swirl != 0.f) a += make_float3(-p.z, 0.f, p.x) * P.swirl;
    if (P.turbulence != 0.f) {
        float f = P.turbulenceFreq, t = P.time;
        a += make_float3(sinf(p.y * f + 1.3f * t) + cosf(p.z * 1.7f * f + t),
                         sinf(p.z * f + 0.7f * t) + cosf(p.x * 1.3f * f - t),
                         sinf(p.x * f - 1.1f * t) + cosf(p.y * 1.9f * f + 0.5f * t)) *
             P.turbulence;
    }
    v += a * P.dt;
    v = v * (1.f / (1.f + P.drag * P.dt));
    p += v * P.dt;
    age += P.dt;
    if (P.floorEnabled && p.y < P.floorY) {
        p.y = P.floorY;
        v.y = -v.y * P.bounce;
    }
}

// Fresh pool with ages spread over the lifetime so emission looks continuous.
ParticlesHost initParticles(int n, const SimParams& P);

std::vector<ParticleAoS> toAoS(const ParticlesHost& h);
ParticlesHost fromAoS(const std::vector<ParticleAoS>& a);
