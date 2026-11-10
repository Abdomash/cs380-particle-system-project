#include "sim/sim.h"

const char* simVariantName(SimVariant v) {
    switch (v) {
        case SimVariant::Cpu: return "cpu";
        case SimVariant::AoS: return "aos";
        case SimVariant::SoA: return "soa";
        case SimVariant::SoAConst: return "soa_const";
        case SimVariant::SoAShared: return "soa_shared";
        case SimVariant::SoASharedFast: return "soa_shared_fast";
    }
    return "?";
}

const std::vector<SimVariant>& allSimVariants() {
    static const std::vector<SimVariant> v = {SimVariant::Cpu,      SimVariant::AoS,       SimVariant::SoA,
                                              SimVariant::SoAConst, SimVariant::SoAShared, SimVariant::SoASharedFast};
    return v;
}

void simStepCpu(float4* pos, float4* vel, int n, const SimParams& P, const float4* attractors) {
    auto fetch = [attractors](int k) { return attractors[k]; };
    for (int i = 0; i < n; ++i) {
        float3 p = xyz(pos[i]), v = xyz(vel[i]);
        float age = pos[i].w, life = vel[i].w;
        updateParticle<false>((uint32_t)i, P, fetch, p, v, age, life);
        pos[i] = make_float4(p.x, p.y, p.z, age);
        vel[i] = make_float4(v.x, v.y, v.z, life);
    }
}

ParticlesHost initParticles(int n, const SimParams& P) {
    ParticlesHost h;
    h.pos.resize(n);
    h.vel.resize(n);
    for (int i = 0; i < n; ++i) {
        float3 p, v;
        float age, life;
        respawn((uint32_t)i, P, p, v, age, life);
        uint32_t s = hash32((uint32_t)i ^ 0xA511E9B3u);
        age = life * rand01(s);  // stagger so not every particle respawns at once
        h.pos[i] = make_float4(p.x, p.y, p.z, age);
        h.vel[i] = make_float4(v.x, v.y, v.z, life);
    }
    return h;
}

std::vector<ParticleAoS> toAoS(const ParticlesHost& h) {
    std::vector<ParticleAoS> a(h.size());
    for (int i = 0; i < h.size(); ++i)
        a[i] = {h.pos[i].x, h.pos[i].y, h.pos[i].z, 1.f, 1.f, 1.f, 1.f, h.vel[i].x, h.vel[i].y, h.vel[i].z,
                1.f, h.pos[i].w, h.vel[i].w, 0.f, {0.f, 0.f}};
    return a;
}

ParticlesHost fromAoS(const std::vector<ParticleAoS>& a) {
    ParticlesHost h;
    h.pos.resize(a.size());
    h.vel.resize(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        h.pos[i] = make_float4(a[i].px, a[i].py, a[i].pz, a[i].age);
        h.vel[i] = make_float4(a[i].vx, a[i].vy, a[i].vz, a[i].life);
    }
    return h;
}
