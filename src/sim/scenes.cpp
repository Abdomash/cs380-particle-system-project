#include "sim/scenes.h"

#include <cmath>
#include <cstring>

const std::vector<SceneId>& allScenes() {
    static const std::vector<SceneId> v = {SceneId::Fountain, SceneId::Galaxy, SceneId::Smoke, SceneId::Swarm};
    return v;
}

const char* sceneName(SceneId id) {
    switch (id) {
        case SceneId::Fountain: return "fountain";
        case SceneId::Galaxy: return "galaxy";
        case SceneId::Smoke: return "smoke";
        case SceneId::Swarm: return "swarm";
    }
    return "?";
}

bool parseScene(const char* name, SceneId* out) {
    for (SceneId id : allScenes())
        if (std::strcmp(name, sceneName(id)) == 0) {
            *out = id;
            return true;
        }
    return false;
}

Scene makeScene(SceneId id) {
    Scene s{};
    s.id = id;
    s.name = sceneName(id);
    SimParams& P = s.params;
    EmitterParams& E = P.emitter;
    switch (id) {
        case SceneId::Fountain:
            E.shape = EmitterShape::Point;
            E.direction = make_float3(0, 1, 0);
            E.speed = 7.5f;
            E.spread = 0.16f;
            E.lifeMin = 2.5f;
            E.lifeMax = 3.5f;
            P.gravity = make_float3(0, -9.8f, 0);
            P.drag = 0.05f;
            P.floorEnabled = 1;
            P.floorY = 0.f;
            P.bounce = 0.35f;
            s.style = {{0.55f, 0.85f, 1.0f}, {0.05f, 0.2f, 0.7f}, {0.02f, 0.02f, 0.04f}, 0.22f, 0.05f, false};
            s.numAttractors = 0;
            s.cameraTarget = make_float3(0, 2.2f, 0);
            s.cameraDistance = 12.f;
            s.cameraYaw = 0.6f;
            s.cameraPitch = 0.25f;
            s.boundsRadius = 6.f;
            break;
        case SceneId::Galaxy:
            E.shape = EmitterShape::Disc;
            E.radius = 6.f;
            E.direction = make_float3(0, 1, 0);
            E.speed = 0.f;
            E.spread = 0.f;
            E.orbitSpeed = 0.32f;
            E.lifeMin = 8.f;
            E.lifeMax = 14.f;
            P.gravity = make_float3(0, 0, 0);
            P.drag = 0.08f;
            P.swirl = 0.06f;
            P.attractorSoftening = 0.5f;
            s.style = {{0.75f, 0.85f, 1.0f}, {1.0f, 0.35f, 0.1f}, {0.01f, 0.0f, 0.03f}, 0.3f, 0.05f, false};
            s.numAttractors = 3;
            s.cameraTarget = make_float3(0, 0, 0);
            s.cameraDistance = 17.f;
            s.cameraYaw = 0.3f;
            s.cameraPitch = 0.55f;
            s.boundsRadius = 9.f;
            break;
        case SceneId::Smoke:
            E.shape = EmitterShape::Disc;
            E.radius = 0.6f;
            E.direction = make_float3(0, 1, 0);
            E.speed = 1.4f;
            E.spread = 0.35f;
            E.lifeMin = 4.f;
            E.lifeMax = 6.f;
            P.gravity = make_float3(0, 0.25f, 0);
            P.drag = 0.5f;
            P.turbulence = 0.5f;
            P.turbulenceFreq = 1.6f;
            s.style = {{1.0f, 0.6f, 0.25f}, {0.72f, 0.74f, 0.78f}, {0.04f, 0.045f, 0.06f}, 0.08f, 0.16f, false};
            s.numAttractors = 0;
            s.cameraTarget = make_float3(0, 4.5f, 0);
            s.cameraDistance = 16.f;
            s.cameraYaw = 0.2f;
            s.cameraPitch = 0.1f;
            s.boundsRadius = 8.f;
            break;
        case SceneId::Swarm:
            E.shape = EmitterShape::Sphere;
            E.radius = 4.f;
            E.direction = make_float3(0, 1, 0);
            E.speed = 0.5f;
            E.spread = 1.f;
            E.lifeMin = 4.f;
            E.lifeMax = 7.f;
            P.gravity = make_float3(0, 0, 0);
            P.drag = 0.9f;
            P.attractorSoftening = 0.3f;
            s.style = {{0.2f, 1.0f, 0.85f}, {1.0f, 0.2f, 0.6f}, {0.03f, 0.03f, 0.05f}, 0.3f, 0.05f, false};
            s.numAttractors = 16;
            s.cameraTarget = make_float3(0, 0, 0);
            s.cameraDistance = 16.f;
            s.cameraYaw = 0.8f;
            s.cameraPitch = 0.3f;
            s.boundsRadius = 9.f;
            break;
    }
    return s;
}

void sceneAttractors(const Scene& scene, float t, int count, std::vector<float4>& out) {
    const int n = count < 0 ? scene.numAttractors : (count > kMaxAttractors ? kMaxAttractors : count);
    out.resize(n);
    for (int k = 0; k < n; ++k) {
        float fk = (float)k;
        if (scene.id == SceneId::Galaxy && count < 0) {
            // Heavy core plus two satellites on tilted orbits.
            if (k == 0) out[k] = make_float4(0, 0, 0, 22.f);
            else {
                float a = 0.25f * t * (k == 1 ? 1.f : -0.7f) + fk * 2.1f;
                float r = 4.5f + fk;
                out[k] = make_float4(r * std::cos(a), 0.6f * std::sin(a * 1.3f), r * std::sin(a), 4.f);
            }
        } else {
            // Lissajous orbits; alternating sign gives attract/repel pairs.
            float r = 3.5f + 1.5f * std::sin(fk * 1.7f);
            float a = 0.35f * t + fk * 2.399963f;  // golden angle spacing
            float strength = (k % 4 == 3 ? -2.f : 4.f) * 16.f / (n > 16 ? (float)n : 16.f);
            out[k] = make_float4(r * std::cos(a), 2.5f * std::sin(0.8f * t + fk), r * std::sin(1.3f * a), strength);
        }
    }
}

void advanceFrame(SimParams& P, int frame) {
    P.time = frame * P.dt;
    P.seed = (uint32_t)frame;
}
