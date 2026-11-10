// Display scenes. Each one is a SimParams preset, a render style, a camera
// framing and a function that moves the attractors over time.
#pragma once
#include <vector>

#include "sim/particles.h"

enum class SceneId { Fountain, Galaxy, Smoke, Swarm };

struct RenderStyle {
    float3 colorYoung;
    float3 colorOld;
    float3 background;
    float alpha;      // per-particle opacity at 1M particles; scaled by count
    float pointSize;  // world units
    bool additive;    // additive blending does not need sorting
};

struct Scene {
    SceneId id;
    const char* name;
    SimParams params;
    RenderStyle style;
    int numAttractors;
    float3 cameraTarget;
    float cameraDistance;
    float cameraYaw, cameraPitch;
    float boundsRadius;  // around cameraTarget; bounds the depth range of 16-bit keys
};

Scene makeScene(SceneId id);
const char* sceneName(SceneId id);
bool parseScene(const char* name, SceneId* out);
const std::vector<SceneId>& allScenes();

// Fills `out` with the scene's attractors at `time`. `count` < 0 keeps the
// scene default; otherwise generates that many (used by benchmarks).
void sceneAttractors(const Scene& scene, float time, int count, std::vector<float4>& out);

// Sets per-frame fields (time, seed) for frame number `frame`.
void advanceFrame(SimParams& P, int frame);
