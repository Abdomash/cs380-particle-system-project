// Draws particles as soft point sprites into an offscreen framebuffer.
//
// The particle state lives in two vertex buffers, pos (xyz, age) and
// vel (xyz, lifetime), plus an element buffer with the draw order. In the
// interop pipeline CUDA writes these buffers directly.
//
// Two ways to composite overlapping sprites:
//   over  "over" blending in draw order; correct only when sorted back to front
//   OIT   weighted blended order-independent transparency (McGuire & Bavoil
//         2013): sprites add weighted colour into an accumulation target and
//         multiply (1 - alpha) into a revealage target, then one full-screen
//         pass resolves the average colour over the background. No sort needed.
#pragma once
#include <cstdint>
#include <vector>

#include "render/camera.h"
#include "render/gl_context.h"
#include "sim/scenes.h"

struct OitOptions {
    // Front-to-back weight ratio: a sprite at the near end of the scene's depth
    // range weighs this many times more than one at the far end. 1 = plain average.
    float weightRatio = 100.f;
    bool fp32 = false;  // accumulate in RGBA32F instead of RGBA16F
};

struct DrawOptions {
    bool indexed = false;  // draw in index-buffer order; otherwise in buffer order
    bool oit = false;
    OitOptions oitOptions;
    float nearDepth = 0.f, farDepth = 1.f;  // view-depth range of the scene, for the OIT weight
    float alphaScale = 1.f, sizeScale = 1.f;
};

class Renderer {
public:
    Renderer() = default;
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void init(int width, int height);
    void resizeTarget(int width, int height);
    void allocateParticles(int n);  // (re)creates the three buffers

    GLuint posBuffer() const { return posVbo_; }
    GLuint velBuffer() const { return velVbo_; }
    GLuint indexBuffer() const { return indexEbo_; }

    // glBufferSubData uploads; any pointer may be null to skip that buffer.
    void upload(const float4* pos, const float4* vel, const uint32_t* idx, int n);

    void draw(int n, const Camera& cam, const RenderStyle& style, const DrawOptions& opt);
    void blitToScreen(int windowWidth, int windowHeight);
    void readPixels(std::vector<uint8_t>& rgba) const;  // bottom-up rows, RGBA8

    // GPU time of the most recent draw (clears and OIT resolve included), from
    // a timer query. Waits for it.
    double lastDrawMs();
    int width() const { return width_; }
    int height() const { return height_; }

private:
    void createOitTargets(bool fp32);
    void releaseOitTargets();

    GLuint program_ = 0, oitProgram_ = 0, resolveProgram_ = 0;
    GLuint vao_ = 0, emptyVao_ = 0, posVbo_ = 0, velVbo_ = 0, indexEbo_ = 0;
    GLuint fbo_ = 0, colorTex_ = 0, query_ = 0;
    GLuint oitFbo_ = 0, accumTex_ = 0, revealTex_ = 0;
    bool oitFp32_ = false;
    bool queryPending_ = false;
    int width_ = 0, height_ = 0;
};

// Alpha that keeps total opacity roughly constant across particle counts.
float countAlphaScale(int n);
