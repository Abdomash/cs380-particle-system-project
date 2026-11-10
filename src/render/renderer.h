// Draws particles as soft point sprites into an offscreen framebuffer.
//
// The particle state lives in two vertex buffers, pos (xyz, age) and
// vel (xyz, lifetime), plus an element buffer with the draw order. In the
// interop pipeline CUDA writes these buffers directly.
#pragma once
#include <cstdint>
#include <vector>

#include "render/camera.h"
#include "render/gl_context.h"
#include "sim/scenes.h"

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

    // sorted: draw in index-buffer order; otherwise in buffer order.
    void draw(int n, bool sorted, const Camera& cam, const RenderStyle& style, float alphaScale, float sizeScale);
    void blitToScreen(int windowWidth, int windowHeight);
    void readPixels(std::vector<uint8_t>& rgba) const;  // bottom-up rows, RGBA8

    // GPU time of the most recent draw, from a timer query. Waits for it.
    double lastDrawMs();
    int width() const { return width_; }
    int height() const { return height_; }

private:
    GLuint program_ = 0, vao_ = 0, posVbo_ = 0, velVbo_ = 0, indexEbo_ = 0;
    GLuint fbo_ = 0, colorTex_ = 0, query_ = 0;
    bool queryPending_ = false;
    int width_ = 0, height_ = 0, capacity_ = 0;
};

// Alpha that keeps total opacity roughly constant across particle counts.
float countAlphaScale(int n);
