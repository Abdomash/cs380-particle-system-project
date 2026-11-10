#include "render/renderer.h"

#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

const char* kVertexShader = R"(#version 460 core
layout(location = 0) in vec4 inPos;  // xyz, age
layout(location = 1) in vec4 inVel;  // xyz, lifetime
uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;
uniform float uViewportHeight;
uniform vec3 uColorYoung;
uniform vec3 uColorOld;
uniform float uAlpha;
out vec4 vColor;
void main() {
    vec4 viewPos = uView * vec4(inPos.xyz, 1.0);
    gl_Position = uProj * viewPos;
    float t = clamp(inPos.w / max(inVel.w, 1e-3), 0.0, 1.0);
    float fade = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.75, 1.0, t));
    vColor = vec4(mix(uColorYoung, uColorOld, t), uAlpha * fade);
    gl_PointSize = max(1.0, uPointSize * uProj[1][1] * 0.5 * uViewportHeight / max(-viewPos.z, 0.01));
}
)";

const char* kFragmentShader = R"(#version 460 core
in vec4 vColor;
out vec4 fragColor;
void main() {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    // Darker rims make the front-to-back order visible where sprites overlap.
    vec3 color = vColor.rgb * (0.45 + 0.55 * (1.0 - r2));
    fragColor = vec4(color, vColor.a * (1.0 - r2 * r2));
}
)";

GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(s, sizeof log, nullptr, log);
        std::fprintf(stderr, "shader compile error:\n%s\n", log);
        std::exit(1);
    }
    return s;
}

GLuint link(const char* vs, const char* fs) {
    GLuint v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(p, sizeof log, nullptr, log);
        std::fprintf(stderr, "program link error:\n%s\n", log);
        std::exit(1);
    }
    glDeleteShader(v);
    glDeleteShader(f);
    return p;
}

}  // namespace

float countAlphaScale(int n) { return n > 0 ? std::fmin(1.f, std::sqrt(1.0e6f / (float)n)) : 1.f; }

Renderer::~Renderer() {
    if (!program_) return;
    glDeleteProgram(program_);
    glDeleteVertexArrays(1, &vao_);
    GLuint bufs[] = {posVbo_, velVbo_, indexEbo_};
    glDeleteBuffers(3, bufs);
    glDeleteFramebuffers(1, &fbo_);
    glDeleteTextures(1, &colorTex_);
    glDeleteQueries(1, &query_);
}

void Renderer::init(int width, int height) {
    program_ = link(kVertexShader, kFragmentShader);
    glGenVertexArrays(1, &vao_);
    glGenQueries(1, &query_);
    glGenFramebuffers(1, &fbo_);
    resizeTarget(width, height);
}

void Renderer::resizeTarget(int width, int height) {
    if (width == width_ && height == height_) return;
    width_ = width;
    height_ = height;
    if (colorTex_) glDeleteTextures(1, &colorTex_);
    glGenTextures(1, &colorTex_);
    glBindTexture(GL_TEXTURE_2D, colorTex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, width, height);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTex_, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "framebuffer incomplete\n");
        std::exit(1);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::allocateParticles(int n) {
    GLuint bufs[] = {posVbo_, velVbo_, indexEbo_};
    if (posVbo_) glDeleteBuffers(3, bufs);
    glGenBuffers(1, &posVbo_);
    glGenBuffers(1, &velVbo_);
    glGenBuffers(1, &indexEbo_);
    capacity_ = n;
    const GLsizeiptr bytes = (GLsizeiptr)n * 16;
    glBindVertexArray(vao_);
    glBindBuffer(GL_ARRAY_BUFFER, posVbo_);
    glBufferData(GL_ARRAY_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 16, nullptr);
    glBindBuffer(GL_ARRAY_BUFFER, velVbo_);
    glBufferData(GL_ARRAY_BUFFER, bytes, nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 16, nullptr);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexEbo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)n * 4, nullptr, GL_DYNAMIC_DRAW);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
}

void Renderer::upload(const float4* pos, const float4* vel, const uint32_t* idx, int n) {
    if (pos) glNamedBufferSubData(posVbo_, 0, (GLsizeiptr)n * 16, pos);
    if (vel) glNamedBufferSubData(velVbo_, 0, (GLsizeiptr)n * 16, vel);
    if (idx) glNamedBufferSubData(indexEbo_, 0, (GLsizeiptr)n * 4, idx);
}

void Renderer::draw(int n, bool sorted, const Camera& cam, const RenderStyle& style, float alphaScale,
                    float sizeScale) {
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glViewport(0, 0, width_, height_);
    glClearColor(style.background.x, style.background.y, style.background.z, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    if (style.additive) glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE, GL_ONE, GL_ONE);
    else glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_PROGRAM_POINT_SIZE);

    glUseProgram(program_);
    glUniformMatrix4fv(glGetUniformLocation(program_, "uView"), 1, GL_FALSE, glm::value_ptr(cam.view()));
    glUniformMatrix4fv(glGetUniformLocation(program_, "uProj"), 1, GL_FALSE, glm::value_ptr(cam.projection()));
    glUniform1f(glGetUniformLocation(program_, "uPointSize"), style.pointSize * sizeScale);
    glUniform1f(glGetUniformLocation(program_, "uViewportHeight"), (float)height_);
    glUniform3f(glGetUniformLocation(program_, "uColorYoung"), style.colorYoung.x, style.colorYoung.y,
                style.colorYoung.z);
    glUniform3f(glGetUniformLocation(program_, "uColorOld"), style.colorOld.x, style.colorOld.y, style.colorOld.z);
    glUniform1f(glGetUniformLocation(program_, "uAlpha"), std::fmin(1.f, style.alpha * alphaScale));

    glBeginQuery(GL_TIME_ELAPSED, query_);
    glBindVertexArray(vao_);
    if (sorted) glDrawElements(GL_POINTS, n, GL_UNSIGNED_INT, nullptr);
    else glDrawArrays(GL_POINTS, 0, n);
    glBindVertexArray(0);
    glEndQuery(GL_TIME_ELAPSED);
    queryPending_ = true;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

double Renderer::lastDrawMs() {
    if (!queryPending_) return 0.0;
    GLuint64 ns = 0;
    glGetQueryObjectui64v(query_, GL_QUERY_RESULT, &ns);
    queryPending_ = false;
    return ns * 1e-6;
}

void Renderer::blitToScreen(int windowWidth, int windowHeight) {
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo_);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, width_, height_, 0, 0, windowWidth, windowHeight, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::readPixels(std::vector<uint8_t>& rgba) const {
    rgba.resize((size_t)width_ * height_ * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo_);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width_, height_, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
}
