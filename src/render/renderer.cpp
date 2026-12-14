#include "render/renderer.h"

#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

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
out float vDepth;  // view depth, for the OIT weight
void main() {
    vec4 viewPos = uView * vec4(inPos.xyz, 1.0);
    gl_Position = uProj * viewPos;
    vDepth = -viewPos.z;
    float t = clamp(inPos.w / max(inVel.w, 1e-3), 0.0, 1.0);
    float fade = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.75, 1.0, t));
    vColor = vec4(mix(uColorYoung, uColorOld, t), uAlpha * fade);
    gl_PointSize = max(1.0, uPointSize * uProj[1][1] * 0.5 * uViewportHeight / max(-viewPos.z, 0.01));
}
)";

// Shared by both sprite programs: a soft round sprite whose rim is slightly
// darker, so the front-to-back order stays visible where sprites overlap.
const char* kSpriteShading = R"(
vec4 spriteColor(vec4 c) {
    vec2 d = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (r2 > 1.0) discard;
    return vec4(c.rgb * (0.6 + 0.4 * (1.0 - r2)), c.a * (1.0 - r2 * r2));
}
)";

const char* kOverFragment = R"(
in vec4 vColor;
out vec4 fragColor;
void main() { fragColor = spriteColor(vColor); }
)";

// Weight w = R^-t falls from 1 at the near end of the scene to 1/R at the far
// end, so w <= 1 and the fp16 sums stay bounded by the layer count.
const char* kOitFragment = R"(
in vec4 vColor;
in float vDepth;
uniform float uNear, uFar, uWeightRatio;
layout(location = 0) out vec4 accum;
layout(location = 1) out float reveal;
void main() {
    vec4 c = spriteColor(vColor);
    float t = clamp((vDepth - uNear) / max(uFar - uNear, 1e-3), 0.0, 1.0);
    float w = pow(uWeightRatio, -t);
    accum = vec4(c.rgb * c.a, c.a) * w;
    reveal = c.a;
}
)";

const char* kResolveVertex = R"(#version 460 core
void main() {  // one triangle that covers the screen
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

// Average colour of the pixel's sprites, with coverage 1 - prod(1 - alpha),
// blended "over" the background.
const char* kResolveFragment = R"(#version 460 core
layout(binding = 0) uniform sampler2D uAccum;
layout(binding = 1) uniform sampler2D uReveal;
out vec4 fragColor;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    float revealage = texelFetch(uReveal, p, 0).r;
    if (revealage >= 1.0) discard;
    vec4 a = texelFetch(uAccum, p, 0);
    fragColor = vec4(a.rgb / max(a.a, 1e-5), 1.0 - revealage);
}
)";

GLuint compile(GLenum type, const std::string& src) {
    GLuint s = glCreateShader(type);
    const char* text = src.c_str();
    glShaderSource(s, 1, &text, nullptr);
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

GLuint link(const std::string& vs, const std::string& fs) {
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

std::string spriteFragment(const char* body) { return std::string("#version 460 core\n") + kSpriteShading + body; }

void setSpriteUniforms(GLuint p, const Camera& cam, const RenderStyle& style, const DrawOptions& opt, int height) {
    glUseProgram(p);
    glUniformMatrix4fv(glGetUniformLocation(p, "uView"), 1, GL_FALSE, glm::value_ptr(cam.view()));
    glUniformMatrix4fv(glGetUniformLocation(p, "uProj"), 1, GL_FALSE, glm::value_ptr(cam.projection()));
    glUniform1f(glGetUniformLocation(p, "uPointSize"), style.pointSize * opt.sizeScale);
    glUniform1f(glGetUniformLocation(p, "uViewportHeight"), (float)height);
    glUniform3f(glGetUniformLocation(p, "uColorYoung"), style.colorYoung.x, style.colorYoung.y, style.colorYoung.z);
    glUniform3f(glGetUniformLocation(p, "uColorOld"), style.colorOld.x, style.colorOld.y, style.colorOld.z);
    glUniform1f(glGetUniformLocation(p, "uAlpha"), std::fmin(1.f, style.alpha * opt.alphaScale));
}

}  // namespace

float countAlphaScale(int n) { return n > 0 ? std::fmin(1.f, std::sqrt(1.0e6f / (float)n)) : 1.f; }

Renderer::~Renderer() {
    if (!program_) return;
    glDeleteProgram(program_);
    glDeleteProgram(oitProgram_);
    glDeleteProgram(resolveProgram_);
    GLuint vaos[] = {vao_, emptyVao_};
    glDeleteVertexArrays(2, vaos);
    GLuint bufs[] = {posVbo_, velVbo_, indexEbo_};
    glDeleteBuffers(3, bufs);
    releaseOitTargets();
    glDeleteFramebuffers(1, &fbo_);
    glDeleteTextures(1, &colorTex_);
    glDeleteQueries(1, &query_);
}

void Renderer::init(int width, int height) {
    program_ = link(kVertexShader, spriteFragment(kOverFragment));
    oitProgram_ = link(kVertexShader, spriteFragment(kOitFragment));
    resolveProgram_ = link(kResolveVertex, kResolveFragment);
    glGenVertexArrays(1, &vao_);
    glGenVertexArrays(1, &emptyVao_);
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
    releaseOitTargets();  // recreated at the new size on the next OIT draw
}

void Renderer::createOitTargets(bool fp32) {
    releaseOitTargets();
    oitFp32_ = fp32;
    glGenTextures(1, &accumTex_);
    glBindTexture(GL_TEXTURE_2D, accumTex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, fp32 ? GL_RGBA32F : GL_RGBA16F, width_, height_);
    glGenTextures(1, &revealTex_);
    glBindTexture(GL_TEXTURE_2D, revealTex_);
    glTexStorage2D(GL_TEXTURE_2D, 1, fp32 ? GL_R32F : GL_R16F, width_, height_);
    glGenFramebuffers(1, &oitFbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, oitFbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, accumTex_, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, revealTex_, 0);
    const GLenum targets[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glDrawBuffers(2, targets);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "OIT framebuffer incomplete\n");
        std::exit(1);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::releaseOitTargets() {
    if (!oitFbo_) return;
    glDeleteFramebuffers(1, &oitFbo_);
    GLuint tex[] = {accumTex_, revealTex_};
    glDeleteTextures(2, tex);
    oitFbo_ = accumTex_ = revealTex_ = 0;
}

void Renderer::allocateParticles(int n) {
    GLuint bufs[] = {posVbo_, velVbo_, indexEbo_};
    if (posVbo_) glDeleteBuffers(3, bufs);
    glGenBuffers(1, &posVbo_);
    glGenBuffers(1, &velVbo_);
    glGenBuffers(1, &indexEbo_);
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

void Renderer::draw(int n, const Camera& cam, const RenderStyle& style, const DrawOptions& opt) {
    // Additive blending is order-independent already, so OIT only changes "over".
    const bool oit = opt.oit && !style.additive;
    glBeginQuery(GL_TIME_ELAPSED, query_);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
    glViewport(0, 0, width_, height_);
    glClearColor(style.background.x, style.background.y, style.background.z, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glEnable(GL_PROGRAM_POINT_SIZE);

    if (oit) {
        if (!oitFbo_ || oitFp32_ != opt.oitOptions.fp32) createOitTargets(opt.oitOptions.fp32);
        glBindFramebuffer(GL_FRAMEBUFFER, oitFbo_);
        const float zero[4] = {0, 0, 0, 0}, one[4] = {1, 1, 1, 1};
        glClearBufferfv(GL_COLOR, 0, zero);
        glClearBufferfv(GL_COLOR, 1, one);
        glBlendFunci(0, GL_ONE, GL_ONE);
        glBlendFunci(1, GL_ZERO, GL_ONE_MINUS_SRC_COLOR);
        setSpriteUniforms(oitProgram_, cam, style, opt, height_);
        glUniform1f(glGetUniformLocation(oitProgram_, "uNear"), opt.nearDepth);
        glUniform1f(glGetUniformLocation(oitProgram_, "uFar"), opt.farDepth);
        glUniform1f(glGetUniformLocation(oitProgram_, "uWeightRatio"), std::fmax(1.f, opt.oitOptions.weightRatio));
    } else {
        if (style.additive) glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE, GL_ONE, GL_ONE);
        else glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        setSpriteUniforms(program_, cam, style, opt, height_);
    }

    glBindVertexArray(vao_);
    if (opt.indexed) glDrawElements(GL_POINTS, n, GL_UNSIGNED_INT, nullptr);
    else glDrawArrays(GL_POINTS, 0, n);

    if (oit) {  // resolve over the background
        glBindFramebuffer(GL_FRAMEBUFFER, fbo_);
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glUseProgram(resolveProgram_);
        glBindTextureUnit(0, accumTex_);
        glBindTextureUnit(1, revealTex_);
        glBindVertexArray(emptyVao_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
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
