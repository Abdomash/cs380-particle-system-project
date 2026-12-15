#include "render/gl_context.h"

#include <cstdio>

#include "common/platform.h"

#ifdef _WIN32
// Laptops with two GPUs: ask the NVIDIA and AMD drivers for the discrete GPU.
// OpenGL would otherwise run on the integrated one, where CUDA cannot reach it.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

static void glfwErrorCallback(int code, const char* msg) { std::fprintf(stderr, "GLFW error %d: %s\n", code, msg); }

GLFWwindow* createGlWindow(int width, int height, const char* title, bool visible) {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) fatalError("Could not initialise GLFW.");
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!window) fatalError("Could not create an OpenGL 4.6 window. Update the graphics driver.");
    glfwMakeContextCurrent(window);
    if (!gladLoadGL(glfwGetProcAddress)) fatalError("Could not load the OpenGL functions.");
    glfwSwapInterval(0);
    return window;
}

void destroyGlWindow(GLFWwindow* window) {
    glfwDestroyWindow(window);
    glfwTerminate();
}
