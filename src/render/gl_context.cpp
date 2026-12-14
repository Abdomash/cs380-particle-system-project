#include "render/gl_context.h"

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

void fatalError(const char* message) {
    std::fprintf(stderr, "%s\n", message);
#ifdef _WIN32
    // Only when the console belongs to this process alone, i.e. the program
    // was double-clicked. Run from a terminal, the printed message is enough.
    DWORD pids[2];
    if (GetConsoleProcessList(pids, 2) <= 1) MessageBoxA(nullptr, message, "CS380 particles", MB_OK | MB_ICONERROR);
#endif
    std::exit(1);
}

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
