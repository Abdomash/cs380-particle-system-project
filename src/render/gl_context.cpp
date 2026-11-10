#include "render/gl_context.h"

#include <cstdio>
#include <cstdlib>

static void glfwErrorCallback(int code, const char* msg) { std::fprintf(stderr, "GLFW error %d: %s\n", code, msg); }

GLFWwindow* createGlWindow(int width, int height, const char* title, bool visible) {
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        std::exit(1);
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "Could not create an OpenGL 4.6 window\n");
        std::exit(1);
    }
    glfwMakeContextCurrent(window);
    if (!gladLoadGL(glfwGetProcAddress)) {
        std::fprintf(stderr, "gladLoadGL failed\n");
        std::exit(1);
    }
    glfwSwapInterval(0);
    return window;
}

void destroyGlWindow(GLFWwindow* window) {
    glfwDestroyWindow(window);
    glfwTerminate();
}
