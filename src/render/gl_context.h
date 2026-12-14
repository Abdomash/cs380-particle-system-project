#pragma once
#include <glad/gl.h>
// glad must come before GLFW so GLFW does not pull in the system GL header.
#include <GLFW/glfw3.h>

// Creates an OpenGL 4.6 core window and loads GL functions. Exits on failure.
// vsync is off so frame timings measure the work, not the display rate.
GLFWwindow* createGlWindow(int width, int height, const char* title, bool visible);
void destroyGlWindow(GLFWwindow* window);

// Prints the message and exits. A double-clicked program on Windows also
// shows it in a message box, so it does not just vanish.
[[noreturn]] void fatalError(const char* message);
