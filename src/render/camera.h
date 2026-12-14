// Orbit camera around a target point.
#pragma once
#include <glm/glm.hpp>

#include "sim/scenes.h"
#include "sort/keys.h"

struct Camera {
    glm::vec3 target{0.f};
    float distance = 10.f;
    float yaw = 0.f;    // radians around +y
    float pitch = 0.3f; // radians above the horizon
    float fovY = glm::radians(45.f);
    float aspect = 16.f / 9.f;

    glm::vec3 position() const;
    glm::vec3 forward() const;  // unit vector from the eye toward the target
    glm::mat4 view() const;
    glm::mat4 projection() const;
    // Depth-key parameters; boundsRadius limits the 16-bit depth range.
    KeyParams keyParams(int bits, float boundsRadius) const;
    // Moves the target in the view plane by (dx, dy), in units of the distance.
    void pan(float dx, float dy);
};

// The scene's preset framing.
Camera sceneCamera(const Scene& s, float aspect = 16.f / 9.f);
