#include "render/camera.h"

#include <cmath>
#include <glm/gtc/matrix_transform.hpp>

glm::vec3 Camera::position() const {
    glm::vec3 dir(std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw));
    return target + distance * dir;
}

glm::vec3 Camera::forward() const { return glm::normalize(target - position()); }

glm::mat4 Camera::view() const { return glm::lookAt(position(), target, glm::vec3(0, 1, 0)); }

glm::mat4 Camera::projection() const { return glm::perspective(fovY, aspect, 0.05f, 500.f); }

KeyParams Camera::keyParams(int bits, float boundsRadius) const {
    glm::vec3 p = position(), f = forward();
    KeyParams kp;
    kp.camPos = make_float3(p.x, p.y, p.z);
    kp.camForward = make_float3(f.x, f.y, f.z);
    kp.nearDepth = distance - boundsRadius;
    kp.farDepth = distance + boundsRadius;
    kp.bits = bits;
    return kp;
}

void Camera::pan(float dx, float dy) {
    glm::vec3 f = forward();
    glm::vec3 right = glm::normalize(glm::cross(f, glm::vec3(0, 1, 0)));
    glm::vec3 up = glm::cross(right, f);
    target += distance * (dx * right + dy * up);
}

Camera sceneCamera(const Scene& s, float aspect) {
    Camera c;
    c.target = glm::vec3(s.cameraTarget.x, s.cameraTarget.y, s.cameraTarget.z);
    c.distance = s.cameraDistance;
    c.yaw = s.cameraYaw;
    c.pitch = s.cameraPitch;
    c.aspect = aspect;
    return c;
}
