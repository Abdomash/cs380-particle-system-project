cmake_minimum_required(VERSION 3.24)

# Compile for the GPU in this machine. Must come before project(), which
# would otherwise cache an old default architecture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(CS380_ParticleSystem LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)

# ---------------------------------------------------------------- dependencies
include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip)
FetchContent_Declare(glm URL https://github.com/g-truc/glm/archive/refs/tags/1.0.1.tar.gz)
FetchContent_Declare(imgui URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.9b.tar.gz)
FetchContent_MakeAvailable(glfw glm imgui)

add_library(glad STATIC third_party/glad/src/gl.c)
target_include_directories(glad PUBLIC third_party/glad/include)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw)

# ---------------------------------------------------------------- core library
# Everything except the program entry points.
file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS
    src/common/* src/scan/* src/sort/* src/sim/* src/render/* src/app/pipeline.*)

add_library(particles_core STATIC ${CORE_SOURCES})
target_include_directories(particles_core PUBLIC src)
target_link_libraries(particles_core PUBLIC CUDA::cudart glad glfw glm::glm OpenGL::GL)
target_compile_definitions(particles_core PUBLIC PARTICLES_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_compile_options(particles_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo -diag-suppress=20012>)  # 20012: noise from glm headers
if(MSVC)  # CUB (CUDA 13+) requires the standard-conforming preprocessor
    target_compile_options(particles_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

# ---------------------------------------------------------------- UI layer
# Dear ImGui panels for the interactive viewer (src/ui). Only the viewer uses it.
file(GLOB UI_SOURCES CONFIGURE_DEPENDS src/ui/*)
add_library(particles_ui STATIC ${UI_SOURCES})
target_link_libraries(particles_ui PUBLIC particles_core imgui)
target_compile_definitions(particles_ui PRIVATE IMGUI_FONT_DIR="${imgui_SOURCE_DIR}/misc/fonts")

# ---------------------------------------------------------------- programs
add_executable(particles src/app/main.cpp src/app/selftest.cpp)
target_link_libraries(particles PRIVATE particles_core particles_ui)

add_executable(particles_bench src/bench/bench_main.cpp src/bench/results.h src/bench/results.cpp)
target_link_libraries(particles_bench PRIVATE particles_core)

add_executable(particles_tests tests/test_main.cpp)
target_link_libraries(particles_tests PRIVATE particles_core)

enable_testing()
add_test(NAME unit COMMAND particles_tests)
add_test(NAME e2e COMMAND particles --selftest --hidden)

# ---------------------------------------------------------------- Visual Studio layout
set_target_properties(particles particles_bench particles_tests PROPERTIES
    FOLDER "Apps" VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_target_properties(particles_core PROPERTIES FOLDER "Core")
set_target_properties(particles_ui PROPERTIES FOLDER "UI")
set_target_properties(glad imgui glfw glm update_mappings PROPERTIES FOLDER "Third Party")
source_group(TREE ${CMAKE_SOURCE_DIR}/src PREFIX "src" FILES ${CORE_SOURCES} ${UI_SOURCES})
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT particles)
