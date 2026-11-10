cmake_minimum_required(VERSION 3.24)
# Must be set before project(): enabling CUDA otherwise caches the compiler's
# default (sm_75), and kernels would be JIT-compiled from old PTX.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "GPU architectures to compile for")
endif()
project(cs380_particles LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(OpenGL REQUIRED)

# ---------------------------------------------------------------- dependencies
include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(glm
    URL https://github.com/g-truc/glm/archive/refs/tags/1.0.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(imgui
    URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.9b.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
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
add_library(particles_core STATIC
    src/scan/scan.cu
    src/sort/keys.cu
    src/sort/sort_cpu.cpp
    src/sort/bitonic.cu
    src/sort/radix_split.cu
    src/sort/radix_block.cu
    src/sort/sort_cub.cu
    src/sort/sorter.cu
    src/sim/scenes.cpp
    src/sim/sim_cpu.cpp
    src/sim/sim_kernels.cu
    src/render/gl_context.cpp
    src/render/renderer.cpp
    src/render/camera.cpp
    src/app/pipeline.cu
    src/common/image_io.cpp
    src/common/system_info.cpp)
target_include_directories(particles_core PUBLIC src)
target_link_libraries(particles_core PUBLIC CUDA::cudart glad glfw glm::glm OpenGL::GL)
target_compile_definitions(particles_core PUBLIC
    PARTICLES_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    PARTICLES_CUDA_VERSION="${CMAKE_CUDA_COMPILER_VERSION}"
    PARTICLES_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    GLM_ENABLE_EXPERIMENTAL)
target_compile_options(particles_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr
        -diag-suppress=20012>)  # glm: __device__ on defaulted constructors
if(MSVC)
    target_compile_options(particles_core PUBLIC
        $<$<COMPILE_LANGUAGE:CXX>:/W3 /Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    target_compile_definitions(particles_core PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

# ---------------------------------------------------------------- executables
add_executable(particles src/app/main.cpp src/app/selftest.cpp)
target_link_libraries(particles PRIVATE particles_core imgui)

add_executable(particles_bench src/bench/bench_main.cpp src/bench/results.cpp)
target_link_libraries(particles_bench PRIVATE particles_core)

add_executable(particles_tests tests/test_main.cpp)
target_link_libraries(particles_tests PRIVATE particles_core)

set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT particles)

enable_testing()
add_test(NAME unit COMMAND particles_tests)
add_test(NAME e2e COMMAND particles --selftest --hidden)
