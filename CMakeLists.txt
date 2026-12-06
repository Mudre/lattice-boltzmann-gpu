cmake_minimum_required(VERSION 3.24)

project(lattice-boltzmann-gpu
    VERSION 0.1.0
    DESCRIPTION "D2Q9 lattice Boltzmann solver for CPUs and GPUs"
    LANGUAGES CXX)

# --- C++ standard -------------------------------------------------------------
# Require real C++17 (no GNU extensions) so the code behaves the same
# with g++, clang++, nvcc and nvc++.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- Default build type -------------------------------------------------------
# Without a build type CMake compiles with no optimization at all, which would
# make every benchmark meaningless. Release uses "-O3 -DNDEBUG" for GCC/Clang.
# (Multi-config generators like Xcode choose the type at build time instead.)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No build type given, using Release")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# --- Optional CUDA ------------------------------------------------------------
# check_language only *looks* for a CUDA compiler; it does not fail if none is
# found. That keeps the Mac build working, while Colab/Kaggle get CUDA.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    # Target GPU is a T4 (compute capability 7.5) unless the user chooses another.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER}")
else()
    message(STATUS "No CUDA compiler found: building CPU-only")
endif()

# --- Library lbm --------------------------------------------------------------
# All solver code will live in this library, so the programs and the tests
# use exactly the same code.
add_library(lbm
    src/lbm.cpp
    src/cpu_solver.cpp
    src/poiseuille.cpp)
target_include_directories(lbm PUBLIC ${PROJECT_SOURCE_DIR}/include)
# The version is defined once, in project() above, and passed into the code.
target_compile_definitions(lbm PRIVATE LBM_VERSION="${PROJECT_VERSION}")

# Memory layout of the distributions. PUBLIC: every target that links lbm
# sees the same LBM_AOS setting, so idx() means the same everywhere.
option(LBM_AOS "Use the array-of-structures layout instead of structure of arrays" OFF)
if(LBM_AOS)
    target_compile_definitions(lbm PUBLIC LBM_AOS)
endif()

# --- OpenMP (optional) --------------------------------------------------------
# Homebrew g++ brings OpenMP; Apple clang does not. Without OpenMP the
# #pragma omp lines are simply ignored and everything runs on one thread.
# PUBLIC: programs that link lbm also get the OpenMP flags and runtime.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(lbm PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP enabled")
else()
    message(STATUS "OpenMP not found: CPU code runs on one thread")
endif()

# --- Program info -------------------------------------------------------------
add_executable(info apps/info.cpp)
target_link_libraries(info PRIVATE lbm)
target_compile_definitions(info PRIVATE
    LBM_PROJECT_NAME="${PROJECT_NAME}"
    LBM_CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")

# --- Program poiseuille: channel flow against the exact solution ---------------
add_executable(poiseuille apps/poiseuille.cpp)
target_link_libraries(poiseuille PRIVATE lbm)

# --- CPU benchmarks: solver speed (MLUPS) and memory bandwidth (STREAM) -------
add_executable(benchmark_cpu apps/benchmark_cpu.cpp)
target_link_libraries(benchmark_cpu PRIVATE lbm)

add_executable(stream apps/stream.cpp)
target_include_directories(stream PRIVATE ${PROJECT_SOURCE_DIR}/include)
if(OpenMP_CXX_FOUND)
    target_link_libraries(stream PRIVATE OpenMP::OpenMP_CXX)
endif()

# --- CUDA programs (only when a CUDA compiler was found) ----------------------
if(CMAKE_CUDA_COMPILER)
    add_executable(hello apps/hello.cu)
    target_include_directories(hello PRIVATE ${PROJECT_SOURCE_DIR}/include)

    add_executable(bandwidth apps/bandwidth.cu)
    target_include_directories(bandwidth PRIVATE ${PROJECT_SOURCE_DIR}/include)

    # GPU solver library. Only the kernels are CUDA (.cu, compiled by nvcc);
    # poiseuille_gpu.cpp is plain C++ (compiled by g++). It includes
    # cuda_runtime.h, which comes with CUDA::cudart_static from the toolkit.
    # PUBLIC lbm: same include folder and same LBM_AOS setting as the CPU code.
    find_package(CUDAToolkit REQUIRED)
    add_library(lbm_gpu
        src/gpu_solver.cu
        src/poiseuille_gpu.cpp)
    target_link_libraries(lbm_gpu PUBLIC lbm CUDA::cudart_static)

    add_executable(poiseuille_gpu apps/poiseuille_gpu.cpp)
    target_link_libraries(poiseuille_gpu PRIVATE lbm_gpu)

    # GPU solver speed (MLUPS) for several channel sizes and block sizes.
    add_executable(benchmark_gpu apps/benchmark_gpu.cu)
    target_link_libraries(benchmark_gpu PRIVATE lbm_gpu)
endif()

# --- Tests with GoogleTest ----------------------------------------------------
# FetchContent downloads GoogleTest at configure time, so nothing has to be
# installed on the Mac, in Colab or on Kaggle.
include(FetchContent)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.17.0
    GIT_SHALLOW    TRUE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(lbm_tests
    tests/test_placeholder.cpp
    tests/test_lattice.cpp
    tests/test_physics.cpp
    tests/test_cpu_solver.cpp
    tests/test_poiseuille.cpp)
target_link_libraries(lbm_tests PRIVATE lbm GTest::gtest_main)

# Registers every TEST() with CTest, so "ctest" runs and lists them one by one.
include(GoogleTest)
gtest_discover_tests(lbm_tests)

# GPU tests: a separate program, so the CPU tests never need CUDA.
if(CMAKE_CUDA_COMPILER)
    add_executable(lbm_gpu_tests tests/test_gpu_solver.cpp)
    target_link_libraries(lbm_gpu_tests PRIVATE lbm_gpu GTest::gtest_main)
    gtest_discover_tests(lbm_gpu_tests)
endif()
