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

# --- OpenACC build (separate build folder build-acc, compiler nvc++) ----------
# OFF everywhere else. With ON the CUDA programs and GoogleTest are left out:
# this build only needs the CPU library plus the OpenACC solver, its test and
# its benchmark.
option(LBM_OPENACC "Build the OpenACC solver (needs nvc++ from the NVIDIA HPC SDK)" OFF)
set(LBM_ACC_GPU "-gpu=cc75" CACHE STRING
    "nvc++ GPU option: compute capability 7.5 (T4); add ,cuda12.9 for an older driver")

# --- Optional CUDA ------------------------------------------------------------
# check_language only *looks* for a CUDA compiler; it does not fail if none is
# found. That keeps the Mac build working, while Colab/Kaggle get CUDA.
include(CheckLanguage)
if(NOT LBM_OPENACC)
    check_language(CUDA)
endif()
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

# Precision of the distributions: double by default, float with LBM_FLOAT=ON
# (build it in its own folder, e.g. build-float). PUBLIC for the same reason
# as LBM_AOS: lbm::real must mean the same type in every target.
option(LBM_FLOAT "Store and compute the distributions in float instead of double" OFF)
if(LBM_FLOAT)
    target_compile_definitions(lbm PUBLIC LBM_FLOAT)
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
    # gpu_strip.cu: one MPI strip on the GPU (step 17). It has no MPI code
    # itself, so it stays here, away from MPI's compiler options.
    add_library(lbm_gpu
        src/gpu_solver.cu
        src/gpu_strip.cu
        src/poiseuille_gpu.cpp)
    target_link_libraries(lbm_gpu PUBLIC lbm CUDA::cudart_static)

    add_executable(poiseuille_gpu apps/poiseuille_gpu.cpp)
    target_link_libraries(poiseuille_gpu PRIVATE lbm_gpu)

    # GPU solver speed (MLUPS) for several channel sizes and block sizes.
    add_executable(benchmark_gpu apps/benchmark_gpu.cu)
    target_link_libraries(benchmark_gpu PRIVATE lbm_gpu)
endif()

# --- MPI (optional): the solver distributed over several processes -----------
# Only the C API of MPI is used, so the old C++ bindings are not needed.
# Without MPI everything else still builds.
set(MPI_CXX_SKIP_MPICXX ON)
find_package(MPI COMPONENTS CXX)
if(MPI_CXX_FOUND)
    message(STATUS "MPI enabled: ${MPIEXEC_EXECUTABLE}")
    add_library(lbm_mpi src/mpi_solver.cpp)
    target_link_libraries(lbm_mpi PUBLIC lbm MPI::MPI_CXX)

    add_executable(poiseuille_mpi apps/poiseuille_mpi.cpp)
    target_link_libraries(poiseuille_mpi PRIVATE lbm_mpi)

    add_executable(benchmark_mpi apps/benchmark_mpi.cpp)
    target_link_libraries(benchmark_mpi PRIVATE lbm_mpi)
else()
    message(STATUS "MPI not found: building without the MPI programs")
endif()

# --- MPI with one GPU per process (needs CUDA and MPI) -------------------------
# The kernels are in lbm_gpu (compiled by nvcc). Everything that calls MPI is
# plain C++ (compiled by the C++ compiler): nvcc does not understand every
# compiler option that MPI brings along (for example -pthread).
if(CMAKE_CUDA_COMPILER AND MPI_CXX_FOUND)
    add_library(lbm_mpi_gpu src/mpi_gpu.cpp)
    target_link_libraries(lbm_mpi_gpu PUBLIC lbm_gpu lbm_mpi)

    add_executable(poiseuille_mpi_gpu apps/poiseuille_mpi_gpu.cpp)
    target_link_libraries(poiseuille_mpi_gpu PRIVATE lbm_mpi_gpu)

    add_executable(benchmark_mpi_gpu apps/benchmark_mpi_gpu.cpp)
    target_link_libraries(benchmark_mpi_gpu PRIVATE lbm_mpi_gpu)
endif()

# --- OpenACC solver, benchmark and test (only in the OpenACC build) ----------
if(LBM_OPENACC)
    # -acc turns the "#pragma acc" lines on, -Minfo=accel reports for every
    # loop whether and how it was moved to the GPU. The same -acc and GPU
    # option are needed when linking, so they are PUBLIC link options.
    separate_arguments(LBM_ACC_GPU_LIST UNIX_COMMAND "${LBM_ACC_GPU}")
    add_library(lbm_acc src/acc_solver.cpp)
    target_link_libraries(lbm_acc PUBLIC lbm)
    target_compile_options(lbm_acc PRIVATE -acc ${LBM_ACC_GPU_LIST} -Minfo=accel)
    target_link_options(lbm_acc PUBLIC -acc ${LBM_ACC_GPU_LIST})

    # The benchmark and the test hold the "#pragma acc data" region, so
    # they are compiled with -acc too.
    add_executable(benchmark_acc apps/benchmark_acc.cpp)
    target_link_libraries(benchmark_acc PRIVATE lbm_acc)
    target_compile_options(benchmark_acc PRIVATE -acc ${LBM_ACC_GPU_LIST} -Minfo=accel)

    enable_testing()
    add_executable(acc_tests tests/test_acc_solver.cpp)
    target_link_libraries(acc_tests PRIVATE lbm_acc)
    target_compile_options(acc_tests PRIVATE -acc ${LBM_ACC_GPU_LIST} -Minfo=accel)
    add_test(NAME AccSolver.MatchesCpuChannelAfter2000Steps COMMAND acc_tests two_loops)
    add_test(NAME AccSolver.FusedMatchesCpuChannelAfter2000Steps COMMAND acc_tests fused)

    # Nothing below (GoogleTest, CPU and CUDA tests) is needed here.
    return()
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
include(GoogleTest)

# The GoogleTest tolerances (1e-10 to 1e-12) are written for double; float
# keeps only about 7 digits. In the float build these tests are left out and
# the Poiseuille run itself (error against the exact solution) is the check.
if(NOT LBM_FLOAT)
    add_executable(lbm_tests
        tests/test_placeholder.cpp
        tests/test_lattice.cpp
        tests/test_physics.cpp
        tests/test_cpu_solver.cpp
        tests/test_poiseuille.cpp)
    target_link_libraries(lbm_tests PRIVATE lbm GTest::gtest_main)

    # Registers every TEST() with CTest, so "ctest" runs and lists them one by one.
    gtest_discover_tests(lbm_tests)
else()
    message(STATUS "LBM_FLOAT=ON: GoogleTest tests are not built (their tolerances are for double)")
endif()

# MPI test: a script, because the program must be started by mpirun.
if(MPI_CXX_FOUND)
    add_test(NAME MpiPoiseuille.MatchesSingleProcess
             COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test_poiseuille_mpi.sh
                     $<TARGET_FILE:poiseuille_mpi> ${MPIEXEC_EXECUTABLE})
endif()
# Same test for the GPU version: 1 and 2 processes (in Colab both share one GPU).
if(CMAKE_CUDA_COMPILER AND MPI_CXX_FOUND)
    add_test(NAME MpiGpuPoiseuille.MatchesSingleProcess
             COMMAND bash ${PROJECT_SOURCE_DIR}/tests/test_poiseuille_mpi.sh
                     $<TARGET_FILE:poiseuille_mpi_gpu> ${MPIEXEC_EXECUTABLE} "1 2" 1e-10)
endif()

# GPU tests: a separate program, so the CPU tests never need CUDA.
if(CMAKE_CUDA_COMPILER AND NOT LBM_FLOAT)
    add_executable(lbm_gpu_tests tests/test_gpu_solver.cpp)
    target_link_libraries(lbm_gpu_tests PRIVATE lbm_gpu GTest::gtest_main)
    gtest_discover_tests(lbm_gpu_tests)
endif()
