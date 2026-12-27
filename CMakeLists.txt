# my_project/CMakeLists.txt
cmake_minimum_required(VERSION 3.15)

# Use PETSc's compilers. This must come before project(): after it, CMake has
# already detected the system default c++ (GCC 7 on Perlmutter) and changing
# CMAKE_CXX_COMPILER no longer changes what CMake thinks the compiler is.
execute_process(
    COMMAND pkg-config --variable=ccompiler PETSc
    OUTPUT_VARIABLE PETSC_CC
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
execute_process(
    COMMAND pkg-config --variable=cxxcompiler PETSc
    OUTPUT_VARIABLE PETSC_CXX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

# If the shell successfully returned the compilers, force CMake to use them
if(PETSC_CC AND PETSC_CXX)
    set(CMAKE_C_COMPILER ${PETSC_CC})
    set(CMAKE_CXX_COMPILER ${PETSC_CXX})
    message(STATUS "Shell override: Set C Compiler to ${CMAKE_C_COMPILER}")
    message(STATUS "Shell override: Set CXX Compiler to ${CMAKE_CXX_COMPILER}")
endif()

project(ModelG VERSION 1.0 LANGUAGES CXX)

# GPU build: Kokkos kernels on PETSc Kokkos vectors. Needs a PETSc
# configured with Kokkos (platforms/perlmutter/setupprlm-gpu.sh); build it in
# its own directory, e.g. cmake -B build-gpu -DSFGPU_KOKKOS=ON
option(SFGPU_KOKKOS "Build with Kokkos (GPU) support" OFF)

# Distributed 3D transforms of the measurements with cuFFTMp (NVSHMEM), as an
# alternative to the gather to rank 0; selected at run time with the input
# fft_backend = "cufftmp". Needs SFGPU_KOKKOS with CUDA. See README.md.
option(SFGPU_CUFFTMP "Build the cuFFTMp backend of the measurement transforms" OFF)

# Enforce C++17 (C++20 for Kokkos 5) and optimization
if(SFGPU_KOKKOS)
    set(CMAKE_CXX_STANDARD 20)
else()
    set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()


# Find all external packages via pkg-config
find_package(PkgConfig REQUIRED)
pkg_check_modules(PETSC REQUIRED PETSc)
pkg_check_modules(HDF5 REQUIRED hdf5)
pkg_check_modules(FFTW REQUIRED fftw3)
if(SFGPU_KOKKOS)
    find_package(Kokkos REQUIRED)
    message(STATUS "Kokkos ${Kokkos_VERSION} devices: ${Kokkos_DEVICES}")
endif()

# Generate gitversion.h into the build directory at every build, not only
# when cmake runs, so the version is never stale (see cmake/gitversion.cmake)
set(GIT_VERSION_FILE "${CMAKE_CURRENT_BINARY_DIR}/gitversion.h")
add_custom_target(gitversion ALL
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUTPUT=${GIT_VERSION_FILE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gitversion.cmake
    BYPRODUCTS ${GIT_VERSION_FILE}
    COMMENT "Checking the git version"
)

# Ensure our targets can find the generated gitversion.h
include_directories(${CMAKE_CURRENT_BINARY_DIR})

# Hand off the actual building to the src/ directory
add_subdirectory(src)
if(SFGPU_KOKKOS)
    add_subdirectory(tests)
endif()
