# Throwaway prototype: distributed FFT of a PETSc DMDA (Kokkos) vector with
# cuFFTMp on the GPUs of one Perlmutter node. Standalone; does not use the
# engine's sources. Build recipe: see notes.md in this directory.
cmake_minimum_required(VERSION 3.18)

# Same compilers as PETSc (as the engine's top-level CMakeLists does)
execute_process(COMMAND pkg-config --variable=cxxcompiler PETSc
                OUTPUT_VARIABLE PETSC_CXX OUTPUT_STRIP_TRAILING_WHITESPACE)
if(PETSC_CXX)
  set(CMAKE_CXX_COMPILER ${PETSC_CXX})
endif()
project(dfft LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

find_package(PkgConfig REQUIRED)
pkg_check_modules(PETSC REQUIRED PETSc)
find_package(Kokkos REQUIRED)
find_package(CUDAToolkit REQUIRED)

# cuFFTMp and NVSHMEM from the HPC SDK. The cufftmp headers must come before
# the CUDA toolkit's cufft.h (cufftMp.h checks the cuFFT version).
set(NVHPC_ROOT /opt/nvidia/hpc_sdk/Linux_x86_64/26.5 CACHE PATH "HPC SDK root")
set(CUFFTMP_INC ${NVHPC_ROOT}/math_libs/13.2/targets/x86_64-linux/include/cufftmp)
set(CUFFTMP_LIB ${NVHPC_ROOT}/math_libs/13.2/targets/x86_64-linux/lib)
set(NVSHMEM_ROOT ${NVHPC_ROOT}/comm_libs/13.2/nvshmem)

add_executable(dfft dfft.cxx)
target_include_directories(dfft BEFORE PRIVATE ${CUFFTMP_INC})
target_include_directories(dfft PRIVATE ${PETSC_INCLUDE_DIRS}
                                        ${NVSHMEM_ROOT}/include)
target_link_options(dfft PRIVATE ${PETSC_LDFLAGS})
target_link_libraries(dfft PRIVATE ${PETSC_LIBRARIES} Kokkos::kokkos
                      ${CUFFTMP_LIB}/libcufftMp.so
                      ${NVSHMEM_ROOT}/lib/libnvshmem_host.so CUDA::cudart)
set_target_properties(dfft PROPERTIES BUILD_RPATH
                      "${CUFFTMP_LIB};${NVSHMEM_ROOT}/lib")
