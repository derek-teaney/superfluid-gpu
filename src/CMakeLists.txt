# Create your small core library
add_library(modelg
    measurer.cxx
    Observable.cxx
    MeasureKernels.cxx
    SitePass.cxx
    FieldSpectra.cxx
    FixedFrameSpectra.cxx
    TwoTimeSpectra.cxx
    ChargeKick.cxx
    TopCharge.cxx
    Coarsening.cxx
    Transform3D.cxx
    Stepper.cxx
    NoiseGenerator.cxx
    RandomSpins.cxx
    initialize.cxx
)

# Attach all headers and external libraries to the core library
# PUBLIC means anything that links to modelg also gets these dependencies
target_include_directories(modelg PUBLIC
    ${CMAKE_SOURCE_DIR}/src # Your local .h files
    ${PETSC_INCLUDE_DIRS}
    ${HDF5_INCLUDE_DIRS}
    ${FFTW_INCLUDE_DIRS}
)

target_link_options(modelg PUBLIC
    ${PETSC_LDFLAGS}
    ${HDF5_LDFLAGS}
    ${FFTW_LDFLAGS}
)

target_link_libraries(modelg PUBLIC
    ${PETSC_LIBRARIES}
    ${HDF5_LIBRARIES}
    ${FFTW_LIBRARIES}
)


# Build SuperPions and link it to the core library
add_executable(SuperPions.exe SuperPions.cxx)
target_link_libraries(SuperPions.exe PRIVATE modelg)
# SuperPions.cxx includes the generated gitversion.h
add_dependencies(SuperPions.exe gitversion)

if(SFGPU_KOKKOS)
    target_link_libraries(modelg PUBLIC Kokkos::kokkos)
    target_compile_definitions(modelg PUBLIC SFGPU_KOKKOS)
    # No fused multiply-add, on the host (the Cray CC wrapper adds
    # -march=znver3) or on the device (nvcc fuses by default). Every other
    # operation used by the stencils is correctly rounded on both, so ported
    # kernels can be checked bit-for-bit against the CPU build. The code is
    # bandwidth bound, so this costs essentially nothing.
    target_compile_options(modelg PUBLIC -ffp-contract=off)
    if(Kokkos_ENABLE_CUDA)
        target_compile_options(modelg PUBLIC -fmad=false)
        # cuFFT for GPU-accelerated 3D FFTs (topological charge measurement)
        find_package(CUDAToolkit REQUIRED)
        if(NOT SFGPU_CUFFTMP)
            target_link_libraries(modelg PUBLIC CUDA::cufft)
        endif()
        target_compile_definitions(modelg PUBLIC SFGPU_CUFFT)

        # cuFFTMp and NVSHMEM from the NVIDIA HPC SDK. The cufftmp headers
        # go before the toolkit's cufft.h (cufftMp.h checks the version),
        # and libcufftMp replaces libcufft (it exports the same symbols, so
        # linking both could mix the two libraries' plan objects).
        if(SFGPU_CUFFTMP)
            set(NVHPC_ROOT /opt/nvidia/hpc_sdk/Linux_x86_64/26.5
                CACHE PATH "NVIDIA HPC SDK root (cuFFTMp, NVSHMEM)")
            set(NVHPC_CUDA_VER 13.2 CACHE STRING "CUDA version inside the HPC SDK")
            set(CUFFTMP_ROOT ${NVHPC_ROOT}/math_libs/${NVHPC_CUDA_VER}/targets/x86_64-linux)
            set(NVSHMEM_ROOT ${NVHPC_ROOT}/comm_libs/${NVHPC_CUDA_VER}/nvshmem)
            target_include_directories(modelg BEFORE PUBLIC ${CUFFTMP_ROOT}/include/cufftmp)
            target_include_directories(modelg PUBLIC ${NVSHMEM_ROOT}/include)
            target_link_libraries(modelg PUBLIC ${CUFFTMP_ROOT}/lib/libcufftMp.so
                                  ${NVSHMEM_ROOT}/lib/libnvshmem_host.so)
            target_compile_definitions(modelg PUBLIC SFGPU_CUFFTMP)
            set_target_properties(modelg PROPERTIES INSTALL_RPATH
                                  "${CUFFTMP_ROOT}/lib;${NVSHMEM_ROOT}/lib")
            set(CMAKE_BUILD_RPATH "${CUFFTMP_ROOT}/lib;${NVSHMEM_ROOT}/lib" PARENT_SCOPE)
            message(STATUS "cuFFTMp backend: ${CUFFTMP_ROOT}")
        endif()
    endif()
endif()

if(SFGPU_CUFFTMP AND NOT (SFGPU_KOKKOS AND Kokkos_ENABLE_CUDA))
    message(FATAL_ERROR "SFGPU_CUFFTMP needs SFGPU_KOKKOS with CUDA")
endif()
