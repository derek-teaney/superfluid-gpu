# Standalone checks, not part of the model. Registered with ctest; the MPI
# ones are run by tests/run_checks.sh inside an allocation.

# The on-the-fly radial bins against the former per-mode bin map (host only)
add_executable(shellbins_check.exe shellbins_check.cxx)
target_link_libraries(shellbins_check.exe PRIVATE modelg)
add_test(NAME shellbins COMMAND shellbins_check.exe 32 64 128)

# Transform3D, SpecBox, ShellBins and the binning kernels against known
# answers (plane waves, round trip), for any backend, rank count and layout
add_executable(transform3d_check.exe transform3d_check.cxx)
target_link_libraries(transform3d_check.exe PRIVATE modelg)

if(SFGPU_KOKKOS)
    # Toolchain check: DMDA on Kokkos vectors, a device kernel, and a periodic
    # ghost exchange on the GPU
    add_executable(kokkos_smoke.exe kokkos_smoke.cxx)
    target_link_libraries(kokkos_smoke.exe PRIVATE modelg)

    # Statistics of the random-spin initial conditions, device and host
    add_executable(random_spins_check.exe random_spins_check.cxx)
    target_link_libraries(random_spins_check.exe PRIVATE modelg)
endif()
