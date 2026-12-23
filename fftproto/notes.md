# Distributed FFT prototype (throwaway), 2026-12-23

Standalone program `dfft.cxx`: a PETSc DMDA set up as in the engine (periodic, dof = 10, VECKOKKOS,
PETSC_DECIDE ranks), one component filled with a deterministic field, then
1. **cuFFTMp**: each rank copies its DMDA box of the component into an NVSHMEM buffer and cuFFTMp
   transforms the distributed array (Z2Z, in place, input and output box = the rank's DMDA box);
2. **gather path** (what `measurer_fft_3d` does now): component → dof = 1 vector → natural ordering →
   VecScatterCreateToZero → D2Z on rank 0.

## Build recipe (Perlmutter, one node)
```
source $HOME/vevwander/code/platforms/perlmutter/setupprlm-gpu.sh   # PrgEnv-gnu, cudatoolkit/13.2, PETSc 3.25.5 + Kokkos
# 1. NVSHMEM's MPI bootstrap plugin, rebuilt against Cray MPICH (the shipped one links libmpi.so.40, Open MPI)
S=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/comm_libs/13.2/nvshmem/share/src/bootstrap-plugins
cmake -S $S -B bootstrap/build -DNVSHMEM_BUILD_MPI_BOOTSTRAP=ON -DMPI_HOME=$CRAY_MPICH_DIR \
      -DCMAKE_C_COMPILER=cc -DCMAKE_CXX_COMPILER=CC && cmake --build bootstrap/build
# 2. the program (CMakeLists.txt: PETSc via pkg-config, find_package(Kokkos), CUDAToolkit;
#    cufftmp include dir BEFORE the CUDA one, link libcufftMp.so + libnvshmem_host.so)
cmake -S . -B build && cmake --build build
```
Run (`run_perlmutter.sh`):
```
export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=$PWD/bootstrap/build/mpi/nvshmem_bootstrap_mpi.so
export NVSHMEM_SYMMETRIC_SIZE=12G          # per GPU; 8G would do at 900^3 (buffer + workspace 5.8 GB)
export NVSHMEM_REMOTE_TRANSPORT=none       # one node, NVLink only
srun -n 4 -c 32 --cpu_bind=cores --gpus-per-node=4 --gpu-bind=none ./dfft -N 512 -nrep 10 -dm_vec_type kokkos
```

## Results (4 A100-40GB, DMDA 1 x 2 x 2 at all N)
| N | cuFFTMp copy + Z2Z | gather path (component, natural+scatter, D2Z) | memory added per GPU by cuFFTMp |
|---|---|---|---|
| 128 | 0.0001 + 0.0003 s | 0.0001 + 0.0077 + 0.0001 = 0.0079 s | 1.7 GB (mostly NVSHMEM/context) |
| 512 | 0.0019 + 0.0125 s = 0.014 s | 0.0018 + 0.239 + 0.0065 = 0.247 s | 2.2 GB, same on every GPU |
| 900 | 0.0104 + 0.0676 s = 0.078 s | does not fit (see below) | 8.1 GB, same on every GPU |

- **Checks**: every k-mode against a full Z2Z on rank 0: 1.1e-16 (N = 64), 2.2e-16 (N = 128) relative.
  Shell-binned power (per-rank sums + one MPI_Reduce) against the gather path's binned D2Z: 4e-15,
  1e-14, 4e-14 (N = 64, 128, 512). Forward + inverse round trip: ≤ 4e-15 (all N; 0.025 s at 512,
  0.135 s at 900).
- **Speed**: at 512 the distributed transform is 17x faster per component than the gather path;
  the gather (natural ordering + scatter to rank 0) is 97% of the present cost.
- **Memory**: balanced across the four GPUs (the gather path puts N³ arrays on GPU 0 only).
  At 900 the Z2Z needs 2.9 GB buffer + 2.9 GB workspace per GPU; D2Z would about halve that.
- **Gather path at 900** failed with a Kokkos out-of-memory on all ranks — but in the same process
  as the cuFFTMp test with a 12 GB NVSHMEM heap reserved, so this is not a clean test of the
  present path alone (it is already known not to fit at 900 from eq19-field).

## What was learned
- **No slab requirement**: `cufftXtSetDistribution` took the DMDA's own boxes (1 x 2 x 2) as both
  input and output distribution. cuFFT dims are C order {z, y, x} = the DMDA order, strides
  {ym·xm, xm, 1}.
- **A copy is unavoidable but cheap**: (i) the components are interleaved (dof = 10, stride 10),
  (ii) cuFFTMp needs NVSHMEM symmetric memory (`cufftXtMalloc`), not PETSc's. One Kokkos kernel
  from `DMDAVecGetKokkosOffsetViewDOF` into the buffer: 1.9 ms at 512, 10 ms at 900.
- **NVSHMEM bootstrap**: the HPC SDK ships `nvshmem_bootstrap_mpi.so` linked to Open MPI; it must
  be rebuilt from the bundled source against Cray MPICH (2 minutes) and named by
  `NVSHMEM_BOOTSTRAP_MPI_PLUGIN`.
- **GPU binding (affects the engine too)**: with `--gpu-bind=none` every rank first opens a CUDA
  context on GPU 0 when Cray MPICH's GPU layer starts, then Kokkos moves it to its own GPU
  ("not using the same device it did during gtl_init ... IPC disabled", also in the engine's
  logs). Cost: **1.3 GB extra on GPU 0**. Calling `cudaSetDevice(SLURM_LOCALID)` before
  `PetscInitialize` removes it (prototype: `DFFT_PRESET_DEVICE`). The ghost exchange of the
  dof = 10 solution took the same time either way (0.015 s at 512, 0.081 s at 900), so it is
  memory only. Worth doing in the engine regardless (two lines), since GPU 0 is the one that runs out.
- **Kokkos objects** (e.g. an MDRangePolicy) must be destroyed before `PetscFinalize`, or Kokkos
  aborts at exit.
- Not tried: R2C/C2R with cuFFTMp (needs the padded in-place layout; halves memory and time),
  heFFTe (would avoid NVSHMEM and the symmetric-memory copy, but must be built), cufftXt.

## Recommendation for doing it properly later
cuFFTMp, Z2Z or (better) D2Z, one plan per measurement type created once, input/output = DMDA box,
one NVSHMEM buffer per GPU reused for all components. Binning and correlations as per-rank sums +
one MPI_Reduce over |k| bins (the k-box of each rank is its x-box). Flow = multiply in k-space,
inverse transform, copy back into a DMDA vector, one ghost exchange before any differences. Keep
the present gather path selectable until the new one has been used in a campaign. Set the device
before MPI init in any case.
