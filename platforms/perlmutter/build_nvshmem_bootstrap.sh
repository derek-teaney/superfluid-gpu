#!/bin/bash
# Build NVSHMEM's MPI bootstrap plugin against Cray MPICH, for the cuFFTMp
# backend (SFGPU_CUFFTMP). The HPC SDK ships one linked to Open MPI, which
# does not work with Cray MPICH; the source is in the SDK. About 2 minutes.
#   build_nvshmem_bootstrap.sh [BUILDDIR]   (default build-mp/nvshmem-bootstrap)
# Then at run time:
#   export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=BUILDDIR/mpi/nvshmem_bootstrap_mpi.so
set -e
HERE=$(dirname "$(realpath "$0")")
source $HERE/setupprlm-gpu.sh
B=${1:-$HERE/../../build-mp/nvshmem-bootstrap}
S=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/comm_libs/13.2/nvshmem/share/src/bootstrap-plugins

# MPI bootstrap only, with the Cray compiler wrappers
cmake -S $S -B $B -DNVSHMEM_BUILD_MPI_BOOTSTRAP=ON -DMPI_HOME=$CRAY_MPICH_DIR \
      -DCMAKE_C_COMPILER=cc -DCMAKE_CXX_COMPILER=CC
cmake --build $B
ls -l $B/mpi/nvshmem_bootstrap_mpi.so
