#!/bin/bash
#SBATCH -A m3722_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 0:30:00
#SBATCH -N 1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=4
#SBATCH -J dfft-proto
source $HOME/vevwander/code/platforms/perlmutter/setupprlm-gpu.sh
# cuFFTMp bootstraps NVSHMEM with MPI: the plugin rebuilt against Cray MPICH
export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=$HOME/vevwander-fft/fftproto/bootstrap/build/mpi/nvshmem_bootstrap_mpi.so
export NVSHMEM_SYMMETRIC_SIZE=12G
export NVSHMEM_REMOTE_TRANSPORT=none
cd $SLURM_SUBMIT_DIR
run() { echo "=== $*"; srun -n 4 --cpu_bind=cores -c 32 --gpus-per-node=4 --gpu-bind=none ./dfft -dm_vec_type kokkos "$@" 2>&1 | grep -v "^Kokkos::OpenMP\|OMP_PROC\|For best\|For unit\|In general\|MPI detected"; }
for pre in 1 0; do
  export DFFT_PRESET_DEVICE=$pre
  echo "##### DFFT_PRESET_DEVICE=$pre"
  run -N 64 -nrep 3
  run -N 512 -nrep 10
  run -N 900 -nrep 5 -skip_gather
done
export DFFT_PRESET_DEVICE=1
run -N 128 -nrep 3
run -N 900 -nrep 3
