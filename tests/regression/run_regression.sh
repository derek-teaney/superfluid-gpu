#!/bin/bash
# Run the four regression inputs with one executable into one output directory.
#   run_regression.sh EXE OUTDIR     (inside a 1-node GPU allocation)
# N = 64 runs on 4 ranks (one GPU each), N = 128 on 1 rank.
set -e
EXE=$(realpath "$1"); OUT=$2; HERE=$(dirname "$(realpath "$0")")
source $HOME/vevwander/code/platforms/perlmutter/setupprlm-gpu.sh
export HDF5_DISABLE_VERSION_CHECK=2
mkdir -p "$OUT" && cd "$OUT"

# run one input: name, ranks
run() {
  \cp -f "$HERE/$1.json" .
  /usr/bin/time -v srun -n $2 --cpu_bind=cores -c 32 --gpus-per-task=1 --gpu-bind=none \
      "$EXE" -input $1.json -dm_vec_type kokkos -log_view > $1.log 2>&1
}

run ref_N0064_stepped 4
run ref_N0064_analytical 4
run ref_N0128_stepped 1
run ref_N0128_analytical 1
ls -l *.h5
