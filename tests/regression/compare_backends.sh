#!/bin/bash
# Compare the two backends of the measurement transforms on one node:
#   compare_backends.sh EXE OUTDIR [N ...]     (inside a 1-node GPU allocation)
# EXE must be built with SFGPU_CUFFTMP. For each N (default 64 128 512) the
# same input runs twice on 4 ranks, with fft_backend "gather" and "cufftmp".
# The inputs are ref_N0128_analytical.json and ref_N0064_stepped.json without
# the charge kick (which needs full volumes on rank 0), at the size N, and
# with a short final time at N >= 512. Then compare_h5.py on each pair.
set -e
EXE=$(realpath "$1"); OUT=$2; shift 2
NS=${@:-64 128 512}
HERE=$(dirname "$(realpath "$0")")
source $HOME/vevwander/code/platforms/perlmutter/setupprlm-gpu.sh
module load python >/dev/null 2>&1
export HDF5_DISABLE_VERSION_CHECK=2
mkdir -p "$OUT" && cd "$OUT"

# NVSHMEM: the MPI bootstrap rebuilt against Cray MPICH (README.md,
# "Building at NERSC"), one node over NVLink, symmetric heap per GPU
export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=${NVSHMEM_BOOTSTRAP_MPI_PLUGIN:-$HOME/vevwander/code/build-mp/nvshmem-bootstrap/mpi/nvshmem_bootstrap_mpi.so}
export NVSHMEM_REMOTE_TRANSPORT=none
export NVSHMEM_SYMMETRIC_SIZE=${NVSHMEM_SYMMETRIC_SIZE:-12G}

# one input: base json, N, backend -> tag
make_input() {
  python3 - "$HERE/$1.json" "$2" "$3" "$4" <<'PY'
import json, sys
src, N, backend, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
d = json.load(open(src))

# no charge kick (full volumes on rank 0 only exist with "gather")
for k in ("charge_kick", "charge_kick_kmax", "saveFrequencyKick", "kick_twist",
          "kick_flow_l2"):
    d.pop(k, None)

# size, backend, tag; a short run at large N
d["NX"] = N
d["fft_backend"] = backend
d["outputfiletag"] = tag
if N >= 512:
    d["finaltime"] = 10.0
    d["coarsening_settings"]["time_start_coarsening"] = [4.0]
    d["coarsening_settings"]["NCoarsenSpectra"] = 2
    if "timesteps_coarsening" in d["coarsening_settings"]:
        d["coarsening_settings"]["timesteps_coarsening"] = 10
json.dump(d, open(tag + ".json", "w"), indent=1)
PY
}

# run one input on the 4 GPUs
run() {
  /usr/bin/time -v srun -n 4 --cpu_bind=cores -c 32 --gpus-per-node=4 --gpu-bind=none \
      "$EXE" -input $1.json -dm_vec_type kokkos -log_view > $1.log 2>&1
}

for N in $NS; do
  NN=$(printf "%04d" $N)
  for base in ref_N0128_analytical ref_N0064_stepped; do
    kind=${base##*_}
    for b in gather cufftmp; do
      tag=be_N${NN}_${kind}_${b}
      make_input $base $N $b $tag
      run $tag
    done
    python3 $HERE/compare_h5.py be_N${NN}_${kind}_gather_0000.h5 \
        be_N${NN}_${kind}_cufftmp_0000.h5 --tol 0 > cmp_N${NN}_${kind}.txt || true
    tail -1 cmp_N${NN}_${kind}.txt
  done
done
