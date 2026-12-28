#!/bin/bash
# Run the standalone checks and the engine-level checks of one build, inside
# a one-node allocation:
#   run_checks.sh cpu    BUILDDIR OUTDIR    (build without Kokkos)
#   run_checks.sh gpu    BUILDDIR OUTDIR    (Kokkos + CUDA, gather backend)
#   run_checks.sh cufftmp BUILDDIR OUTDIR   (built with SFGPU_CUFFTMP)
# Prints one PASS/FAIL line per check and a total; exit status = failures.
KIND=$1; B=$(realpath "$2"); OUT=$3
HERE=$(dirname "$(realpath "$0")"); R=$HERE/regression
case $KIND in
  cpu) source $HOME/vevwander/code/platforms/perlmutter/setupprlm.sh
       export MPICH_GPU_SUPPORT_ENABLED=0 ;;   # host build on a GPU node
  *)   source $HOME/vevwander/code/platforms/perlmutter/setupprlm-gpu.sh ;;
esac
module load python >/dev/null 2>&1
export HDF5_DISABLE_VERSION_CHECK=2
mkdir -p "$OUT" && cd "$OUT"
EXE=$B/src/SuperPions.exe
fails=0

# NVSHMEM for the cuFFTMp backend (one node)
if [ $KIND = cufftmp ]; then
  export NVSHMEM_BOOTSTRAP_MPI_PLUGIN=${NVSHMEM_BOOTSTRAP_MPI_PLUGIN:-$B/nvshmem-bootstrap/mpi/nvshmem_bootstrap_mpi.so}
  export NVSHMEM_REMOTE_TRANSPORT=none
  export NVSHMEM_SYMMETRIC_SIZE=${NVSHMEM_SYMMETRIC_SIZE:-2G}
fi

# srun for n ranks: CPU ranks on cores, GPU ranks see all four GPUs
launch() {
  local n=$1; shift
  if [ $KIND = cpu ]; then
    srun -n $n --cpu_bind=cores -c 4 "$@"
  else
    srun -n $n --cpu_bind=cores -c 32 --gpus-per-node=4 --gpu-bind=none "$@" -dm_vec_type kokkos
  fi
}

# one check: name, then the command; PASS if it exits 0
check() {
  local name=$1; shift
  if "$@" > "$name.log" 2>&1; then echo "PASS  $name"; else echo "FAIL  $name (see $OUT/$name.log)"; fails=$((fails + 1)); fi
}

# ---- 1. standalone: bins, then transforms for several rank counts and layouts
check shellbins $B/tests/shellbins_check.exe 32 64 128
T=$B/tests/transform3d_check.exe
if [ $KIND = cpu ]; then
  for n in 1 2 4 8; do check t3d_n${n} launch $n $T -n 32; done
  check t3d_x4 launch 4 $T -n 32 -da_processors_x 4 -da_processors_y 1 -da_processors_z 1
  check t3d_321 launch 6 $T -n 48 -da_processors_x 3 -da_processors_y 2 -da_processors_z 1
  check t3d_123 launch 6 $T -n 48 -da_processors_x 1 -da_processors_y 2 -da_processors_z 3
elif [ $KIND = gpu ]; then
  for n in 1 2 4; do check t3d_n${n} launch $n $T -n 64; done
  check t3d_x4 launch 4 $T -n 64 -da_processors_x 4 -da_processors_y 1 -da_processors_z 1
  check t3d_221 launch 4 $T -n 64 -da_processors_x 2 -da_processors_y 2 -da_processors_z 1
else
  check t3d_mp_n4 launch 4 $T -n 64 -backend cufftmp
  check t3d_mp_n2 launch 2 $T -n 64 -backend cufftmp
  check t3d_mp_x4 launch 4 $T -n 64 -backend cufftmp -da_processors_x 4 -da_processors_y 1 -da_processors_z 1
  check t3d_mp_221 launch 4 $T -n 128 -backend cufftmp -da_processors_x 2 -da_processors_y 2 -da_processors_z 1
fi

# ---- 2. engine: an input made from a regression input by python edits
#   make_input BASE TAG 'python statements on the dict d'
make_input() {
  python3 - "$R/$1.json" "$2" "$3" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d["outputfiletag"] = sys.argv[2]
exec(sys.argv[3])
json.dump(d, open(sys.argv[2] + ".json", "w"), indent=1)
PY
}
engine() { local n=$1 tag=$2; shift 2; launch $n $EXE -input $tag.json "$@"; }
SMALL='d["NX"]=32; d["finaltime"]=10.0; d["coarsening_settings"]["time_start_coarsening"]=[4.0]'
NOKICK='[d.pop(k, None) for k in ("charge_kick","charge_kick_kmax","saveFrequencyKick","kick_twist","kick_flow_l2")]'
BACKEND=gather; [ $KIND = cufftmp ] && BACKEND=cufftmp

# 2a. identities inside one output: frame sum rule, walls against the 3D bins
make_input ref_N0064_analytical ident "$SMALL; $NOKICK; d['fft_backend']='$BACKEND'"
NR=4; [ $KIND = cpu ] && NR=8
check ident_run engine $NR ident
check ident python3 $R/check_identities.py ident_0000.h5

# 2b. the same input on other rank counts: same output. The random starts
#     depend on the decomposition, so this uses the deterministic one: ordered
#     spins and the single-mode charge. With the kick readout on GPUs.
if [ $KIND != cufftmp ]; then
  DET="d['initialization']='ordered-gaussiancharges'; d['charge_kick']='cos'; d['charge_kick_q']=3; d['charge_amplitude']=0.3; d.pop('charge_kick_kmax', None)"
  [ $KIND = cpu ] && DET="$DET; [d.pop(k, None) for k in ('saveFrequencyKick','kick_twist','kick_flow_l2')]"
  make_input ref_N0064_stepped ranks1 "$SMALL; $DET"
  check ranks1_run engine 1 ranks1
  for n in 2 4 $([ $KIND = cpu ] && echo 8); do
    sed "s/ranks1/ranks$n/" ranks1.json > ranks$n.json
    check ranks${n}_run engine $n ranks$n
    check ranks${n}_vs_1 python3 $R/compare_h5.py ranks1_0000.h5 ranks${n}_0000.h5 --tol 1e-9
  done
fi

# 2c. three events in one run: event 0 equals a one-event run, the files of
#     all events exist; on GPUs (N = 128, so there is something to see) the
#     peak memory of three events is that of one
EV="$SMALL; $NOKICK; d['fft_backend']='$BACKEND'"
[ $KIND != cpu ] && EV="$EV; d['NX']=128"
make_input ref_N0064_analytical ev3 "$EV; d['nevents']=3"
make_input ref_N0064_analytical ev1 "$EV; d['nevents']=1"
for e in ev3 ev1; do
  if [ $KIND != cpu ]; then
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 100 > ${e}_gpu.csv &
    SMI=$!
  fi
  check ${e}_run engine $NR $e
  [ $KIND != cpu ] && kill $SMI
done
check ev3_event0_vs_ev1 python3 $R/compare_h5.py ev1_0000.h5 ev3_0000.h5 --tol 1e-9
check ev3_files test -s ev3_0001.h5 -a -s ev3_0002.h5
check ev3_identities python3 $R/check_identities.py ev3_0002.h5
if [ $KIND != cpu ]; then
  check ev3_gpu_memory python3 -c "
import sys
def peak(name):
    rows = [l.split(',') for l in open(name) if ',' in l]
    return max(int(r[1]) for r in rows)
p3, p1 = peak('ev3_gpu.csv'), peak('ev1_gpu.csv')
print('peak GPU MiB: three events', p3, 'one event', p1)
sys.exit(0 if p1 > 500 and p3 - p1 < 300 else 1)"
fi

# 2d. the committed text reference (N = 32 on 4 ranks, host-drawn start, no
#     kick; made with the build without Kokkos), so this check needs no
#     older executable
make_input ref_N0064_stepped refrun "$SMALL; d['initialization']='default-host'; $NOKICK; d['fft_backend']='$BACKEND'"
check refrun_run engine 4 refrun   # always 4 ranks: the random start depends on the layout
if [ -f $R/reference_N0032.json ]; then
  check refrun_vs_reference python3 $R/reference.py check $R/reference_N0032.json refrun_0000.h5 --tol 1e-8
else
  echo "SKIP  refrun_vs_reference (no $R/reference_N0032.json; make it with reference.py make)"
fi

echo "$KIND: $fails failures"
exit $fails
