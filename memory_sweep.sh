#!/bin/bash
# Memory sweep in ONE job (one queue wait instead of one per N): NP MPI ranks x THREADS Numba threads,
# all N values one after the other on the same node. Results land where plot_memory_scaling.py looks.
#   sendrecv, 12 ranks:  bsub -env "all,SCRIPT=sendrecv_implementation.py,NP=12,THREADS=1" < memory_sweep.sh
#   hybrid, 1 x 12:      bsub -env "all,SCRIPT=hybrid_decomb.py,NP=1,THREADS=12" < memory_sweep.sh
#   other sizes:         bsub -env "all,...,N_VALUES=500 600,MAX_ITER_VALUES=100 100" < memory_sweep.sh
# Default N / MAX_ITER are the hybrid_memory_scaling.sh values without N=8 and N=10: with N < NP the
# sendrecv 1D slab split leaves ranks with zero planes and norm() fails on an empty array.
#BSUB -q hpcintro
#BSUB -J memory_sweep
#BSUB -W 00:45
#BSUB -n 24
#BSUB -R "rusage[mem=4GB] span[hosts=1] select[model == XeonE5_2650v4]"
#BSUB -oo Output_memory_sweep_%J.out
#BSUB -eo Output_memory_sweep_%J.err

SCRIPT=${SCRIPT:-sendrecv_implementation.py}
NP=${NP:-12}
THREADS=${THREADS:-1}
read -r -a N_VALUES <<< "${N_VALUES:-12 16 20 24 28 32 48 64 80 96 104 112 120 128 160 200 256 300 400}"
read -r -a MAX_ITER_VALUES <<< "${MAX_ITER_VALUES:-5000 5000 3000 3000 3000 3000 2000 2000 1000 1000 1000 1000 1000 1000 500 500 500 500 500}"
if [ ${#N_VALUES[@]} -ne ${#MAX_ITER_VALUES[@]} ]; then
    echo "N_VALUES and MAX_ITER_VALUES must have the same length" >&2; exit 1
fi

PROJECT_DIR="${LS_SUBCWD:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_DIR"
module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
export PYTHONPATH="$PWD:$PYTHONPATH"

CORES=$(( NP * THREADS ))
export RUN_ID="memory_np${NP}_t${THREADS}_$(date +%Y-%m-%d_%H%M%S)"
RUN_DIR="results/raw/${SCRIPT%.py}/$RUN_ID"
mkdir -p "$RUN_DIR"
echo "$SCRIPT: $NP ranks x $THREADS threads -> $RUN_DIR"

for i in "${!N_VALUES[@]}"; do
    n=${N_VALUES[$i]}
    it=${MAX_ITER_VALUES[$i]}
    csv="$RUN_DIR/np${CORES}_N${n}_iter${it}_tol0_init0_plotFalse.csv"
    echo "=== N=$n MAX_ITER=$it  $(date +%T)"
    # each rank gets THREADS cores of its own, starting at core 0 (12 cores = one socket)
    # LD_PRELOAD: scripts that import mpi4py before numba (e.g. decomb_implementation_sendrecv.py) otherwise
    # segfault in the Numba JIT: libmpi pulls in LSF's liblsf with its own OpenSSL; the system libcrypto must win
    mpirun -np $NP --map-by slot:PE=$THREADS --bind-to core -x RUN_ID -x NUMBA_NUM_THREADS=$THREADS \
        -x LD_PRELOAD=/usr/lib64/libcrypto.so.3 \
        python3 "implementations/$SCRIPT" "$n" "$it" 0 0 False "$csv" 2 1,2 "$THREADS" || echo "ERROR: N=$n failed"
done
echo "Done: $RUN_DIR  $(date +%T)"
