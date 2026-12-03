#!/bin/bash
#BSUB -q hpcintro
#BSUB -J hybrid_weak_scaling
#BSUB -W 04:00
#BSUB -n 72
#BSUB -R "rusage[mem=4GB] span[ptile=24] select[model == XeonE5_2650v4]"
#BSUB -oo Output_hybrid_weak_%J.out
#BSUB -eo Output_hybrid_weak_%J.err
#

set -uo pipefail

module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8

PROJECT_DIR="${LS_SUBCWD:-$PWD}"   # LSF sets LS_SUBCWD to the directory bsub was run from
cd "$PROJECT_DIR"
if ! python3 -c 'import numba' >/dev/null 2>&1; then
    echo "Numba is not available to the module Python; install it with python3 -m pip install --user numba." >&2
    exit 1
fi

export OPENBLAS_NUM_THREADS=1

SCRIPT=${SCRIPT:-implementations/hybrid_decomb.py}   # override: bsub -env "all,SCRIPT=..." < hybrid_weak_scaling_submit.sh
CORE_COUNTS=(1 2 3 4 8 12 16 24 32 48 72)
THREADS_PER_RANK=${THREADS_PER_RANK:-4}   # override: bsub -env "all,THREADS_PER_RANK=12" < hybrid_weak_scaling_submit.sh
                                          # should divide 12 (cores per chip); core counts not divisible by it are skipped
WEAK_N=300
MAX_ITER=400
TOLERANCE=1e-9
INIT_VALUE=0
DECOMB_DIM=2
DECOMB_AXES=1,2
CSV_PATH="$PROJECT_DIR/results/weak_scaling_hybrid_decomb.csv"
mkdir -p "$PROJECT_DIR/results"
export RUN_ID="${RUN_ID:-hybrid-weak-${LSB_JOBID:-manual}}"

FAILED=0
for cores in "${CORE_COUNTS[@]}"; do
    threads=$(( cores < THREADS_PER_RANK ? cores : THREADS_PER_RANK ))
    if (( cores % threads != 0 )); then
        echo "Skipping $cores cores: not divisible by $threads threads per rank" >&2
        continue
    fi
    ranks=$(( cores / threads ))
    N=$(python3 -c 'import sys; print(round(int(sys.argv[1]) * int(sys.argv[2]) ** (1 / 3)))' "$WEAK_N" "$cores")

    echo "Running $SCRIPT on $cores cores: $ranks ranks x $threads threads, N=$N"
    if ! mpirun -np "$ranks" --map-by "slot:PE=$threads" --bind-to core --report-bindings \
            -x NUMBA_NUM_THREADS="$threads" -x OMP_NUM_THREADS="$threads" -x RUN_ID \
            python3 "$SCRIPT" \
            "$N" "$MAX_ITER" "$TOLERANCE" "$INIT_VALUE" false "$CSV_PATH" \
            "$DECOMB_DIM" "$DECOMB_AXES" "$threads"; then
        echo "ERROR: run with $cores cores failed" >&2
        FAILED=$((FAILED + 1))
    fi
done

echo "Done. Failed runs: $FAILED. Results: $CSV_PATH"
exit $(( FAILED > 0 ))
