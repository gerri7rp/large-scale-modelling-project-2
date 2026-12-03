#!/bin/bash
#BSUB -q hpcintro
#BSUB -J profile_hybrid
#BSUB -W 01:00
#BSUB -n 24
#BSUB -R "rusage[mem=4GB] span[hosts=1] select[model == XeonE5_2650v4]"
#BSUB -oo Output_profile_hybrid_%J.out
#BSUB -eo Output_profile_hybrid_%J.err

CORES=${1:-24}
N=${2:-${N:-300}}
MAX_ITER=${3:-${MAX_ITER:-400}}   # or: bsub -env "all,MAX_ITER=4000" < profile_hybrid.sh
THREADS_PER_RANK=${THREADS_PER_RANK:-4}   # override at submit: bsub -env "all,THREADS_PER_RANK=1" < profile_hybrid.sh
TOLERANCE=1e-9
INIT_VALUE=0
DECOMB_DIM=2
DECOMB_AXES=1,2
SCRIPT=${SCRIPT:-implementations/hybrid_decomb.py}   # override: bsub -env "all,SCRIPT=implementations/hybrid_decomb_ysplit.py" < profile_hybrid.sh
STEM=$(basename "$SCRIPT" .py)

if (( CORES % THREADS_PER_RANK != 0 )); then
    echo "CORES ($CORES) must be a multiple of THREADS_PER_RANK ($THREADS_PER_RANK)" >&2
    exit 1
fi
NP=$(( CORES / THREADS_PER_RANK ))

RUN=results/profile/$(date +%Y%m%d-%H%M%S)_${STEM}_np${NP}x${THREADS_PER_RANK}
export MPIP="-d -f $RUN"
export RUN_ID="profile-${STEM}-np${NP}x${THREADS_PER_RANK}-N$N"

# Inside an LSF job this script runs from a copy in ~/.lsbatch, so use the submit directory
PROJECT_DIR="${LS_SUBCWD:-$(cd "$(dirname "$0")" && pwd)}"
cd "$PROJECT_DIR"

# myload is a .bashrc function and is not visible inside scripts, so load the modules here
module load matplotlib/3.10.3-numpy-2.3.1-python-3.12.11
module load mpi4py/4.0.3-python-3.12.11-openmpi-5.0.8
module load mpiP
mkdir -p $RUN

# The program runs with the MODULE python: numba is installed in ~/.local, which the
# .venv cannot see (include-system-site-packages = false). Grab it before activating the venv.
PY=$(command -v python3)

# The uv venv (Python 3.12) is only used for the tools: gprof2dot, pandas (compare_ranks), tuna, snakeviz
source "$PROJECT_DIR/.venv/bin/activate"

# NP ranks x THREADS_PER_RANK Numba threads, each rank pinned to its own block of cores
MPI_LAYOUT=(-np $NP --map-by slot:PE=$THREADS_PER_RANK --bind-to core --report-bindings
            -x NUMBA_NUM_THREADS=$THREADS_PER_RANK -x OMP_NUM_THREADS=$THREADS_PER_RANK -x RUN_ID)
ARGS=("$N" "$MAX_ITER" "$TOLERANCE" "$INIT_VALUE" false)
echo "Profiling $SCRIPT: $NP ranks x $THREADS_PER_RANK threads, N=$N, MAX_ITER=$MAX_ITER"

# 1) cProfile, one .prof per rank. Only the main Python thread is profiled: the time the
#    Numba worker threads spend shows up as the call to jacobi_iteration.
mpirun "${MPI_LAYOUT[@]}" "$PY" -c '
import os, sys, runpy
import numba  # must come before mpi4py
out = sys.argv[1].replace("RANK", os.environ["OMPI_COMM_WORLD_RANK"])
sys.argv = ["cProfile", "-o", out] + sys.argv[2:]
runpy.run_module("cProfile", run_name="__main__")
' "$RUN/rank_RANK.prof" "$SCRIPT" "${ARGS[@]}" "$RUN/results_cprofile.csv" "$DECOMB_DIM" "$DECOMB_AXES" "$THREADS_PER_RANK"
if [ ! -f "$RUN/rank_0.prof" ]; then
    echo "ERROR: profiling failed, $RUN/rank_0.prof was not written (not enough cores? submit with: bsub < profile_hybrid.sh)" >&2
    exit 1
fi
echo "Saved to $RUN"

# 2) mpiP: MPI time per call site, written as a .mpiP report into $RUN
#    LD_PRELOAD loads libmpi at startup, and libmpi pulls in LSF's liblsf.so, which contains
#    its own copy of OpenSSL (EVP_* symbols). Numba hashes with Python's hashlib while compiling,
#    hits LSF's copy and segfaults. Preloading the system libcrypto first makes hashlib use it.
mpirun "${MPI_LAYOUT[@]}" -x LD_PRELOAD=/usr/lib64/libcrypto.so.3:$MPIP_DIR/lib/libmpiP.so -x MPIP "$PY" -c '
import sys, runpy
import numba  # must come before mpi4py
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
' "$SCRIPT" "${ARGS[@]}" "$RUN/results_mpip.csv" "$DECOMB_DIM" "$DECOMB_AXES" "$THREADS_PER_RANK"


gprof2dot -f pstats $RUN/rank_0.prof | dot -Tpng -o $RUN/callgraph_rank_0.png   # call graph
python utils/compare_ranks.py $RUN                                                     # cross-rank plot

# In a batch job nobody can connect to the viewers, so stop here and view the result later
if [ -n "${LSB_JOBID:-}" ] && [ "${LSB_INTERACTIVE:-}" != "Y" ]; then
    echo "Done: $RUN"
    echo "View on the login node:  source .venv/bin/activate && snakeviz -s $RUN/rank_0.prof   (or: tuna $RUN/rank_0.prof)"
    exit 0
fi

# Servers (no browser on the cluster). Ports are picked free because the login node is shared.
free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }
TUNA_PORT=$(free_port)
SNAKE_PORT=$(free_port)
echo "From your laptop: ssh -L $TUNA_PORT:localhost:$TUNA_PORT -L $SNAKE_PORT:localhost:$SNAKE_PORT $(hostname)"
echo "  tuna     http://localhost:$TUNA_PORT"
echo "  snakeviz http://localhost:$SNAKE_PORT  (Ctrl+C to quit)"
tuna --no-browser --port $TUNA_PORT $RUN/rank_0.prof > /dev/null &
trap "kill $!" EXIT
snakeviz -s -H 127.0.0.1 -p $SNAKE_PORT $RUN/rank_0.prof
