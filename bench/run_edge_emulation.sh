#!/usr/bin/env bash
# Approximate a Jetson Orin NX 16 GB on this workstation (see edge_emulation.py).
#
# Before running, as root (undo commands at the bottom):
#   sudo nvidia-smi -lgc 915,915                     # GPU clock ~ Orin NX 918 MHz
#   sudo nvidia-smi -lmc <MHz>,<MHz>                 # memory clock step, see below
#   sudo cpupower -c 16-23 frequency-set -u 2000MHz  # E-cores at 2.0 GHz
#
# Usage: bench/run_edge_emulation.sh <tag> [gpu|cpu|both]
# The tag names this run in results/edge_emulation.json (e.g. mem810).
set -euo pipefail
TAG=${1:?tag}
PART=${2:-both}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
E_CORES=16-23                     # the i7-13700K's 8 efficiency cores

cd "$HERE"
if [[ $PART == gpu || $PART == both ]]; then
    # NVIDIA MPS lets a process use only a share of the SMs: 8% of 100 = 8 SMs.
    export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/fastgn-mps/pipe}
    export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/fastgn-mps/log}
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    started=0
    if ! echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; then
        nvidia-cuda-mps-control -d
        started=1
    fi
    CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=8 taskset -c $E_CORES "$PY" edge_emulation.py gpu "$TAG-gpu"
    if [[ $started == 1 ]]; then echo quit | nvidia-cuda-mps-control; fi
fi
if [[ $PART == cpu || $PART == both ]]; then
    CUDA_VISIBLE_DEVICES= taskset -c $E_CORES "$PY" edge_emulation.py cpu "$TAG-cpu"
fi

# Undo afterwards:
#   sudo nvidia-smi -rgc; sudo nvidia-smi -rmc
#   sudo cpupower -c 16-23 frequency-set -u 4200MHz
