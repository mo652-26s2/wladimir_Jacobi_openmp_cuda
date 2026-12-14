#!/bin/bash
# Submete campanhas. Uso: slurm/submit.sh NOME_RODADA campanha [campanha ...]
#   CPU: cpu_size cpu_threads cpu_numa cpu_tb cpu_float   (ou "cpu")
#   GPU: gpu_size gpu_block gpu_graph gpu_float            (ou "gpu")
# Partições, GPU e CUDA vêm de slurm/cluster.env (sobrescreva por variável de ambiente):
#   CPU_PART, GPU_PART, GPU_GRES, GPU_EXCLUSIVE (1 = --exclusive), GPU_CPUS (8 se não exclusivo)
#   SBATCH_EXTRA  opções extras do sbatch (ex.: "--account=xyz --nodelist=dl-09")
#   REPS (3), ITERS (1000)
# Os jobs rodam em sequência no mesmo nó (todos exclusivos), sem interferência entre si.
set -e
cd "$(dirname "$0")/.."
. slurm/cluster.env
RUN=${1:?informe o nome da rodada}; shift
[ $# -gt 0 ] || { echo "informe as campanhas"; exit 1; }
CAMPS=""
for c in "$@"; do
    case $c in
        cpu) CAMPS+=" cpu_size cpu_threads cpu_numa cpu_tb cpu_float" ;;
        gpu) CAMPS+=" gpu_size gpu_block gpu_graph gpu_float" ;;
        *)   CAMPS+=" $c" ;;
    esac
done

declare -A WALL=( [cpu_size]=02:00:00 [cpu_threads]=04:00:00 [cpu_numa]=01:00:00
                  [cpu_tb]=02:00:00 [cpu_float]=01:00:00
                  [gpu_size]=01:30:00 [gpu_block]=01:30:00 [gpu_graph]=00:30:00 [gpu_float]=00:45:00 )
mkdir -p results/$RUN
EXP="ALL,RUN=$RUN,REPS=${REPS:-3},ITERS=${ITERS:-1000}"
for c in $CAMPS; do
    [ -n "${WALL[$c]:-}" ] || { echo "campanha desconhecida: $c"; exit 1; }
    [ -e results/$RUN/$c/results.csv ] && { echo "results/$RUN/$c já existe"; exit 1; }
    if [[ $c == cpu_* ]]; then
        RES="--partition=$CPU_PART --exclusive"
    else
        RES="--partition=$GPU_PART --gres=$GPU_GRES"
        if [ "$GPU_EXCLUSIVE" = 1 ]; then RES+=" --exclusive"; else RES+=" --cpus-per-task=${GPU_CPUS:-8}"; fi
    fi
    sbatch $RES ${SBATCH_EXTRA:-} --job-name=j_$c --time=${WALL[$c]} \
           --output=results/$RUN/%x-%j.out --export=$EXP,CAMPAIGN=$c slurm/run.sbatch
done
