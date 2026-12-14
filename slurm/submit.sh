#!/bin/bash
# Submete campanhas. Uso: slurm/submit.sh NOME_RODADA campanha [campanha ...]
#   CPU: cpu_size cpu_threads cpu_numa cpu_tb cpu_float   (ou "cpu")
#   GPU: gpu_size gpu_block gpu_graph gpu_float            (ou "gpu")
# Recursos (variáveis de ambiente):
#   CPU_PART   partição dos jobs CPU (obrigatória para campanhas cpu_*)
#   CPU_CPUS   núcleos do nó CPU (padrão: todos; o job usa --exclusive)
#   GPU_PART   partição dos jobs GPU (obrigatória para campanhas gpu_*)
#   GPU_GRES   recurso de GPU (padrão gpu:1), GPU_CPUS (padrão 8)
#   SBATCH_EXTRA  opções extras do sbatch (ex.: "--account=xyz --qos=abc")
#   CMAKE_MODULE, CUDA_MODULE  módulos a carregar nos jobs
#   REPS (3), ITERS (1000)
set -e
cd "$(dirname "$0")/.."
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

declare -A WALL=( [cpu_size]=01:00:00 [cpu_threads]=02:00:00 [cpu_numa]=00:30:00
                  [cpu_tb]=01:00:00 [cpu_float]=00:30:00
                  [gpu_size]=01:00:00 [gpu_block]=00:40:00 [gpu_graph]=00:20:00 [gpu_float]=00:30:00 )
mkdir -p results/$RUN
EXP="ALL,RUN=$RUN,REPS=${REPS:-3},ITERS=${ITERS:-1000},CMAKE_MODULE=${CMAKE_MODULE:-},CUDA_MODULE=${CUDA_MODULE:-}"
for c in $CAMPS; do
    [ -n "${WALL[$c]:-}" ] || { echo "campanha desconhecida: $c"; exit 1; }
    [ -e results/$RUN/$c/results.csv ] && { echo "results/$RUN/$c já existe"; exit 1; }
    if [[ $c == cpu_* ]]; then
        RES="--partition=${CPU_PART:?defina CPU_PART} --exclusive"
        [ -n "${CPU_CPUS:-}" ] && RES+=" --cpus-per-task=$CPU_CPUS"
    else
        RES="--partition=${GPU_PART:?defina GPU_PART} --gres=${GPU_GRES:-gpu:1} --cpus-per-task=${GPU_CPUS:-8}"
    fi
    sbatch $RES ${SBATCH_EXTRA:-} --job-name=j_$c --time=${WALL[$c]} \
           --output=results/$RUN/%x-%j.out --export=$EXP,CAMPAIGN=$c slurm/run.sbatch
done
