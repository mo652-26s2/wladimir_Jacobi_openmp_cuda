#!/bin/bash
# Executa uma campanha. Submeta com slurm/submit.sh (que define partição e recursos).
#   variáveis (--export): CAMPAIGN, RUN, REPS, ITERS, CMAKE_MODULE, CUDA_MODULE
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -u
cd $SLURM_SUBMIT_DIR
. scripts/setup.sh
OUT=$TRAB/results/$RUN/$CAMPAIGN
REF=$TRAB/ref
mkdir -p $OUT $REF

# Compila no próprio nó (-march=native e arquitetura CUDA da GPU alocada).
B=$TRAB/build-$SLURM_JOB_ID
{ scripts/build.sh Release $B && scripts/build.sh Release $B-float -DJACOBI_FLOAT=ON; } \
    > $OUT/build.log 2>&1 || { echo "falha na compilação"; exit 1; }
BIN=$B/jacobi
BINF=$B-float/jacobi
export NT=${SLURM_CPUS_PER_TASK:-$(nproc)}

{ date; echo "-- nó"; hostname; grep PRETTY_NAME /etc/os-release; uname -r
  echo "-- slurm"; echo "job=$SLURM_JOB_ID partição=$SLURM_JOB_PARTITION cpus=$NT gpus=${CUDA_VISIBLE_DEVICES:-}"
  echo "-- cpu"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|L2|L3"
  echo "-- memória"; free -g | head -2
  echo "-- compiladores"; gcc --version | head -1; cmake --version | head -1
  command -v nvcc && nvcc --version | tail -2
  command -v nvidia-smi && nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,clocks.max.mem --format=csv
  echo "-- env"; echo "REPS=${REPS:-3} ITERS=${ITERS:-1000} OMP_PLACES=$OMP_PLACES"
  grep -E "CUDA:|Jacobi:" $OUT/build.log
} > $OUT/env_info.txt 2>&1
cp slurm/run.sbatch scripts/campaigns.sh $OUT/

$BIN -v seq -n 3 -i 0 -r 1 -w 0 -c none -H | grep '^RESULT,variant' > $OUT/results.csv
. scripts/campaigns.sh
camp_$CAMPAIGN
echo "FIM $(date)" >> $OUT/runs.log
rm -rf $B $B-float
