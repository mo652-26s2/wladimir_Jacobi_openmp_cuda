#!/bin/bash
# Compilação + teste de corretude completo (scripts/test_local.sh, Debug e Release).
# Com GPU (partição/CUDA de slurm/cluster.env):
#   sbatch -p p5000 --gres=gpu:1 slurm/build.sbatch
# Só CPU:
#   sbatch -p p5000 slurm/build.sbatch
#SBATCH --job-name=j_build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=j_build-%j.out

cd $SLURM_SUBMIT_DIR
. scripts/setup.sh
hostname
command -v nvidia-smi > /dev/null && nvidia-smi -L
command -v nvcc > /dev/null && nvcc --version | tail -2
JOBS=4 scripts/test_local.sh
