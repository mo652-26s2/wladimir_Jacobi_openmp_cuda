#!/bin/bash
# Compilação + teste de corretude completo (scripts/test_local.sh) em um nó.
#   CPU: sbatch --partition=<p> slurm/build.sbatch
#   GPU: sbatch --partition=<p> --gres=gpu:1 --export=ALL,CUDA_MODULE=<módulo> slurm/build.sbatch
#SBATCH --job-name=j_build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=j_build-%j.out

cd $SLURM_SUBMIT_DIR
. scripts/setup.sh
hostname
command -v nvidia-smi && nvidia-smi -L
scripts/test_local.sh
