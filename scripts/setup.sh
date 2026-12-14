# Ambiente comum (fonte: ". scripts/setup.sh", a partir da raiz do repositório).
# Usado no nó de login e nos jobs Slurm. Lê slurm/cluster.env (configuração do cluster).
#   CUDA_HOME     toolkit CUDA (bin/nvcc); vazio = usa o nvcc do PATH, se houver
#   CMAKE_MODULE, CUDA_MODULE  módulos de ambiente opcionais
export TRAB=${TRAB:-$(pwd)}
[ -f $TRAB/slurm/cluster.env ] && . $TRAB/slurm/cluster.env
if command -v module > /dev/null 2>&1; then
    [ -n "${CMAKE_MODULE:-}" ] && module load $CMAKE_MODULE
    [ -n "${CUDA_MODULE:-}" ]  && module load $CUDA_MODULE
fi
if [ -n "${CUDA_HOME:-}" ] && [ -x $CUDA_HOME/bin/nvcc ]; then
    export PATH=$CUDA_HOME/bin:$PATH
    export CUDACXX=$CUDA_HOME/bin/nvcc
fi
export OMP_PLACES=${OMP_PLACES:-cores}
