# Ambiente comum (fonte: ". scripts/setup.sh", a partir da raiz do repositório).
# Usado no nó de login e nos jobs Slurm. Variáveis opcionais:
#   CMAKE_MODULE  módulo do CMake (vazio = usa o cmake do PATH)
#   CUDA_MODULE   módulo do CUDA (vazio = usa o nvcc do PATH, se houver)
export TRAB=${TRAB:-$(pwd)}
if command -v module > /dev/null 2>&1; then
    [ -n "${CMAKE_MODULE:-}" ] && module load $CMAKE_MODULE
    [ -n "${CUDA_MODULE:-}" ]  && module load $CUDA_MODULE
fi
export OMP_PLACES=${OMP_PLACES:-cores}
