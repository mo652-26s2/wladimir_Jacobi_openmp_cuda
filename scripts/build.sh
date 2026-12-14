#!/bin/bash
# Compila. Uso: scripts/build.sh [Release|Debug] [diretório] [opções extras do CMake]
#   Release (padrão): medições, -O3 -march=native -> compile no nó onde vai rodar.
#   Debug: desenvolvimento (-O0 -g; CUDA com -G).
#   ex.: scripts/build.sh Release build-float -DJACOBI_FLOAT=ON
#        scripts/build.sh Release build -DCMAKE_CUDA_ARCHITECTURES=80 -DJACOBI_PTXAS_VERBOSE=ON
set -e
TRAB=${TRAB:-$(cd "$(dirname "$0")/.." && pwd)}
TYPE=${1:-Release}
DIR=${2:-$TRAB/build}
shift $(( $# < 2 ? $# : 2 ))
cmake -S $TRAB -B $DIR -DCMAKE_BUILD_TYPE=$TYPE -DCMAKE_C_COMPILER=${CC:-gcc} "$@"
cmake --build $DIR -j ${JOBS:-8}
echo "binário: $DIR/jacobi"
$DIR/jacobi -l
