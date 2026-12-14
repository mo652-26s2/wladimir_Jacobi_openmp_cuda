#!/bin/bash
# Teste de corretude (desenvolvimento): Debug e Release, tamanhos pequenos e ímpares,
# nº de iterações par/ímpar/zero, várias contagens de threads, tiles e blocos.
# Exige igualdade bit a bit (-t 0) com a versão sequencial.
#   scripts/test_local.sh            (variantes CUDA são testadas se compiladas)
set -u
cd "$(dirname "$0")/.."
TRAB=$(pwd)
fails=0
check() {
    if ! "$@" -r 1 -w 0 -t 0 > /tmp/jacobi_test.out 2>&1; then
        echo "FALHOU: $*"; grep -E "verif|CUDA|erro" /tmp/jacobi_test.out; fails=$((fails + 1))
    fi
}
for TYPE in Debug Release; do
    B=$TRAB/build-test-$TYPE
    scripts/build.sh $TYPE $B > /tmp/jacobi_build.log 2>&1 || { cat /tmp/jacobi_build.log; exit 1; }
    J=$B/jacobi
    has_cuda=0; $J -l | grep -q "cuda_naive.*não compilada" || has_cuda=1
    for n in 3 4 17 130 301; do
        for it in 0 1 7 10; do
            for th in 1 3; do
                for v in seq omp_naive omp; do OMP_NUM_THREADS=$th check $J -v $v -n $n -i $it; done
                for T in 1 2 5; do for tile in 1x1 3x7 64x512; do
                    OMP_NUM_THREADS=$th check $J -v omp_tb -n $n -i $it -T $T -B $tile
                done; done
            done
            [ $has_cuda = 1 ] || continue
            for blk in "32 8" "7 3" "16 16"; do
                set -- $blk
                check $J -v cuda_naive  -n $n -i $it -X $1 -Y $2
                check $J -v cuda_shared -n $n -i $it -X $1 -Y $2
                for C in 1 3 8; do check $J -v cuda_coarse -n $n -i $it -X $1 -Y $2 -C $C; done
                check $J -v cuda_naive -n $n -i $it -X $1 -Y $2 -G 4
            done
            for blk in "32 32" "16 8" "9 11"; do
                set -- $blk
                for T in 1 2 3 4; do
                    [ $(( $1 - 2 * T )) -ge 1 ] && [ $(( $2 - 2 * T )) -ge 1 ] || continue
                    check $J -v cuda_tb -n $n -i $it -X $1 -Y $2 -T $T
                    check $J -v cuda_tb -n $n -i $it -X $1 -Y $2 -T $T -G 2 -P
                done
            done
        done
    done
    echo "$TYPE: cuda=$has_cuda falhas acumuladas=$fails"
done
[ $fails = 0 ] && echo "OK: todos os testes passaram" || { echo "$fails falhas"; exit 1; }
