# Campanhas de experimentos (fonte: ". scripts/campaigns.sh"; chamadas por slurm/run.sbatch).
# Requer: BIN (binário double), OUT (diretório de saída), REF (cache da referência).
# Opcional: BINF (binário float), REPS (3), ITERS (1000), NT/NTHW, SIZES, NBIG.
REPS=${REPS:-3}
ITERS=${ITERS:-1000}
# NT: núcleos físicos (threads "cheias"); NTHW: threads de hardware (com hyperthreading)
NTHW=${NTHW:-$(nproc)}
NT=${NT:-$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)}
[ "$NT" -gt 0 ] 2>/dev/null || NT=$NTHW
SIZES=${SIZES:-"512 1024 2048 4096 8192 16384"}
NBIG=${NBIG:-8192}        # tamanho usado nas varreduras de parâmetros

# J "VAR=x VAR2=y" [binário] -- argumentos do jacobi
J() {
    local envs=$1; shift
    local bin=$BIN
    [ "$1" = float ] && { bin=$BINF; shift; }
    echo "+ $envs $(basename $bin) $*" >> $OUT/runs.log
    env $envs $bin -r $REPS -w 1 -i $ITERS -R $REF "$@" > $OUT/last.out 2>&1
    local rc=$?
    cat $OUT/last.out >> $OUT/runs.log
    grep '^RESULT' $OUT/last.out | grep -v '^RESULT,variant' >> $OUT/results.csv
    [ $rc -ne 0 ] && echo "!! rc=$rc" >> $OUT/runs.log
    return 0
}
OMPALL="OMP_NUM_THREADS=$NT OMP_PROC_BIND=spread"

# ------------------------------------------------------------------------ CPU
# Tempo x tamanho: todas as versões CPU com o nó inteiro (seq só até NBIG).
camp_cpu_size() {
    for n in $SIZES; do
        [ $n -le $NBIG ] && J "OMP_NUM_THREADS=1" -v seq -n $n -w 0 -g size
        for v in omp_naive omp omp_tb copy_omp; do J "$OMPALL" -v $v -n $n -g size; done
    done
}

# Escalabilidade com o número de threads (forte), binding close e spread.
camp_cpu_threads() {
    for n in 2048 $NBIG; do
        for t in $(printf "%s\n" 1 2 4 8 16 32 64 $NT $NTHW | sort -nu); do
            [ $t -gt $NTHW ] && continue
            for b in close spread; do
                [ $t = 1 ] && [ $b = spread ] && continue      # idêntico a close
                for v in omp_naive omp omp_tb copy_omp; do
                    J "OMP_NUM_THREADS=$t OMP_PROC_BIND=$b" -v $v -n $n -g threads_$b
                done
            done
        done
    done
}

# Ablação: first touch e binding (sem binding = OMP_PROC_BIND=false).
camp_cpu_numa() {
    for b in false close spread; do
        for ft in 0 1; do
            for v in omp_naive omp omp_tb; do
                J "OMP_NUM_THREADS=$NT OMP_PROC_BIND=$b" -v $v -n $NBIG -F $ft -g numa_$b
            done
        done
    done
}

# Bloqueio temporal: T x tile.
camp_cpu_tb() {
    for n in 4096 $NBIG; do
        for T in 1 2 4 8 16; do
            for tile in 32x256 64x512 128x1024 256x256 16x2048; do
                J "$OMPALL" -v omp_tb -n $n -T $T -B $tile -g tb
            done
        done
    done
}

# Precisão simples (binário float): efeito de metade dos bytes por ponto.
camp_cpu_float() {
    for n in 2048 $NBIG; do
        for v in omp omp_tb copy_omp; do
            J "$OMPALL" float -v $v -n $n -g float
            J "$OMPALL"       -v $v -n $n -g float
        done
    done
}

# ------------------------------------------------------------------------ GPU
camp_gpu_size() {
    for n in $SIZES; do
        for v in cuda_naive cuda_shared cuda_coarse cuda_tb copy_cuda; do J "" -v $v -n $n -g size; done
        J "" -v cuda_naive -n $n -G 100 -g size_graph
        J "" -v cuda_naive -n $n -P -g size_pinned
    done
}

# Dimensões do bloco (naive e shared), fator de coarsening, T do bloqueio temporal.
camp_gpu_block() {
    for blk in 32x1 32x2 32x4 32x8 32x16 32x32 64x4 64x8 128x2 128x4 256x1 256x4 16x16 8x8; do
        bx=${blk%x*}; by=${blk#*x}
        J "" -v cuda_naive  -n $NBIG -X $bx -Y $by -g block
        J "" -v cuda_shared -n $NBIG -X $bx -Y $by -g block
    done
    for blk in 32x4 32x8 64x4 128x2; do
        bx=${blk%x*}; by=${blk#*x}
        for C in 1 2 4 8 16 32; do J "" -v cuda_coarse -n $NBIG -X $bx -Y $by -C $C -g coarse; done
    done
    for blk in 32x32 64x16 32x16 128x8; do
        bx=${blk%x*}; by=${blk#*x}
        for T in 1 2 3 4 6; do
            [ $((by - 2 * T)) -ge 2 ] && J "" -v cuda_tb -n $NBIG -X $bx -Y $by -T $T -g tb
        done
    done
}

# Overhead de lançamento: CUDA graphs em matrizes pequenas.
camp_gpu_graph() {
    for n in 128 256 512 1024 2048; do
        for G in 0 2 10 50 200; do J "" -v cuda_naive -n $n -G $G -g graph; done
        J "" -v cuda_tb -n $n -G 50 -g graph
    done
}

camp_gpu_float() {
    for n in 2048 $NBIG; do
        for v in cuda_naive cuda_coarse cuda_tb copy_cuda; do
            J "" float -v $v -n $n -g float
            J ""       -v $v -n $n -g float
        done
    done
}
