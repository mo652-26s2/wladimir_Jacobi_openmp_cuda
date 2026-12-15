# Trabalho 3 — Jacobi 2D com OpenMP e CUDA

Um único executável, `jacobi`, com todas as versões (`-v`, lista com `-l`):

| variante      | descrição |
|---------------|-----------|
| `seq`         | sequencial, ponteiros trocados a cada iteração (referência) |
| `omp_naive`   | OpenMP inicial: `parallel for` dentro do laço de iterações (fork/join por iteração), inicialização serial |
| `omp`         | região paralela única, `omp for schedule(static)`, laço interno `simd`/`restrict`, first touch paralelo |
| `omp_tb`      | bloqueio temporal (overlapped tiling): tiles `-B ti×tj` avançam `-T` iterações em buffers privados na cache |
| `cuda_naive`  | 1 thread por ponto, memória global, bloco `-X × -Y` |
| `cuda_shared` | tile `(X+2)×(Y+2)` em memória compartilhada |
| `cuda_coarse` | cada thread calcula `-C` pontos de uma coluna; cima/centro reaproveitados em registradores |
| `cuda_tb`     | bloqueio temporal: `-T` iterações por kernel em memória compartilhada (bloco inclui halo de T) |
| `copy_omp`, `copy_cuda` | cópia `a → b` com o mesmo tráfego do Jacobi: teto de banda medido |

Opções CUDA comuns a todas as variantes: `-G L` (L lançamentos capturados em um CUDA graph)
e `-P` (memória do host page-locked). Precisão: `double` (padrão) ou `float` (`-DJACOBI_FLOAT=ON`).

## Problema

Matriz N×N (bordas incluídas), valores iniciais determinísticos em [0,1) gerados por hash
de (seed, i, j) — iguais em qualquer versão e independentes da ordem de inicialização.
Bordas constantes; cada iteração faz `u'(i,j) = ((u(i-1,j) + u(i+1,j)) + (u(i,j-1) + u(i,j+1))) · 0.25`
nos (N−2)² pontos internos, com dois buffers.

## Validação

Toda execução (salvo `-c none`) compara **todos os elementos** com a versão sequencial
(calculada ou lida do cache `-R DIR`) e informa o maior erro absoluto e relativo.
Critério: |x − r| ≤ tol em todos os elementos, com `tol = 4·k·u` (k iterações, u = eps/2):
os valores ficam em [0,1), a iteração de Jacobi não amplia erros na norma do máximo e cada
passo introduz no máximo ~4u de arredondamento (3 somas e 1 produto). A ordem das operações é a
mesma em todas as versões e não há padrão `a·b + c` (FMA não muda nada); sem `-ffast-math`,
espera-se erro **zero** — o que os testes confirmam (`-t 0`). O programa imprime
`# verificacao: OK|FALHOU ...` e retorna 2 em caso de falha.

## Métricas

`t_comp` (só o laço de iterações; CUDA medido com eventos), `t_total` (CUDA: + cópias
H2D/D2H), `glups` = (N−2)²·iters / t_comp / 10⁹ e `gbs` = glups · 2·sizeof(real)
(tráfego mínimo: ler e escrever cada ponto uma vez). Nas versões com bloqueio temporal o
`gbs` "efetivo" pode passar a banda física — é justamente o ganho.

## Uso

```
jacobi -v VARIANTE [-n N] [-i ITERS] [-r REPS] [-w WARMUP] [-c ref|none] [-R DIR] [-t TOL]
       [-F 0|1] [-T TB] [-B TIxTJ] [-X BX] [-Y BY] [-C COARSEN] [-G L] [-P] [-g TAG] [-H] [-a]
```
Saída: linhas `RESULT,...` (CSV; `-H` imprime o cabeçalho) e linhas `#` informativas
(GPU, threads, binding, verificação).

## Compilação

```bash
scripts/build.sh Release build                      # CPU + CUDA (se houver nvcc)
scripts/build.sh Release build-float -DJACOBI_FLOAT=ON
scripts/build.sh Debug build-dbg                    # desenvolvimento
# CMake ≥ 3.18, gcc com OpenMP; CUDA opcional (arquitetura: native, ou -DCMAKE_CUDA_ARCHITECTURES=80)
```

## Testes (desenvolvimento)

```bash
scripts/test_local.sh     # Debug e Release; N pequenos/ímpares, iters 0/1/ímpar/par,
                          # threads, tiles, blocos, T, graphs; exige igualdade bit a bit
```

## Experimentos no cluster (Slurm)

A configuração do cluster fica em `slurm/cluster.env` (partições, GPU, `CUDA_HOME`); hoje:
nó dl-09 (partição `p5000`), 2× Xeon Gold 6130 + Quadro P5000, CUDA 12.8.

```bash
git clone git@github.com:mo652-26s2/wladimir_Jacobi_openmp_cuda.git && cd wladimir_Jacobi_openmp_cuda
sbatch -p p5000 --gres=gpu:1 slurm/build.sbatch     # testes de corretude CPU + CUDA (j_build-*.out)
slurm/submit.sh r1 cpu                              # campanhas CPU (nó exclusivo, em sequência)
slurm/submit.sh r1 gpu                              # campanhas GPU
squeue -u $USER
python3 analysis/analyze.py results/r1 -o analysis/out   # figuras e tabelas
python3 analysis/report_tables.py                        # tabelas LaTeX do relatório
cd relatorio && latexmk -pdf relatorio.tex               # relatorio/relatorio.pdf
```
Variáveis do `slurm/submit.sh`: `CPU_PART`, `GPU_PART`, `GPU_GRES`, `GPU_EXCLUSIVE`,
`SBATCH_EXTRA` (conta, `--nodelist`), `REPS`, `ITERS`. As campanhas usam `NT` = núcleos
físicos como "nó inteiro" e incluem as threads de hardware (hyperthreading) na varredura de threads.

| campanha      | o que varia |
|---------------|-------------|
| `cpu_size`    | N = 512…16384; seq (até 8192), omp_naive, omp, omp_tb, copy_omp; nó inteiro |
| `cpu_threads` | N = 2048, 8192; threads 1 … núcleos físicos … threads de hardware; OMP_PROC_BIND close e spread |
| `cpu_numa`    | first touch serial × paralelo; OMP_PROC_BIND false/close/spread |
| `cpu_tb`      | omp_tb: T = 1…16 × tiles |
| `cpu_float`   | float × double |
| `gpu_size`    | N = 512…16384; todas as variantes CUDA; graph; pinned |
| `gpu_block`   | blocos (naive/shared), C (coarse), T e bloco (tb) |
| `gpu_graph`   | N pequenos × lançamentos por graph |
| `gpu_float`   | float × double |

Resultados em `results/<rodada>/<campanha>/{results.csv,runs.log,env_info.txt,build.log}`;
a referência sequencial fica em `ref/` (compartilhada entre jobs). Cada job recompila no
próprio nó.

## Estrutura

```
src/main.c          variantes, medição, saída CSV
src/config.c        linha de comando
src/grid.c          alocação alinhada, inicialização determinística (first touch opcional)
src/jacobi_cpu.c    seq, omp_naive, omp, omp_tb, copy_omp
src/jacobi_cuda.cu  kernels CUDA, graphs, transferências
src/verify.c        referência (com cache) e comparação elemento a elemento
scripts/            setup.sh, build.sh, test_local.sh, campaigns.sh
slurm/              cluster.env, build.sbatch, run.sbatch, submit.sh
analysis/analyze.py tabelas (CSV/LaTeX) e figuras -> analysis/out
analysis/report_tables.py  tabelas do relatório -> analysis/out/tex
results/r1/         resultados brutos da rodada usada no relatório (dl-09)
relatorio/          relatorio.tex e relatorio.pdf
```
