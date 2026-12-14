#ifndef CONFIG_H
#define CONFIG_H

#include <stdint.h>

typedef struct {
    const char *variant;  /* -v */
    int n;                /* -n  tamanho da matriz (inclui as bordas) */
    int iters;            /* -i  número de iterações */
    int reps, warmup;     /* -r, -w */
    int check;            /* -c  1 = compara com a versão sequencial, 0 = não */
    const char *refdir;   /* -R  cache da referência sequencial */
    double tol;           /* -t  tolerância absoluta (<0: automática) */
    uint64_t seed;        /* -s */
    int first_touch;      /* -F  1/0, -1 = padrão da variante */
    /* OpenMP com bloqueio temporal */
    int tb;               /* -T  iterações por bloco temporal (omp_tb, cuda_tb) */
    int ti, tj;           /* -B  tile ti x tj (omp_tb) */
    /* CUDA */
    int bx, by;           /* -X, -Y  dimensões do bloco de threads */
    int coarsen;          /* -C  pontos por thread (cuda_coarse) */
    int graph;            /* -G  lançamentos por CUDA graph (0 = sem graph) */
    int pinned;           /* -P  registra a memória do host (page-locked) */
    int header;           /* -H */
    int verbose;          /* -a */
    const char *tag;      /* -g */
} cfg_t;

#ifdef __cplusplus
extern "C" {
#endif
void cfg_parse(cfg_t *c, int argc, char **argv);
void cfg_usage(const char *prog);
#ifdef __cplusplus
}
#endif

#endif
