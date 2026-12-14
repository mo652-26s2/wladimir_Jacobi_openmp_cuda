/* Jacobi 2D: versões sequencial, OpenMP e CUDA em um único executável.
 * Saída: linhas "RESULT,..." (CSV) e linhas "#" informativas. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <omp.h>

#include "config.h"
#include "grid.h"
#include "jacobi.h"
#include "jacobi_cpu.h"
#include "verify.h"
#ifdef JACOBI_HAVE_CUDA
#include "jacobi_cuda.h"
#endif

typedef real *(*cpu_fn)(const cfg_t *, real *, real *, jtimes_t *);

static const struct variant {
    const char *name;
    cpu_fn      fn;        /* NULL: variante CUDA */
    int         ft;        /* first touch paralelo por padrão */
    int         copy;      /* referência de banda (não é validada) */
    const char *desc;
} VARIANTS[] = {
    { "seq",         jacobi_seq,       0, 0, "sequencial (referência)" },
    { "omp_naive",   jacobi_omp_naive, 0, 0, "OpenMP inicial: parallel for por iteração" },
    { "omp",         jacobi_omp,       1, 0, "OpenMP: região única, simd, first touch" },
    { "omp_tb",      jacobi_omp_tb,    1, 0, "OpenMP: bloqueio temporal (-T, -B)" },
    { "copy_omp",    copy_omp,         1, 1, "OpenMP: cópia (banda de memória)" },
    { "cuda_naive",  NULL,             1, 0, "CUDA: 1 thread por ponto, memória global" },
    { "cuda_shared", NULL,             1, 0, "CUDA: tile em memória compartilhada" },
    { "cuda_coarse", NULL,             1, 0, "CUDA: C pontos por thread (registradores)" },
    { "cuda_tb",     NULL,             1, 0, "CUDA: bloqueio temporal em memória compartilhada" },
    { "copy_cuda",   NULL,             1, 1, "CUDA: cópia (banda de memória)" },
};
#define NVAR (int)(sizeof VARIANTS / sizeof VARIANTS[0])

static const char *HEADER =
    "RESULT,variant,real,n,iters,threads,first_touch,tb,ti,tj,bx,by,coarsen,graph,pinned,"
    "rep,t_total,t_comp,t_h2d,t_d2h,glups,gbs,max_abs,max_rel,n_bad,ok,tag";

int main(int argc, char **argv)
{
    cfg_t c;
    cfg_parse(&c, argc, argv);

    if (!strcmp(c.variant, "list")) {
        for (int k = 0; k < NVAR; k++)
            printf("%-12s %s%s\n", VARIANTS[k].name, VARIANTS[k].desc,
#ifdef JACOBI_HAVE_CUDA
                   ""
#else
                   VARIANTS[k].fn ? "" : "  [não compilada: sem CUDA]"
#endif
            );
        return 0;
    }

    const struct variant *V = NULL;
    for (int k = 0; k < NVAR; k++)
        if (!strcmp(c.variant, VARIANTS[k].name)) V = &VARIANTS[k];
    if (!V) { fprintf(stderr, "variante desconhecida: %s (-l lista)\n", c.variant); return 1; }
    const int gpu = V->fn == NULL;
#ifndef JACOBI_HAVE_CUDA
    if (gpu) { fprintf(stderr, "%s: compilado sem CUDA\n", V->name); return 1; }
#endif

    /* resolve os padrões para que a saída registre os valores efetivos */
    if (c.first_touch < 0) c.first_touch = V->ft;
    const int is_tb = !strcmp(V->name, "omp_tb") || !strcmp(V->name, "cuda_tb");
    if (c.tb <= 0) c.tb = is_tb ? (gpu ? 2 : 4) : 0;
    if (!is_tb) c.tb = 0;
    if (strcmp(V->name, "omp_tb")) c.ti = c.tj = 0;
    if (gpu) {
        if (c.bx <= 0) c.bx = 32;
        if (c.by <= 0) c.by = strcmp(V->name, "cuda_tb") ? 8 : 32;
    } else {
        c.bx = c.by = 0;
        c.graph = c.pinned = 0;
    }
    if (strcmp(V->name, "cuda_coarse")) c.coarsen = 0;
    const double tol = c.tol >= 0 ? c.tol : tol_default(c.iters);
    const int threads = omp_get_max_threads();

    char host[256] = "";
    gethostname(host, sizeof host);
    const char *bind = getenv("OMP_PROC_BIND"), *places = getenv("OMP_PLACES");
    printf("# jacobi variante=%s real=%s N=%d iters=%d reps=%d warmup=%d host=%s threads=%d "
           "OMP_PROC_BIND=%s OMP_PLACES=%s first_touch=%d tol=%.3g\n",
           V->name, REAL_NAME, c.n, c.iters, c.reps, c.warmup, host, threads,
           bind ? bind : "-", places ? places : "-", c.first_touch, tol);
#ifdef JACOBI_HAVE_CUDA
    if (gpu) {
        char info[512];
        cuda_describe(info, sizeof info);
        printf("# %s\n", info);
    }
#endif
    fflush(stdout);

    real *u = grid_alloc(c.n);
    real *v = gpu ? NULL : grid_alloc(c.n);

    real *ref = NULL;
    if (c.check && !V->copy) {
        double t_ref;
        int cached;
        ref = ref_get(&c, &t_ref, &cached);
        printf("# referencia: %s em %.3f s\n", cached ? "lida do cache" : "calculada (seq)", t_ref);
    }
    if (c.header) puts(HEADER);

    verr_t err = { -1, -1, -1, 1 };
    int failed = 0;
    for (int r = -c.warmup; r < c.reps; r++) {
        grid_init(u, v, c.n, c.seed, c.first_touch);
        jtimes_t t = { 0, 0, 0, 0 };
        real *res = u;
        if (gpu) {
#ifdef JACOBI_HAVE_CUDA
            if (cuda_run(&c, u, &t)) return 1;
#endif
        } else {
            res = V->fn(&c, u, v, &t);
        }
        if (ref && r == (c.warmup > 0 ? -c.warmup : 0)) {   /* valida a 1ª execução */
            err = compare(res, ref, c.n, tol);
            failed = !err.ok;
            printf("# verificacao: %s max_abs=%.3e max_rel=%.3e elementos_fora=%ld tol=%.3g\n",
                   err.ok ? "OK" : "FALHOU", err.max_abs, err.max_rel, err.n_bad, tol);
        }
        if (r < 0) continue;
        double pts = (double)(c.n - 2) * (c.n - 2) * c.iters;
        double glups = t.comp > 0 ? pts / t.comp * 1e-9 : 0;
        printf("RESULT,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,"
               "%.6f,%.6f,%.6f,%.6f,%.4f,%.3f,%.3e,%.3e,%ld,%s,%s\n",
               V->name, REAL_NAME, c.n, c.iters, gpu ? 0 : threads, c.first_touch, c.tb, c.ti,
               c.tj, c.bx, c.by, c.coarsen, c.graph, c.pinned, r, t.total, t.comp, t.h2d,
               t.d2h, glups, glups * 2 * sizeof(real), err.max_abs, err.max_rel, err.n_bad,
               ref ? (err.ok ? "OK" : "FALHOU") : "NA", c.tag);
        fflush(stdout);
    }

    grid_free(u);
    grid_free(v);
    grid_free(ref);
    return failed ? 2 : 0;
}
