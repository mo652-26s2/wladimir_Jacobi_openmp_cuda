#include "jacobi_cpu.h"
#include "grid.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int imax(int a, int b) { return a > b ? a : b; }

/* Atualiza as linhas [i0, i1) e colunas [j0, j1) de b a partir de a (passo ld). */
static inline void sweep(const real *restrict a, real *restrict b, int ld,
                         int i0, int i1, int j0, int j1)
{
    for (int i = i0; i < i1; i++) {
        const real *restrict up = a + (size_t)(i - 1) * ld;
        const real *restrict c  = a + (size_t)i * ld;
        const real *restrict dn = a + (size_t)(i + 1) * ld;
        real *restrict o = b + (size_t)i * ld;
        #pragma omp simd
        for (int j = j0; j < j1; j++)
            o[j] = JSTEP(up[j], dn[j], c[j - 1], c[j + 1]);
    }
}

static real *result_ptr(const cfg_t *c, real *u, real *v) { return (c->iters % 2) ? v : u; }

/* ---------------------------------------------------------------- sequencial */
real *jacobi_seq(const cfg_t *c, real *u, real *v, jtimes_t *t)
{
    const int n = c->n;
    real *a = u, *b = v;
    double t0 = wtime();
    for (int it = 0; it < c->iters; it++) {
        sweep(a, b, n, 1, n - 1, 1, n - 1);
        real *tmp = a; a = b; b = tmp;
    }
    t->comp = t->total = wtime() - t0;
    return result_ptr(c, u, v);
}

/* ------------------------------------------- OpenMP: versão inicial (direta) */
/* Paraleliza o laço de linhas com "parallel for" dentro do laço de iterações:
 * uma região paralela (fork/join) por iteração. */
real *jacobi_omp_naive(const cfg_t *c, real *u, real *v, jtimes_t *t)
{
    const int n = c->n;
    real *a = u, *b = v;
    double t0 = wtime();
    for (int it = 0; it < c->iters; it++) {
        #pragma omp parallel for
        for (int i = 1; i < n - 1; i++)
            for (int j = 1; j < n - 1; j++)
                b[IDX(i, j, n)] = JSTEP(a[IDX(i - 1, j, n)], a[IDX(i + 1, j, n)],
                                        a[IDX(i, j - 1, n)], a[IDX(i, j + 1, n)]);
        real *tmp = a; a = b; b = tmp;
    }
    t->comp = t->total = wtime() - t0;
    return result_ptr(c, u, v);
}

/* ------------------------------------------------ OpenMP: versão otimizada */
/* Uma única região paralela; "omp for schedule(static)" com barreira implícita
 * por iteração; cada thread troca seus próprios ponteiros (sem "single");
 * laço interno vetorizado (simd, restrict). Com first touch paralelo na
 * inicialização (mesmo schedule), cada thread lê páginas do seu nó NUMA. */
real *jacobi_omp(const cfg_t *c, real *u, real *v, jtimes_t *t)
{
    const int n = c->n, iters = c->iters;
    double t0 = wtime();
    #pragma omp parallel
    {
        real *a = u, *b = v;
        for (int it = 0; it < iters; it++) {
            #pragma omp for schedule(static)
            for (int i = 1; i < n - 1; i++)
                sweep(a, b, n, i, i + 1, 1, n - 1);
            real *tmp = a; a = b; b = tmp;
        }
    }
    t->comp = t->total = wtime() - t0;
    return result_ptr(c, u, v);
}

/* ---------------------------------- OpenMP: bloqueio temporal (overlapped tiling) */
/* O domínio interno é dividido em tiles ti x tj. Para avançar s iterações de uma
 * vez, cada tile é copiado com um halo de s células para um buffer privado da
 * thread (que cabe na cache), recebe s varreduras com região válida decrescente
 * (o halo é recalculado redundantemente pelos tiles vizinhos) e só o tile é
 * escrito de volta. Tráfego com a memória principal: ~1/s do da versão omp,
 * ao custo de (ti+2s)(tj+2s)/(ti*tj) de trabalho extra e das cópias. */
real *jacobi_omp_tb(const cfg_t *c, real *u, real *v, jtimes_t *t)
{
    const int n = c->n, iters = c->iters;
    const int T = c->tb > 0 ? c->tb : 4;
    const int ti = c->ti, tj = c->tj;
    const int nti = (n - 2 + ti - 1) / ti, ntj = (n - 2 + tj - 1) / tj;
    const size_t pbuf = (size_t)(ti + 2 * T) * (tj + 2 * T);

    double t0 = wtime();
    #pragma omp parallel
    {
        real *p[2];
        p[0] = malloc(pbuf * sizeof(real));
        p[1] = malloc(pbuf * sizeof(real));
        if (!p[0] || !p[1]) { fprintf(stderr, "omp_tb: falha de alocação\n"); exit(1); }
        real *src = u, *dst = v;

        for (int done = 0; done < iters; ) {
            const int s = imin(T, iters - done);
            #pragma omp for collapse(2) schedule(static)
            for (int bi = 0; bi < nti; bi++)
                for (int bj = 0; bj < ntj; bj++) {
                    const int i0 = 1 + bi * ti, i1 = imin(i0 + ti, n - 1);
                    const int j0 = 1 + bj * tj, j1 = imin(j0 + tj, n - 1);
                    const int li0 = imax(i0 - s, 0), li1 = imin(i1 + s, n);
                    const int lj0 = imax(j0 - s, 0), lj1 = imin(j1 + s, n);
                    const int w = lj1 - lj0;
                    /* buffers locais em coordenadas relativas a (li0, lj0) */
                    for (int i = li0; i < li1; i++)
                        memcpy(p[0] + (size_t)(i - li0) * w, src + IDX(i, lj0, n), w * sizeof(real));
                    /* p[1] precisa apenas das bordas globais (lidas, nunca escritas) */
                    if (li0 == 0)     memcpy(p[1], p[0], w * sizeof(real));
                    if (li1 == n)     memcpy(p[1] + (size_t)(n - 1 - li0) * w,
                                             p[0] + (size_t)(n - 1 - li0) * w, w * sizeof(real));
                    for (int i = li0; i < li1; i++) {
                        size_t r = (size_t)(i - li0) * w;
                        if (lj0 == 0) p[1][r] = p[0][r];
                        if (lj1 == n) p[1][r + w - 1] = p[0][r + w - 1];
                    }
                    for (int st = 1; st <= s; st++) {
                        const int ri0 = imax(i0 - s + st, 1), ri1 = imin(i1 + s - st, n - 1);
                        const int rj0 = imax(j0 - s + st, 1), rj1 = imin(j1 + s - st, n - 1);
                        sweep(p[(st - 1) & 1], p[st & 1], w,
                              ri0 - li0, ri1 - li0, rj0 - lj0, rj1 - lj0);
                    }
                    const real *fin = p[s & 1];
                    for (int i = i0; i < i1; i++)
                        memcpy(dst + IDX(i, j0, n), fin + (size_t)(i - li0) * w + (j0 - lj0),
                               (j1 - j0) * sizeof(real));
                }   /* barreira implícita */
            real *tmp = src; src = dst; dst = tmp;
            done += s;
        }
        free(p[0]);
        free(p[1]);
    }
    t->comp = t->total = wtime() - t0;
    /* cada bloco troca os ponteiros uma vez */
    int blocks = (iters + T - 1) / T;
    return (blocks % 2) ? v : u;
}

/* ------------------------------------------------ referência de banda (cópia) */
real *copy_omp(const cfg_t *c, real *u, real *v, jtimes_t *t)
{
    const int n = c->n, iters = c->iters;
    double t0 = wtime();
    #pragma omp parallel
    {
        real *a = u, *b = v;
        for (int it = 0; it < iters; it++) {
            #pragma omp for schedule(static)
            for (int i = 1; i < n - 1; i++) {
                const real *restrict x = a + IDX(i, 0, n);
                real *restrict y = b + IDX(i, 0, n);
                #pragma omp simd
                for (int j = 1; j < n - 1; j++) y[j] = x[j];
            }
            real *tmp = a; a = b; b = tmp;
        }
    }
    t->comp = t->total = wtime() - t0;
    return result_ptr(c, u, v);
}
