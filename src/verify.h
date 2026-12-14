#ifndef VERIFY_H
#define VERIFY_H

#include "config.h"
#include "jacobi.h"

typedef struct {
    double max_abs;    /* max |x - r| */
    double max_rel;    /* max |x - r| / |r|  (r != 0) */
    long   n_bad;      /* elementos com |x - r| > tol */
    int    ok;
} verr_t;

/* Devolve a referência sequencial (alocada). Lê do cache c->refdir se existir;
 * senão calcula com jacobi_seq e grava no cache. *t_ref recebe o tempo gasto. */
real  *ref_get(const cfg_t *c, double *t_ref, int *from_cache);
/* Tolerância absoluta padrão: valores em [0,1) e a iteração de Jacobi não expande
 * erros na norma do máximo; cada passo introduz no máximo ~4u de arredondamento
 * (3 somas + 1 produto), logo |erro| <= 4*k*u após k iterações. */
double tol_default(int iters);
verr_t compare(const real *x, const real *r, int n, double tol);

#endif
