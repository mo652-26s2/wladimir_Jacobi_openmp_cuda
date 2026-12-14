#ifndef GRID_H
#define GRID_H

#include <stdint.h>
#include "jacobi.h"

#ifdef __cplusplus
extern "C" {
#endif
real  *grid_alloc(int n);
void   grid_free(real *u);
/* Valores determinísticos em [0, 1), função apenas de (seed, i, j). Preenche u e v
 * (v recebe as mesmas bordas). parallel=1: laço OpenMP com o mesmo schedule das
 * variantes OpenMP (first touch: as páginas ficam no nó NUMA de quem as usa). */
void   grid_init(real *u, real *v, int n, uint64_t seed, int parallel);
double wtime(void);
#ifdef __cplusplus
}
#endif

#endif
