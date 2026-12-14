#ifndef JACOBI_CPU_H
#define JACOBI_CPU_H

#include "config.h"
#include "jacobi.h"

/* Todas recebem u e v com o mesmo conteúdo inicial (as bordas de v são usadas)
 * e devolvem o ponteiro (u ou v) que contém o resultado após c->iters iterações.
 * Preenchem t->comp e t->total. */
real *jacobi_seq      (const cfg_t *c, real *u, real *v, jtimes_t *t);
real *jacobi_omp_naive(const cfg_t *c, real *u, real *v, jtimes_t *t);
real *jacobi_omp      (const cfg_t *c, real *u, real *v, jtimes_t *t);
real *jacobi_omp_tb   (const cfg_t *c, real *u, real *v, jtimes_t *t);
/* Referência de banda: mesma quantidade de dados por iteração (lê u, escreve v). */
real *copy_omp        (const cfg_t *c, real *u, real *v, jtimes_t *t);

#endif
