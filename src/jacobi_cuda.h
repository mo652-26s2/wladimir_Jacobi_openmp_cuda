#ifndef JACOBI_CUDA_H
#define JACOBI_CUDA_H

#include "config.h"
#include "jacobi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Executa a variante CUDA c->variant. u: entrada (estado inicial) e saída
 * (resultado após c->iters iterações). Retorna 0 se ok. */
int  cuda_run(const cfg_t *c, real *u, jtimes_t *t);
/* Escreve em buf uma descrição da GPU (nome, SMs, memória, CC, versões). */
void cuda_describe(char *buf, int len);

#ifdef __cplusplus
}
#endif
#endif
