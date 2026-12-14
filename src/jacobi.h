/* Tipos e definições comuns (C e CUDA). */
#ifndef JACOBI_H
#define JACOBI_H

#include <stddef.h>
#include <float.h>

#ifdef JACOBI_FLOAT
typedef float real;
#define REAL_NAME "float"
#define REAL_EPS  FLT_EPSILON
#else
typedef double real;
#define REAL_NAME "double"
#define REAL_EPS  DBL_EPSILON
#endif

/* Elemento (i, j) de uma matriz n x n armazenada por linhas. */
#define IDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))

/* Atualização de Jacobi. A ordem das operações é a mesma em todas as versões
 * (CPU e GPU): ((cima + baixo) + (esq + dir)) * 0.25. Não há padrão a*b+c, então
 * a contração em FMA não altera o resultado; sem -ffast-math, as versões devem
 * produzir resultados idênticos bit a bit. */
#define JSTEP(up, dn, lf, rt) ((real)0.25 * (((up) + (dn)) + ((lf) + (rt))))

/* Tempos de uma execução (segundos). Nas versões CPU, h2d = d2h = 0. */
typedef struct {
    double total;   /* h2d + comp + d2h */
    double comp;    /* laço de iterações */
    double h2d;     /* cópia host -> device (inclui inicialização do 2º buffer) */
    double d2h;     /* cópia device -> host */
} jtimes_t;

#endif
