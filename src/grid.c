#include "grid.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

real *grid_alloc(int n)
{
    size_t bytes = (size_t)n * n * sizeof(real);
    bytes = (bytes + 4095) & ~(size_t)4095;
    void *p = NULL;
    if (posix_memalign(&p, 4096, bytes) != 0) {
        fprintf(stderr, "falha ao alocar %zu bytes\n", bytes);
        exit(1);
    }
    return p;   /* não inicializada: as páginas são tocadas em grid_init */
}

void grid_free(real *u) { free(u); }

static inline uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static inline real cell_value(uint64_t seed, int n, int i, int j)
{
    uint64_t h = splitmix64(seed * 0x100000001B3ull ^ (uint64_t)IDX(i, j, n));
    return (real)((h >> 11) * 0x1.0p-53);
}

static void init_rows(real *u, real *v, int n, uint64_t seed, int i)
{
    for (int j = 0; j < n; j++) {
        real x = cell_value(seed, n, i, j);
        u[IDX(i, j, n)] = x;
        if (v) v[IDX(i, j, n)] = x;
    }
}

void grid_init(real *u, real *v, int n, uint64_t seed, int parallel)
{
    if (parallel) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) init_rows(u, v, n, seed, i);
    } else {
        for (int i = 0; i < n; i++) init_rows(u, v, n, seed, i);
    }
}

double wtime(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
