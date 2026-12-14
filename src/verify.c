#include "verify.h"
#include "grid.h"
#include "jacobi_cpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double tol_default(int iters)
{
    double u = REAL_EPS / 2;
    return 4.0 * (iters > 0 ? iters : 1) * u;
}

static void ref_path(const cfg_t *c, char *buf, size_t len)
{
    snprintf(buf, len, "%s/ref_%s_n%d_i%d_s%llu.bin", c->refdir, REAL_NAME, c->n, c->iters,
             (unsigned long long)c->seed);
}

real *ref_get(const cfg_t *c, double *t_ref, int *from_cache)
{
    const int n = c->n;
    const size_t cnt = (size_t)n * n;
    char path[4096];
    real *r = grid_alloc(n);
    *from_cache = 0;

    double t0 = wtime();
    if (c->refdir) {
        ref_path(c, path, sizeof path);
        FILE *f = fopen(path, "rb");
        if (f) {
            size_t got = fread(r, sizeof(real), cnt, f);
            fclose(f);
            if (got == cnt) { *from_cache = 1; *t_ref = wtime() - t0; return r; }
            fprintf(stderr, "# cache incompleto, recalculando: %s\n", path);
        }
    }
    real *v = grid_alloc(n);
    grid_init(r, v, n, c->seed, 0);
    jtimes_t t;
    real *res = jacobi_seq(c, r, v, &t);
    if (res != r) memcpy(r, res, cnt * sizeof(real));
    grid_free(v);
    *t_ref = wtime() - t0;

    if (c->refdir) {
        char tmp[4200];
        snprintf(tmp, sizeof tmp, "%s.tmp", path);
        FILE *f = fopen(tmp, "wb");
        if (f && fwrite(r, sizeof(real), cnt, f) == cnt && fclose(f) == 0)
            rename(tmp, path);   /* atômico: jobs concorrentes não veem arquivo parcial */
        else
            fprintf(stderr, "# aviso: não foi possível gravar %s\n", path);
    }
    return r;
}

verr_t compare(const real *x, const real *r, int n, double tol)
{
    double ma = 0, mr = 0;
    long bad = 0;
    const size_t cnt = (size_t)n * n;
    #pragma omp parallel for reduction(max:ma, mr) reduction(+:bad) schedule(static)
    for (size_t k = 0; k < cnt; k++) {
        double d = fabs((double)x[k] - (double)r[k]);
        if (!(d <= tol)) bad++;          /* também pega NaN */
        if (d > ma) ma = d;
        if (r[k] != 0) { double e = d / fabs((double)r[k]); if (e > mr) mr = e; }
    }
    return (verr_t){ ma, mr, bad, bad == 0 };
}
