// Versões CUDA do Jacobi 2D.
//   cuda_naive   1 thread por ponto, memória global (L1/L2 fazem o reuso)
//   cuda_shared  tile (bx+2)x(by+2) em memória compartilhada
//   cuda_coarse  cada thread calcula C pontos consecutivos de uma coluna,
//                reaproveitando cima/centro em registradores (janela deslizante)
//   cuda_tb      bloqueio temporal: T iterações por kernel em memória compartilhada
//                (bloco de bx x by threads inclui um halo de T células)
//   copy_cuda    cópia a -> b com o mesmo padrão de acesso: referência de banda
// Opções comuns: -X/-Y (bloco), -G (CUDA graphs), -P (memória do host page-locked).
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "jacobi_cuda.h"
#include "grid.h"

#define CK(x)                                                                         \
    do {                                                                              \
        cudaError_t e_ = (x);                                                         \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

#define GIDX(i, j, n) ((size_t)(i) * (size_t)(n) + (size_t)(j))

// ----------------------------------------------------------------------- kernels
__global__ void k_naive(const real *__restrict__ a, real *__restrict__ b, int n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i < n - 1 && j < n - 1)
        b[GIDX(i, j, n)] = JSTEP(a[GIDX(i - 1, j, n)], a[GIDX(i + 1, j, n)],
                                 a[GIDX(i, j - 1, n)], a[GIDX(i, j + 1, n)]);
}

__global__ void k_copy(const real *__restrict__ a, real *__restrict__ b, int n)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i < n - 1 && j < n - 1) b[GIDX(i, j, n)] = a[GIDX(i, j, n)];
}

__global__ void k_shared(const real *__restrict__ a, real *__restrict__ b, int n)
{
    extern __shared__ unsigned char smem_[];
    real *s = reinterpret_cast<real *>(smem_);
    const int bx = blockDim.x, by = blockDim.y, lw = bx + 2;
    const int i0 = blockIdx.y * by, j0 = blockIdx.x * bx;   // canto (com halo) do tile
    // carga cooperativa do tile (by+2) x (bx+2)
    for (int k = threadIdx.y * bx + threadIdx.x; k < (by + 2) * lw; k += bx * by) {
        int li = k / lw, lj = k - li * lw;
        int gi = i0 + li, gj = j0 + lj;
        s[k] = (gi < n && gj < n) ? a[GIDX(gi, gj, n)] : (real)0;
    }
    __syncthreads();
    const int li = threadIdx.y + 1, lj = threadIdx.x + 1;
    const int i = i0 + li, j = j0 + lj;
    if (i < n - 1 && j < n - 1)
        b[GIDX(i, j, n)] = JSTEP(s[(li - 1) * lw + lj], s[(li + 1) * lw + lj],
                                 s[li * lw + lj - 1], s[li * lw + lj + 1]);
}

__global__ void k_coarse(const real *__restrict__ a, real *__restrict__ b, int n, int cy)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int i0 = (blockIdx.y * blockDim.y + threadIdx.y) * cy + 1;
    if (j >= n - 1 || i0 >= n - 1) return;
    const int i1 = min(i0 + cy, n - 1);
    real up = a[GIDX(i0 - 1, j, n)], c = a[GIDX(i0, j, n)];
    #pragma unroll 4
    for (int i = i0; i < i1; i++) {
        real dn = a[GIDX(i + 1, j, n)];
        b[GIDX(i, j, n)] = JSTEP(up, dn, a[GIDX(i, j - 1, n)], a[GIDX(i, j + 1, n)]);
        up = c;
        c = dn;
    }
}

// Bloqueio temporal. Bloco de TX x TY threads, uma célula por thread, cobrindo uma
// saída de (TX-2T) x (TY-2T) mais um halo de T células. "steps" (<= T) iterações:
// a região válida encolhe uma célula por passo; só a parte central é escrita.
__global__ void k_tb(const real *__restrict__ a, real *__restrict__ b, int n, int T, int steps)
{
    extern __shared__ unsigned char smem_[];
    const int TX = blockDim.x, TY = blockDim.y;
    real *s0 = reinterpret_cast<real *>(smem_), *s1 = s0 + TX * TY;
    const int tx = threadIdx.x, ty = threadIdx.y, k = ty * TX + tx;
    const int gi = blockIdx.y * (TY - 2 * T) + 1 - T + ty;
    const int gj = blockIdx.x * (TX - 2 * T) + 1 - T + tx;
    const bool inside = gi >= 0 && gi < n && gj >= 0 && gj < n;
    const bool upd = gi >= 1 && gi < n - 1 && gj >= 1 && gj < n - 1;
    real v = inside ? a[GIDX(gi, gj, n)] : (real)0;
    s0[k] = v;
    s1[k] = v;   // bordas globais precisam estar nos dois buffers
    __syncthreads();
    for (int st = 1; st <= steps; st++) {
        const real *src = (st & 1) ? s0 : s1;
        real *dst = (st & 1) ? s1 : s0;
        if (upd && tx >= st && tx < TX - st && ty >= st && ty < TY - st)
            dst[k] = JSTEP(src[k - TX], src[k + TX], src[k - 1], src[k + 1]);
        __syncthreads();
    }
    const real *fin = (steps & 1) ? s1 : s0;
    if (upd && tx >= T && tx < TX - T && ty >= T && ty < TY - T) b[GIDX(gi, gj, n)] = fin[k];
}

// ------------------------------------------------------------------ lançamento
enum Kind { NAIVE, SHARED, COARSE, TB, COPY };

struct Plan {
    Kind kind;
    dim3 grid, block;
    size_t shmem;
    int S;          // iterações por lançamento (T no cuda_tb, 1 nas demais)
    int coarsen;
};

static inline unsigned cdiv(long a, long b) { return (unsigned)((a + b - 1) / b); }

static int make_plan(const cfg_t *c, Plan *p)
{
    const char *v = c->variant;
    const long m = c->n - 2;   // pontos internos por dimensão
    p->shmem = 0;
    p->S = 1;
    p->coarsen = c->coarsen;
    int bx = c->bx > 0 ? c->bx : 32, by = c->by > 0 ? c->by : 8;
    if      (!strcmp(v, "cuda_naive"))  p->kind = NAIVE;
    else if (!strcmp(v, "cuda_shared")) p->kind = SHARED;
    else if (!strcmp(v, "cuda_coarse")) p->kind = COARSE;
    else if (!strcmp(v, "copy_cuda"))   p->kind = COPY;
    else if (!strcmp(v, "cuda_tb"))     { p->kind = TB; if (c->by <= 0) by = 32; }
    else return 1;
    p->block = dim3(bx, by);
    switch (p->kind) {
    case NAIVE: case COPY:
        p->grid = dim3(cdiv(m, bx), cdiv(m, by));
        break;
    case SHARED:
        p->grid = dim3(cdiv(m, bx), cdiv(m, by));
        p->shmem = (size_t)(bx + 2) * (by + 2) * sizeof(real);
        break;
    case COARSE:
        p->grid = dim3(cdiv(m, bx), cdiv(m, (long)by * c->coarsen));
        break;
    case TB: {
        int T = c->tb > 0 ? c->tb : 2;
        if (bx - 2 * T < 1 || by - 2 * T < 1) {
            fprintf(stderr, "cuda_tb: bloco %dx%d pequeno demais para T=%d\n", bx, by, T);
            return 1;
        }
        p->S = T;
        p->grid = dim3(cdiv(m, bx - 2 * T), cdiv(m, by - 2 * T));
        p->shmem = 2 * (size_t)bx * by * sizeof(real);
        break;
    }
    }
    if ((long)bx * by > 1024) { fprintf(stderr, "bloco %dx%d > 1024 threads\n", bx, by); return 1; }
    return 0;
}

static void launch(const Plan &p, const real *a, real *b, int n, int steps, cudaStream_t s)
{
    switch (p.kind) {
    case NAIVE:  k_naive <<<p.grid, p.block, 0, s>>>(a, b, n); break;
    case COPY:   k_copy  <<<p.grid, p.block, 0, s>>>(a, b, n); break;
    case SHARED: k_shared<<<p.grid, p.block, p.shmem, s>>>(a, b, n); break;
    case COARSE: k_coarse<<<p.grid, p.block, 0, s>>>(a, b, n, p.coarsen); break;
    case TB:     k_tb    <<<p.grid, p.block, p.shmem, s>>>(a, b, n, p.S, steps); break;
    }
}

extern "C" int cuda_run(const cfg_t *c, real *u, jtimes_t *t)
{
    Plan p;
    if (make_plan(c, &p)) return 1;
    const int n = c->n, iters = c->iters;
    const size_t bytes = (size_t)n * n * sizeof(real);

    real *da, *db;
    cudaStream_t st;
    cudaEvent_t e0, e1;
    CK(cudaMalloc(&da, bytes));
    CK(cudaMalloc(&db, bytes));
    CK(cudaStreamCreate(&st));
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    if (c->pinned) CK(cudaHostRegister(u, bytes, cudaHostRegisterDefault));

    // host -> device; o segundo buffer recebe as mesmas bordas
    double t0 = wtime();
    CK(cudaMemcpy(da, u, bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, da, bytes, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    t->h2d = wtime() - t0;

    // CUDA graph com L lançamentos (L par: src/dst voltam ao lugar após o graph)
    const int L = c->graph;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    if (L > 0 && iters >= L * p.S) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        real *a = da, *b = db;
        for (int l = 0; l < L; l++) { launch(p, a, b, n, p.S, st); real *x = a; a = b; b = x; }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiateWithFlags(&ge, g, 0));
    }

    real *src = da, *dst = db;
    int done = 0;
    CK(cudaEventRecord(e0, st));
    if (ge)
        for (; iters - done >= L * p.S; done += L * p.S) CK(cudaGraphLaunch(ge, st));
    while (done < iters) {
        int s = iters - done < p.S ? iters - done : p.S;
        launch(p, src, dst, n, s, st);
        real *x = src; src = dst; dst = x;
        done += s;
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(e1, st));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    t->comp = ms * 1e-3;

    t0 = wtime();
    CK(cudaMemcpy(u, src, bytes, cudaMemcpyDeviceToHost));
    t->d2h = wtime() - t0;
    t->total = t->h2d + t->comp + t->d2h;

    if (ge) { CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); }
    if (c->pinned) CK(cudaHostUnregister(u));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(da));
    CK(cudaFree(db));
    return 0;
}

extern "C" void cuda_describe(char *buf, int len)
{
    int dev = 0, drv = 0, rt = 0;
    cudaDeviceProp pr;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&pr, dev));
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    double peak = 0;
#if CUDART_VERSION < 13000
    int mclk = 0, bus = 0;
    cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev);       // kHz
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);   // bits
    peak = 2.0 * mclk * 1e3 * (bus / 8) / 1e9;                           // GB/s (DDR)
#endif
    snprintf(buf, len,
             "gpu=\"%s\" cc=%d.%d sms=%d mem=%.1fGiB l2=%dKiB smem/bloco=%zuKiB "
             "banda_teorica=%.0fGB/s driver=%d runtime=%d",
             pr.name, pr.major, pr.minor, pr.multiProcessorCount,
             pr.totalGlobalMem / 1073741824.0, pr.l2CacheSize / 1024,
             pr.sharedMemPerBlock / 1024, peak, drv, rt);
}
