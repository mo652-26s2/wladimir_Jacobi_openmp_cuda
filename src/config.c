#include "config.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void cfg_usage(const char *p)
{
    fprintf(stderr,
        "uso: %s -v VARIANTE [-n N] [-i ITERS] [-r REPS] [-w WARMUP]\n"
        "       [-c ref|none] [-R DIR] [-t TOL] [-s SEED] [-F 0|1]\n"
        "       [-T TB] [-B TIxTJ] [-X BX] [-Y BY] [-C COARSEN] [-G LAUNCHES] [-P]\n"
        "       [-g TAG] [-H] [-a] [-l]\n"
        "  -v  variante (-l lista as variantes)\n"
        "  -n  tamanho N da matriz NxN, bordas incluídas (padrão 4096)\n"
        "  -i  iterações (padrão 1000)\n"
        "  -r  repetições medidas (5), -w aquecimentos (1)\n"
        "  -c  ref: compara todos os elementos com a versão sequencial (padrão); none\n"
        "  -R  diretório de cache da referência sequencial\n"
        "  -t  tolerância absoluta (padrão: 4*ITERS*u, u = eps/2)\n"
        "  -F  first touch paralelo na inicialização (padrão depende da variante)\n"
        "  -T  iterações por bloco temporal (omp_tb, cuda_tb; padrão 4 / 2)\n"
        "  -B  tile da omp_tb, linhas x colunas (padrão 64x512)\n"
        "  -X, -Y  bloco de threads CUDA (padrão 32x8; cuda_tb: 32x32 incluindo o halo)\n"
        "  -C  pontos por thread na cuda_coarse (padrão 8)\n"
        "  -G  lançamentos de kernel capturados por CUDA graph (padrão 0 = sem graph)\n"
        "  -P  memória do host page-locked (cudaHostRegister)\n"
        "  -g  rótulo livre copiado para a saída, -H imprime cabeçalho CSV, -a informações extras\n",
        p);
}

static void parse_tile(const char *s, int *a, int *b)
{
    if (sscanf(s, "%dx%d", a, b) != 2) { *a = atoi(s); *b = *a; }
}

void cfg_parse(cfg_t *c, int argc, char **argv)
{
    *c = (cfg_t){ .variant = NULL, .n = 4096, .iters = 1000, .reps = 5, .warmup = 1,
                  .check = 1, .refdir = NULL, .tol = -1.0, .seed = 42, .first_touch = -1,
                  .tb = -1, .ti = 64, .tj = 512, .bx = -1, .by = -1, .coarsen = 8,
                  .graph = 0, .pinned = 0, .header = 0, .verbose = 0, .tag = "" };
    int o;
    while ((o = getopt(argc, argv, "v:n:i:r:w:c:R:t:s:F:T:B:X:Y:C:G:Pg:Hahl")) != -1) {
        switch (o) {
        case 'v': c->variant = optarg; break;
        case 'n': c->n = atoi(optarg); break;
        case 'i': c->iters = atoi(optarg); break;
        case 'r': c->reps = atoi(optarg); break;
        case 'w': c->warmup = atoi(optarg); break;
        case 'c': c->check = strcmp(optarg, "none") != 0; break;
        case 'R': c->refdir = optarg; break;
        case 't': c->tol = atof(optarg); break;
        case 's': c->seed = strtoull(optarg, NULL, 10); break;
        case 'F': c->first_touch = atoi(optarg); break;
        case 'T': c->tb = atoi(optarg); break;
        case 'B': parse_tile(optarg, &c->ti, &c->tj); break;
        case 'X': c->bx = atoi(optarg); break;
        case 'Y': c->by = atoi(optarg); break;
        case 'C': c->coarsen = atoi(optarg); break;
        case 'G': c->graph = atoi(optarg); break;
        case 'P': c->pinned = 1; break;
        case 'g': c->tag = optarg; break;
        case 'H': c->header = 1; break;
        case 'a': c->verbose = 1; break;
        case 'l': c->variant = "list"; return;
        default: cfg_usage(argv[0]); exit(1);
        }
    }
    if (!c->variant) { cfg_usage(argv[0]); exit(1); }
    if (c->n < 3 || c->iters < 0 || c->reps < 1 || c->warmup < 0 || c->ti < 1 || c->tj < 1
        || c->coarsen < 1 || c->graph < 0) {
        fprintf(stderr, "parâmetros inválidos\n");
        exit(1);
    }
    if (c->graph % 2) c->graph++;   /* nº par de lançamentos: os ponteiros voltam ao lugar */
}
