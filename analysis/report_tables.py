#!/usr/bin/env python3
"""Gera as tabelas LaTeX do relatório a partir de analysis/out (rode analyze.py antes).

uso: python3 analysis/report_tables.py [-o analysis/out]
Escreve analysis/out/tex/*.tex (fragmentos tabular, incluídos com \\input).
"""
import argparse
import os

import numpy as np
import pandas as pd


def num(x, fmt="{:.2f}"):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return fmt.format(x).replace(".", "{,}")


def code(v):
    return r"\code{" + v.replace("_", r"\_") + "}"


def write(out, name, lines):
    with open(os.path.join(out, "tex", name), "w") as f:
        f.write("\n".join(lines) + "\n")


def t_verif(out, T):
    v = pd.read_csv(os.path.join(T, "validacao.csv"))
    L = [r"\begin{tabular}{llrrrrl}", r"\toprule",
         r"versão & real & configurações & $N_{\max}$ & erro abs. máx. & erro rel. máx. & resultado \\",
         r"\midrule"]
    for _, r in v.sort_values(["real", "variant"]).iterrows():
        L.append(f"{code(r.variant)} & {r.real} & {r.configs} & {r.n_max} & "
                 f"{r.max_abs:.0f} & {r.max_rel:.0f} & {r.ok} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "verif.tex", L)


def t_size(out, S):
    s = pd.read_csv(os.path.join(out, "summary.csv"))
    q = s[(s.tag == "size") & s.campaign.isin(["cpu_size", "gpu_size"])]
    vs = ["seq", "omp_naive", "omp", "omp_tb", "copy_omp", "cuda_naive", "cuda_shared",
          "cuda_coarse", "cuda_tb", "copy_cuda"]
    p = q.pivot_table(index="n", columns="variant", values="glups")
    hdr = " & ".join(r"\rotatebox{60}{" + code(v) + "}" for v in vs)
    L = [r"\begin{tabular}{r" + "r" * 5 + "|" + "r" * 5 + "}", r"\toprule",
         r"$N$ & " + hdr + r" \\", r"\midrule"]
    for n, r in p.iterrows():
        L.append(f"{n} & " + " & ".join(num(r.get(v, np.nan)) for v in vs) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "size_glups.tex", L)

    sp = pd.read_csv(os.path.join(S, "size.csv"))
    p = sp.pivot_table(index="n", columns="variant", values="speedup_comp")
    pt = sp.pivot_table(index="n", columns="variant", values="speedup_total")
    seq = q[q.variant == "seq"].set_index("n").t_comp
    vs2 = ["omp_naive", "omp", "omp_tb", "cuda_naive", "cuda_shared", "cuda_coarse", "cuda_tb"]
    L = [r"\begin{tabular}{rr" + "r" * len(vs2) + "r}", r"\toprule",
         r"$N$ & $t_{\text{seq}}$ (s) & " + " & ".join(code(v) for v in vs2)
         + r" & \code{cuda\_naive}$^\dagger$ \\", r"\midrule"]
    for n, r in p.iterrows():
        if n not in seq:
            continue
        L.append(f"{n} & {num(seq[n])} & " + " & ".join(num(r.get(v, np.nan), "{:.1f}") for v in vs2)
                 + f" & {num(pt.loc[n, 'cuda_naive'], '{:.1f}')}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "size_speedup.tex", L)


def t_best(out, T):
    b = pd.read_csv(os.path.join(T, "best.csv"))
    nice = {"seq": "--", "omp_naive": "32 threads", "omp": "32 threads, spread",
            "copy_omp": "32 threads", "copy_cuda": "bloco $32\\times8$"}
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"versão & melhor configuração & \multicolumn{2}{c}{GLUP/s} & GB/s & speedup \\",
         r" & & padrão & melhor & efetivos & \\",
         r"\midrule"]
    for _, r in b.iterrows():
        v = r.variant
        if v == "omp_tb":
            parts = dict(kv.split("=") for kv in r.config.split())
            ti, tj = parts["tile"].split("x")
            c = f"$T={parts['T']}$, tile ${ti}\\times{tj}$"
        elif v.startswith("cuda"):
            parts = dict(kv.split("=") for kv in r.config.split())
            bx, by = parts["bloco"].split("x")
            c = f"bloco ${bx}\\times{by}$"
            if parts["C"] != "0":
                c += f", $C={parts['C']}$"
            if parts["T"] != "0":
                c += f", $T={parts['T']}$"
        else:
            c = nice.get(v, "")
        if v.startswith("copy"):
            L.append(r"\midrule" if v == "copy_omp" else "")
        L.append(f"{code(v)} & {c} & {num(r.glups_padrao)} & {num(r.glups_melhor)} & "
                 f"{num(r.gbs_melhor, '{:.0f}')} & {num(r.speedup_melhor, '{:.1f}')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "best.tex", [l for l in L if l])


def t_transfer(out, T):
    t = pd.read_csv(os.path.join(T, "transfer.csv"))
    pg = t[t["mem"] == "pageable"].set_index("n")
    pn = t[t["mem"] == "pinned"].set_index("n")
    L = [r"\begin{tabular}{rr|rrr|rrr}", r"\toprule",
         r" & & \multicolumn{3}{c|}{\emph{pageable}} & \multicolumn{3}{c}{\emph{pinned} (\code{-P})} \\",
         r"$N$ & MB & H2D (GB/s) & D2H (GB/s) & \% de $t_{\text{total}}$ & H2D (GB/s) & D2H (GB/s) & \% de $t_{\text{total}}$ \\",
         r"\midrule"]
    for n in pg.index:
        a, b = pg.loc[n], pn.loc[n]
        L.append(f"{n} & {num(a.MB, '{:.0f}')} & {num(a.h2d_GBs, '{:.1f}')} & {num(a.d2h_GBs, '{:.1f}')} & "
                 f"{num(a.frac_transf_pct, '{:.1f}')} & {num(b.h2d_GBs, '{:.1f}')} & "
                 f"{num(b.d2h_GBs, '{:.1f}')} & {num(b.frac_transf_pct, '{:.1f}')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "transfer.tex", L)


def t_float(out, T):
    f = pd.read_csv(os.path.join(T, "float.csv"))
    L = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r"versão & $N$ & $t$ double (s) & $t$ float (s) & double/float \\", r"\midrule"]
    order = ["omp", "omp_tb", "copy_omp", "cuda_naive", "cuda_coarse", "cuda_tb", "copy_cuda"]
    f["o"] = f.variant.map({v: i for i, v in enumerate(order)})
    for _, r in f.sort_values(["o", "n"]).iterrows():
        L.append(f"{code(r.variant)} & {r.n} & {num(r.double, '{:.3f}')} & {num(r.float, '{:.3f}')} & "
                 f"{num(r.speedup_float)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "float.tex", L)


def t_numa(out, T):
    q = pd.read_csv(os.path.join(T, "numa.csv"))
    p = q.pivot_table(index="variant", columns=["bind", "first_touch"], values="glups")
    binds = ["false", "close", "spread"]
    L = [r"\begin{tabular}{l" + "rr" * 3 + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{\code{" + b + "}}" for b in binds) + r" \\",
         "first touch & " + " & ".join(["serial & paralelo"] * 3) + r" \\", r"\midrule"]
    for v in ["omp_naive", "omp", "omp_tb"]:
        L.append(code(v) + " & " + " & ".join(num(p.loc[v, (b, ft)]) for b in binds for ft in [0, 1])
                 + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    write(out, "numa.tex", L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="analysis/out")
    a = ap.parse_args()
    T = os.path.join(a.out, "tables")
    os.makedirs(os.path.join(a.out, "tex"), exist_ok=True)
    t_verif(a.out, T)
    t_size(a.out, T)
    t_best(a.out, T)
    t_transfer(a.out, T)
    t_float(a.out, T)
    t_numa(a.out, T)
    print("tabelas em", os.path.join(a.out, "tex"))


if __name__ == "__main__":
    main()
