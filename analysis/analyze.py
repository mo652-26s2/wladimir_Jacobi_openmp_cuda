#!/usr/bin/env python3
"""Análise dos resultados: tabelas (CSV + LaTeX) e figuras (PNG).

uso: python3 analysis/analyze.py results/<rodada> [-o analysis/out]
Lê results/<rodada>/<campanha>/results.csv; campanhas ausentes são ignoradas.
Estatística: mediana das repetições (e desvio padrão relativo) por configuração.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Cor fixa por variante (segue a entidade, não a posição); referências de banda em cinza.
COLOR = {"seq": "#666666", "omp_naive": "#257de0", "omp": "#f47230", "omp_tb": "#00b894",
         "cuda_naive": "#f2a600", "cuda_shared": "#ee7fac", "cuda_coarse": "#008a17",
         "cuda_tb": "#6a4ce2", "copy_omp": "#9c9c9c", "copy_cuda": "#9c9c9c"}
MARK = {"seq": "o", "omp_naive": "s", "omp": "^", "omp_tb": "D", "cuda_naive": "v",
        "cuda_shared": "P", "cuda_coarse": "X", "cuda_tb": "*", "copy_omp": "", "copy_cuda": ""}
CPU = ["seq", "omp_naive", "omp", "omp_tb"]
GPU = ["cuda_naive", "cuda_shared", "cuda_coarse", "cuda_tb"]
KEYS = ["campaign", "variant", "real", "n", "iters", "threads", "first_touch", "tb", "ti", "tj",
        "bx", "by", "coarsen", "graph", "pinned", "tag"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7",
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "lines.linewidth": 2,
                     "lines.markersize": 6, "legend.frameon": False})


def load(run):
    dfs = []
    for f in sorted(glob.glob(os.path.join(run, "*", "results.csv"))):
        d = pd.read_csv(f, converters={"ok": str, "tag": str})
        if len(d) == 0:
            continue
        d["campaign"] = os.path.basename(os.path.dirname(f))
        dfs.append(d)
    if not dfs:
        raise SystemExit(f"nenhum results.csv em {run}")
    d = pd.concat(dfs, ignore_index=True)
    d["tag"] = d["tag"].fillna("")
    return d


def summarize(d):
    g = d.groupby(KEYS, dropna=False)
    s = g.agg(reps=("t_comp", "size"), t_comp=("t_comp", "median"),
              t_comp_std=("t_comp", "std"), t_total=("t_total", "median"),
              t_h2d=("t_h2d", "median"), t_d2h=("t_d2h", "median"),
              max_abs=("max_abs", "max"), max_rel=("max_rel", "max"),
              ok=("ok", lambda x: ",".join(sorted(set(x))))).reset_index()
    pts = (s.n - 2) ** 2 * s.iters
    s["glups"] = pts / s.t_comp / 1e9
    s["bytes"] = np.where(s.real == "float", 4, 8)
    s["gbs"] = s.glups * 2 * s.bytes
    s["rsd_pct"] = 100 * s.t_comp_std / s.t_comp
    return s


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figs", name), bbox_inches="tight")
    fig.savefig(os.path.join(out, "figs", name.replace(".png", ".pdf")), bbox_inches="tight")
    plt.close(fig)


def line(ax, x, y, v, label=None, **kw):
    ax.plot(x, y, color=COLOR.get(v, "#191919"), marker=MARK.get(v, "o"),
            linestyle="--" if v.startswith("copy") else "-", label=label or v, **kw)


def seq_time(s):
    q = s[(s.variant == "seq") & (s.real == "double")]
    return q.groupby(["n", "iters"]).t_comp.min()


# ------------------------------------------------------------------ figuras
def plain_log(ax, axis="y"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_formatter(matplotlib.ticker.NullFormatter())


def fig_size(s, out, tables):
    q = s[(s.campaign.isin(["cpu_size", "gpu_size"])) & (s.tag == "size")]
    if q.empty:
        return
    tseq = seq_time(s)
    groups = [("CPU (32 núcleos)", CPU + ["copy_omp"]), ("GPU (Quadro P5000)", GPU + ["copy_cuda"])]
    for metric, ylab, name, logy in [
            ("glups", "GLUP/s (bilhões de pontos/s)", "size_glups.png", True),
            ("gbs", "banda efetiva 2·sizeof(real)·GLUP/s (GB/s)", "size_bandwidth.png", True)]:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
        for ax, (title, vs) in zip(axs, groups):
            for v in vs:
                r = q[q.variant == v].sort_values("n")
                if not r.empty:
                    line(ax, r.n, r[metric], v)
            ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
                plain_log(ax)
            ax.set_title(title)
            ax.set_xlabel("N")
            ax.legend(fontsize=7)
        axs[0].set_ylabel(ylab)
        save(fig, out, name)

    rows = []
    for _, r in q[q.variant.isin(CPU + GPU)].iterrows():
        ts = tseq.get((r.n, r.iters), np.nan)
        rows.append({"variant": r.variant, "n": r.n, "t_comp": r.t_comp, "t_total": r.t_total,
                     "speedup_comp": ts / r.t_comp, "speedup_total": ts / r.t_total,
                     "glups": r.glups, "gbs": r.gbs})
    sp = pd.DataFrame(rows)
    tables["size"] = sp
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, (title, vs) in zip(axs, groups):
        for v in [x for x in vs if x != "seq"]:
            r = sp[sp.variant == v].dropna().sort_values("n")
            if not r.empty:
                line(ax, r.n, r.speedup_comp, v)
        if "GPU" in title:
            r = sp[sp.variant == "cuda_naive"].dropna().sort_values("n")
            ax.plot(r.n, r.speedup_total, color=COLOR["cuda_naive"], linestyle=":",
                    marker=MARK["cuda_naive"], label="cuda_naive + transferências")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        plain_log(ax)
        ax.set_title(title)
        ax.set_xlabel("N")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("speedup sobre seq")
    save(fig, out, "size_speedup.png")

    # transferências CPU<->GPU (tabela)
    t = s[(s.variant == "cuda_naive") & s.tag.isin(["size", "size_pinned"])].copy()
    if not t.empty:
        t["mem"] = np.where(t.pinned == 1, "pinned", "pageable")
        t["MB"] = t.n ** 2 * t.bytes / 1e6
        t["h2d_GBs"] = t.MB / 1e3 / (t.t_h2d)
        t["d2h_GBs"] = t.MB / 1e3 / t.t_d2h
        t["frac_transf_pct"] = 100 * (t.t_h2d + t.t_d2h) / t.t_total
        tables["transfer"] = t[["n", "mem", "MB", "t_h2d", "t_d2h", "h2d_GBs", "d2h_GBs",
                                "t_comp", "t_total", "frac_transf_pct"]].sort_values(["n", "mem"])


def fig_best(s, out, tables):
    """Melhor configuração de cada versão em N=NB (double), com tetos de banda."""
    NB = 8192
    q = s[(s.n == NB) & (s.real == "double") & ~s.campaign.isin(["cpu_threads"])]
    if q.empty:
        return
    rows = []
    for v in CPU + GPU + ["copy_omp", "copy_cuda"]:
        r = q[q.variant == v]
        if r.empty:
            continue
        b = r.loc[r.t_comp.idxmin()]
        d = r[r.tag == "size"]
        rows.append({"variant": v, "glups_padrao": d.glups.iloc[0] if len(d) else np.nan,
                     "glups_melhor": b.glups, "gbs_melhor": b.gbs, "t_comp": b.t_comp,
                     "config": f"T={b.tb} tile={b.ti}x{b.tj}" if v == "omp_tb" else
                               f"bloco={b.bx}x{b.by} C={b.coarsen} T={b.tb} G={b.graph}" if v.startswith("cuda") else
                               f"threads={b.threads} ft={b.first_touch} {b.tag}"})
    bt = pd.DataFrame(rows)
    ts = seq_time(s).get((NB, q.iters.iloc[0]), np.nan)
    bt["speedup_melhor"] = ts / bt.t_comp
    tables["best"] = bt
    vs = [v for v in CPU + GPU if v in set(bt.variant)]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(vs))
    for i, v in enumerate(vs):
        r = bt[bt.variant == v].iloc[0]
        ax.bar(i, r.glups_melhor, 0.62, color=COLOR[v])
        if not np.isnan(r.glups_padrao) and r.glups_padrao < r.glups_melhor * 0.97:
            ax.plot([i - 0.31, i + 0.31], [r.glups_padrao] * 2, color="#191919", lw=1)
        ax.text(i, r.glups_melhor * 1.02, f"{r.glups_melhor:.1f}", ha="center", va="bottom",
                fontsize=7, color="#191919")
    for v, lab in [("copy_omp", "teto de cópia CPU"), ("copy_cuda", "teto de cópia GPU")]:
        r = bt[bt.variant == v]
        if len(r):
            ax.axhline(r.glups_melhor.iloc[0], color="#9c9c9c", ls="--", lw=1, zorder=0)
            ax.text(-0.45, r.glups_melhor.iloc[0] + 0.3, lab, ha="left", va="bottom",
                    fontsize=7, color="#666666")
    ax.set_xticks(x, vs, rotation=20)
    ax.set_ylabel(f"GLUP/s, N = {NB} (double)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    save(fig, out, "best_n8192.png")


def fig_threads(s, out, tables):
    q = s[s.campaign == "cpu_threads"]
    if q.empty:
        return
    tseq = seq_time(s)
    sizes = sorted(q.n.unique())
    fig, axs = plt.subplots(2, len(sizes), figsize=(4.4 * len(sizes), 6.4), squeeze=False)
    rows = []
    for j, n in enumerate(sizes):
        ts = tseq.get((n, q.iters.iloc[0]), np.nan)
        for v in ["omp_naive", "omp", "omp_tb", "copy_omp"]:
            for b, ls in [("threads_close", "-"), ("threads_spread", ":")]:
                r = q[(q.n == n) & (q.variant == v) & (q.tag == b)].sort_values("threads")
                if r.empty:
                    continue
                t1 = q[(q.n == n) & (q.variant == v) & (q.threads == 1)].t_comp
                t1 = t1.min() if len(t1) else np.nan      # 1 thread: só com close
                sp = ts / r.t_comp if v != "copy_omp" else t1 / r.t_comp
                eff = (t1 / r.t_comp) / r.threads
                lab = f"{v} ({b.split('_')[1]})"
                for ax, y in [(axs[0][j], sp), (axs[1][j], eff)]:
                    ax.plot(r.threads, y, color=COLOR[v], marker=MARK[v] or ".", linestyle=ls,
                            label=lab)
                for t, tc, s1 in zip(r.threads, r.t_comp, sp):
                    rows.append({"n": n, "variant": v, "bind": b.split("_")[1], "threads": t,
                                 "t_comp": tc, "speedup": s1, "eficiencia": t1 / tc / t})
        tmax = q.threads.max()
        axs[0][j].plot([1, tmax], [1, tmax], color="#c2c2c2", lw=1, label="ideal")
        axs[0][j].set_title(f"N = {n}")
        axs[1][j].set_xlabel("threads")
        for ax in axs[:, j]:
            ax.set_xscale("log", base=2)
        axs[0][j].set_yscale("log", base=2)
    axs[0][0].set_ylabel("speedup sobre seq (copy_omp: sobre 1 thread)")
    axs[1][0].set_ylabel("eficiência (sobre a própria versão com 1 thread)")
    axs[0][-1].legend(fontsize=6, ncol=2)
    save(fig, out, "threads_scaling.png")
    tables["threads"] = pd.DataFrame(rows)


def fig_numa(s, out, tables):
    q = s[s.campaign == "cpu_numa"]
    if q.empty:
        return
    q = q.copy()
    q["bind"] = q.tag.str.replace("numa_", "", regex=False)
    binds = [b for b in ["false", "close", "spread"] if b in set(q.bind)]
    vs = [v for v in ["omp_naive", "omp", "omp_tb"] if v in set(q.variant)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.8 / (2 * len(vs))
    x = np.arange(len(binds))
    k = 0
    for v in vs:
        for ft in [0, 1]:
            y = [q[(q.variant == v) & (q.bind == b) & (q.first_touch == ft)].glups.mean()
                 for b in binds]
            ax.bar(x - 0.4 + (k + 0.5) * w, y, w - 0.02, color=COLOR[v],
                   hatch="" if ft else "///", edgecolor="white", linewidth=1,
                   label=f"{v}, first touch {'paralelo' if ft else 'serial'}")
            k += 1
    ax.set_xticks(x, [f"OMP_PROC_BIND={b}" for b in binds])
    ax.set_ylabel("GLUP/s")
    ax.set_title(f"N = {q.n.iloc[0]}, {q.threads.iloc[0]} threads")
    ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "numa_binding.png")
    tables["numa"] = q[["variant", "bind", "first_touch", "t_comp", "glups", "gbs", "rsd_pct"]]


def fig_tb(s, out, tables):
    q = s[(s.campaign == "cpu_tb")]
    if q.empty:
        return
    sizes = sorted(q.n.unique())
    fig, axs = plt.subplots(1, len(sizes), figsize=(4.6 * len(sizes), 3.4), squeeze=False)
    ref = s[(s.campaign == "cpu_size") & (s.variant == "omp")].set_index("n").glups
    for j, n in enumerate(sizes):
        r = q[q.n == n].copy()
        r["tile"] = r.ti.astype(str) + "x" + r.tj.astype(str)
        p = r.pivot_table(index="tile", columns="tb", values="glups")
        if n in ref:
            p = p / ref[n]
            lab = "GLUP/s relativo à omp"
        else:
            lab = "GLUP/s"
        ax = axs[0][j]
        im = ax.imshow(p.values, cmap="Blues", aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(p.columns)), p.columns)
        ax.set_yticks(range(len(p.index)), p.index)
        ax.set_xlabel("T (iterações por bloco temporal)")
        ax.set_title(f"omp_tb, N = {n}")
        for (a, b), val in np.ndenumerate(p.values):
            ax.text(b, a, f"{val:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if val > (np.nanmin(p.values) + np.nanmax(p.values)) / 2 else "#191919")
        fig.colorbar(im, ax=ax, label=lab)
    save(fig, out, "omp_tb_heatmap.png")
    tables["tb"] = q[["n", "tb", "ti", "tj", "t_comp", "glups", "gbs"]]


def fig_gpu_block(s, out, tables):
    q = s[s.campaign == "gpu_block"]
    if q.empty:
        return
    # naive / shared por bloco
    b = q[q.tag == "block"].copy()
    if not b.empty:
        b["bloco"] = b.bx.astype(str) + "x" + b.by.astype(str)
        p = b.pivot_table(index="bloco", columns="variant", values="glups")
        p = p.loc[sorted(p.index, key=lambda k: (int(k.split("x")[0]) * int(k.split("x")[1]),
                                                 int(k.split("x")[1]), k))]
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        x = np.arange(len(p))
        w = 0.4
        for k, v in enumerate([c for c in ["cuda_naive", "cuda_shared"] if c in p]):
            ax.bar(x + (k - 0.5) * w, p[v], w - 0.04, color=COLOR[v], label=v)
        cp = s[(s.variant == "copy_cuda") & (s.n == b.n.iloc[0]) & (s.real == "double")].glups
        if len(cp):
            ax.axhline(cp.max(), color="#9c9c9c", ls="--", lw=1)
            ax.text(len(p) - 0.5, cp.max(), "teto de cópia", ha="right", va="bottom", fontsize=7,
                    color="#666666")
        ax.set_xticks(x, p.index, rotation=45)
        ax.set_xlabel("bloco de threads (X x Y)")
        ax.set_ylabel("GLUP/s")
        ax.set_axisbelow(True)
        ax.legend(fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        save(fig, out, "gpu_block.png")
        tables["gpu_block"] = b[["variant", "bx", "by", "t_comp", "glups", "gbs"]]
    for tag, par, name, xl in [("coarse", "coarsen", "gpu_coarse.png", "C (pontos por thread)"),
                                ("tb", "tb", "gpu_tb.png", "T (iterações por kernel)")]:
        r = q[q.tag == tag]
        if r.empty:
            continue
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        styles = ["-", "--", ":", "-."]
        for k, ((bx, by), rr) in enumerate(r.groupby(["bx", "by"])):
            rr = rr.sort_values(par)
            v = rr.variant.iloc[0]
            ax.plot(rr[par], rr.glups, color=COLOR[v], marker=MARK[v],
                    linestyle=styles[k % 4], label=f"{bx}x{by}")
        ax.set_xlabel(xl)
        ax.set_ylabel("GLUP/s")
        ax.set_title(r.variant.iloc[0])
        ax.legend(fontsize=7, title="bloco", title_fontsize=7)
        save(fig, out, name)
        tables[f"gpu_{tag}"] = r[["variant", "bx", "by", par, "t_comp", "glups", "gbs"]]


def fig_graph(s, out, tables):
    q = s[s.campaign == "gpu_graph"]
    if q.empty:
        return
    q = q.copy()
    q["us_iter"] = q.t_comp / q.iters * 1e6
    base = q[(q.variant == "cuda_naive") & (q.graph == 0)].set_index("n").us_iter
    q["rel"] = q.us_iter / q.n.map(base)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    styles = ["-", "--", ":", "-.", (0, (1, 3))]
    for k, (n, r) in enumerate(q[(q.variant == "cuda_naive") & (q.graph > 0)].groupby("n")):
        r = r.sort_values("graph")
        ax.plot(r.graph, r.rel, color=COLOR["cuda_naive"], marker=MARK["cuda_naive"],
                linestyle=styles[k % 5], label=f"N={n} ({base[n]:.1f} µs/it sem graph)")
    ax.axhline(1, color="#c2c2c2", lw=1)
    ax.set_xscale("log")
    plain_log(ax, "x")
    ax.set_xlabel("lançamentos de kernel por CUDA graph")
    ax.set_ylabel("tempo por iteração / sem graph")
    ax.legend(fontsize=7)
    save(fig, out, "gpu_graph.png")
    tables["gpu_graph"] = q[["variant", "n", "graph", "t_comp", "us_iter", "rel", "glups"]]


def float_table(s, tables):
    q = s[s.campaign.isin(["cpu_float", "gpu_float"])]
    if q.empty:
        return
    p = q.pivot_table(index=["variant", "n"], columns="real", values="t_comp").reset_index()
    if {"float", "double"} <= set(p.columns):
        p["speedup_float"] = p["double"] / p["float"]
    tables["float"] = p


def validation_table(s, tables):
    q = s[~s.variant.str.startswith("copy")]
    v = q.groupby(["variant", "real"]).agg(configs=("n", "size"), n_max=("n", "max"),
                                           max_abs=("max_abs", "max"),
                                           max_rel=("max_rel", "max"),
                                           ok=("ok", lambda x: ",".join(sorted(set(",".join(x).split(",")))))
                                           ).reset_index()
    tables["validacao"] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("-o", "--out", default="analysis/out")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "figs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    d = load(a.run)
    s = summarize(d)
    s.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    tables = {}
    fig_size(s, a.out, tables)
    fig_best(s, a.out, tables)
    fig_threads(s, a.out, tables)
    fig_numa(s, a.out, tables)
    fig_tb(s, a.out, tables)
    fig_gpu_block(s, a.out, tables)
    fig_graph(s, a.out, tables)
    float_table(s, tables)
    validation_table(s, tables)
    for k, t in tables.items():
        t.to_csv(os.path.join(a.out, "tables", f"{k}.csv"), index=False)
        with open(os.path.join(a.out, "tables", f"{k}.tex"), "w") as f:
            f.write(t.to_latex(index=False, float_format="%.4g"))
    print(f"{len(d)} medições, {len(s)} configurações; maior RSD = {s.rsd_pct.max():.1f}%")
    print("validação:\n" + tables["validacao"].to_string(index=False))
    print("figuras:", sorted(os.listdir(os.path.join(a.out, "figs"))))


if __name__ == "__main__":
    main()
