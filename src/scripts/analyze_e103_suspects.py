"""E103: diagnóstico (só leitura) das suspeitas da candidata E101b (sarcômero, ciclo no sangue, colágeno, epicárdio...).

Partes:
  p1  tendência real × prevista por grupo biológico e por gene (pseudobulk cp10k, log2((a+1)/(b+1)));
  p2  painel de genes nomeados (`e103_gene_panel.csv`): trajetória cp10k e fração de células com expressão > 0;
  p3  atribuição (viés do decodificador, γ, freio, segundo passo, sorteio+corte) por conjunto de genes × grupo;
  p4  forma da distribuição por grupo (genes detectados, gene dominante, detecção×média, CV², histograma, máximo);
  p5  variedade/plausibilidade (PCA ajustada no E10.5 real; distância ao vizinho real; dispersão; confiança do kNN);
  p6  por que o epicárdio encolhe (grupos K-means do pipeline × rótulo kNN: composição vs identidade).

Nada é gerado pelo modelo; apenas arquivos existentes são lidos (subamostras, seed 0). Reaproveita o E102
(mapa de grupos, conjuntos, medidas por célula) e o classificador kNN do E094.

    uv run --no-sync python -m src.scripts.analyze_e103_suspects --parts p1 p2 p3 p4 p5 p6
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.scripts.analyze_e102_eda import (GROUP_ORDER, MIN_CELLS, PT, REAL, load_group_map, map_labels, read_pred,
                                          read_real, resolve_gene_sets)

HERE = Path(__file__).resolve().parent
PANEL_CSV = HERE / "e103_gene_panel.csv"
BLOOD = "sangue_eritroide"
HIST_BINS = np.linspace(0, 9.6, 97)
MEAN_EDGES = np.logspace(-2, 3, 11)  # cp10k médio (expm1) por gene
CAP_P4 = 300  # células por grupo nas estatísticas da parte 4 (iguala n entre populações)
Q_LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)

# receita -> pasta (grade para atribuir efeitos)
GRID = {
    "E080_g1": "E080/prod_g1_g1_p15_none", "E080_g15": "E080/prod_g15_g15_p15_none",
    "E084_g15_all": "E084/prod_g15_g15_all", "E085_f0.25": "E085/prod_g1.5_all_f0.25",
    "E085_f0.5": "E085/prod_g1.5_all_f0.5", "E099_f0.2": "E099/gen10k_f0.2",
    "E101_in0.3": "E101/gen10k_f0.2_in0.3", "E101_in0.5": "E101/gen10k_f0.2_in0.5",
}
CAND = PT / "E101/arms/f0.2_in0.3_sangue15_bc0.1/e12_5_f0.2_in0.3_sangue15_bc0.1_1500.h5ad"
TRAJ = ["E8.5", "E9.5", "E10.5", "E101_in0.3|E11.5", "E101_in0.3|E12.5", "E101_in0.3|cand", "E080_g1|E11.5", "E080_g1|E12.5"]
TRAJ_SHORT = {"E8.5": "E8.5", "E9.5": "E9.5", "E10.5": "E10.5", "E101_in0.3|E11.5": "E11.5_E101",
              "E101_in0.3|E12.5": "E12.5pool_E101", "E101_in0.3|cand": "E12.5cand_E101b",
              "E080_g1|E11.5": "E11.5_1a", "E080_g1|E12.5": "E12.5_1a"}
P4_POPS = ["E10.5", "E101_in0.3|insample", "E101_in0.3|E11.5", "E101_in0.3|E12.5", "E101_in0.3|cand", "E080_g1|E12.5"]
P5_POPS = P4_POPS + ["E080_g1|E11.5"]
K = "E101_in0.3"  # receita candidata
S = "E080_g1"  # 1a submissão


# ----------------------------------------------------------------------------- funções puras (testadas)
def logfold(a, b):
    """log2((a+1)/(b+1)) elemento a elemento; a e b em cp10k."""
    return np.log2((np.asarray(a, float) + 1.0) / (np.asarray(b, float) + 1.0))


def trend_stats(d, p, keep=None, thr: float = 1.0) -> dict:
    """Compara a tendência real `d` com a prevista `p` (vetores por gene): Pearson, Spearman, inclinação OLS de p em d
    e fração dos genes com |p|>thr cujo d tem sinal oposto (entre os com d != 0)."""
    from scipy.stats import spearmanr
    d = np.asarray(d, float); p = np.asarray(p, float)
    if keep is not None:
        k = np.asarray(keep, bool); d, p = d[k], p[k]
    out = {"n_genes": int(len(d)), "n_genes_absp_gt": int((np.abs(p) > thr).sum())}
    if len(d) < 3 or d.std() == 0 or p.std() == 0:
        return out | {"pearson": np.nan, "spearman": np.nan, "slope": np.nan, "frac_oposto": np.nan}
    dc = d - d.mean(); slope = float((dc * (p - p.mean())).sum() / (dc ** 2).sum())
    big = (np.abs(p) > thr) & (d != 0)
    opp = float((np.sign(d[big]) != np.sign(p[big])).mean()) if big.any() else np.nan
    return out | {"pearson": float(np.corrcoef(d, p)[0, 1]), "spearman": float(spearmanr(d, p)[0]),
                  "slope": slope, "frac_oposto": opp}


def detection_curve(mean, frac, edges=MEAN_EDGES) -> pd.DataFrame:
    """Por bin de média (cp10k, intervalo [lo, hi)): nº de genes e fração média de células com expressão > 0."""
    mean = np.asarray(mean, float); frac = np.asarray(frac, float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mean >= lo) & (mean < hi)
        rows.append({"bin_lo": lo, "bin_hi": hi, "n_genes": int(m.sum()),
                     "mean_frac": float(frac[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def cv2_curve(mean, var, edges=MEAN_EDGES) -> pd.DataFrame:
    """Mediana do CV² (var/mean²) por bin de média; só genes com média > 0."""
    mean = np.asarray(mean, float); var = np.asarray(var, float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mean >= lo) & (mean < hi) & (mean > 0)
        rows.append({"bin_lo": lo, "bin_hi": hi, "n_genes": int(m.sum()),
                     "cv2_mediana": float(np.median(var[m] / mean[m] ** 2)) if m.any() else np.nan})
    return pd.DataFrame(rows)


def decompose(s_ref, e_ref, s_pred, e_pred) -> dict:
    """Fração total do grupo = Σ_k s_k e_k (s = parcela do K-means k, e = fração do grupo no K-means k).
    Δ = Σ (s'-s) e  [composição: o K-means encolheu/cresceu]  +  Σ s' (e'-e)  [identidade: células mudaram de rótulo]."""
    s_ref, e_ref, s_pred, e_pred = (np.nan_to_num(np.asarray(v, float)) for v in (s_ref, e_ref, s_pred, e_pred))
    return {"total_ref": float((s_ref * e_ref).sum()), "total_pred": float((s_pred * e_pred).sum()),
            "efeito_composicao": float(((s_pred - s_ref) * e_ref).sum()),
            "efeito_identidade": float((s_pred * (e_pred - e_ref)).sum())}


def centroid_dispersion(emb) -> float:
    emb = np.asarray(emb, float)
    return float(np.linalg.norm(emb - emb.mean(0), axis=1).mean())


# ----------------------------------------------------------------------------- resumos por população
def group_stats(X, grupo, cap=None, seed=0, quant=False):
    """Por grupo: n, média/variância (ddof=1) de expm1, fração >0, máximo de X, histograma dos valores não nulos de X
    e (opcional) quantis. `cap` limita as células por grupo (sorteio com seed)."""
    rng = np.random.default_rng(seed); ng = X.shape[1]; out = {}
    for g in sorted(set(grupo)):
        idx = np.flatnonzero(grupo == g)
        if cap and len(idx) > cap: idx = np.sort(rng.choice(idx, cap, replace=False))
        n = len(idx); s = np.zeros(ng); ss = np.zeros(ng); nz = np.zeros(ng); mx = np.zeros(ng, np.float32)
        hist = np.zeros(len(HIST_BINS) - 1); vals = []
        for a in range(0, n, 500):
            x = X[idx[a:a + 500]]; u = np.expm1(x.astype(np.float64))
            s += u.sum(0); ss += (u ** 2).sum(0); nz += (x > 0).sum(0); mx = np.maximum(mx, x.max(0))
            pos = x[x > 0]; hist += np.histogram(pos, HIST_BINS)[0]
            if quant: vals.append(pos)
        mean = s / n
        var = (ss - n * mean ** 2) / (n - 1) if n > 1 else np.zeros(ng)
        d = {"n": n, "mean": mean.astype(np.float32), "var": np.maximum(var, 0).astype(np.float32),
             "frac": (nz / n).astype(np.float32), "max": mx, "hist": hist}
        if quant: d["quant"] = np.quantile(np.concatenate(vals), Q_LEVELS) if vals else np.full(len(Q_LEVELS), np.nan)
        out[g] = d
    return out


def cell_stats(X, chunk=1000):
    n = X.shape[0]; tot = np.zeros(n); ng = np.zeros(n); dom = np.zeros(n)
    for a in range(0, n, chunk):
        x = np.asarray(X[a:a + chunk]); u = np.expm1(x.astype(np.float64)); t = u.sum(1)
        tot[a:a + chunk] = t; ng[a:a + chunk] = (x > 0).sum(1); dom[a:a + chunk] = u.max(1) / np.maximum(t, 1e-12)
    return tot, ng, dom


def pop_specs() -> dict:
    """nome -> (tipo, caminho, n máximo)."""
    specs = {k: ("real", v, None) for k, v in REAL.items()}
    for r, d in GRID.items():
        d = PT / d
        for tag, pat in (("insample", "e10_5_insample*.h5ad"), ("E11.5", "e11_5_pred_*.h5ad"), ("E12.5", "e12_5_rollout*.h5ad")):
            f = sorted(d.glob(pat))
            if f: specs[f"{r}|{tag}"] = ("pred", f[0], 5000)
    specs[f"{K}|cand"] = ("pred", CAND, 5000)
    return specs


def needed(parts) -> list:
    if "p3" in parts: return list(pop_specs())
    keys = set(TRAJ) if ({"p1", "p2", "p6"} & set(parts)) else set()
    if {"p4", "p5"} & set(parts): keys |= set(P5_POPS)
    if "p6" in parts: keys |= {f"{K}|E11.5", f"{K}|E12.5", f"{K}|cand", f"{S}|E11.5", f"{S}|E12.5"}
    return [k for k in pop_specs() if k in keys]


class Ref:
    """PCA do E10.5 real (4.000 células, seed): 3.000 de referência + 1.000 retidas; HVGs por variância em X."""

    def __init__(self, args, log):
        from sklearn.decomposition import PCA
        from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
        X, lab, genes = read_real(REAL["E10.5"], args.n_real, args.seed)
        rng = np.random.default_rng(args.seed + 1); perm = rng.permutation(len(X))
        self.hold = np.sort(perm[:1000]); self.ref = np.sort(perm[1000:])
        Xr = X[self.ref]; self.hv = np.sort(np.argsort(-Xr.var(0), kind="stable")[:2000])
        self.mu = Xr[:, self.hv].mean(0); self.sd = np.maximum(Xr[:, self.hv].std(0), 1e-3)
        self.pca = PCA(50, random_state=args.seed).fit((Xr[:, self.hv] - self.mu) / self.sd)
        self.emb_ref = self.pca.transform((Xr[:, self.hv] - self.mu) / self.sd)
        self.nn = NearestNeighbors(n_neighbors=1).fit(self.emb_ref)
        self.knn = KNeighborsClassifier(15).fit(self.emb_ref, lab[self.ref])
        self.var_explained = float(self.pca.explained_variance_ratio_.sum())
        log(f"ref PCA: {len(self.ref)} ref / {len(self.hold)} retidas; var explicada {self.var_explained:.3f}")

    def embed(self, X):
        return self.pca.transform((np.asarray(X[:, self.hv], np.float32) - self.mu) / self.sd)


def summarize(name, spec, ctx, args, log):
    safe = name.replace("|", "__")
    cache = ctx["out"] / "summaries" / f"{safe}.joblib"
    if cache.exists() and not args.recompute: return joblib.load(cache)
    kind, path, nmax = spec
    if kind == "real":
        X, lab_off, genes = read_real(path, args.n_real, args.seed); gid = None
    else:
        X, gid, genes = read_pred(path, args.n_pred, args.seed); lab_off = None
    assert list(genes) == list(ctx["genes"]), f"genes diferentes em {path}"
    clf = ctx["clf"]; emb94 = clf.embed(X); proba = clf.knn.predict_proba(emb94)
    lab94 = clf.knn.classes_[proba.argmax(1)].astype(str); conf94 = proba.max(1)
    fine = lab_off if kind == "real" else lab94
    grupo, _ = map_labels(fine, ctx["gmap"])
    emb = ctx["ref"].embed(X)
    nnd = ctx["ref"].nn.kneighbors(emb)[0][:, 0]
    pr = ctx["ref"].knn.predict_proba(emb); own_lab = ctx["ref"].knn.classes_[pr.argmax(1)]; own_conf = pr.max(1)
    tot, ng, dom = cell_stats(X)
    summ = {"name": name, "path": str(path), "n": int(X.shape[0]), "fine": fine, "grupo": grupo, "gid": gid,
            "lab94": lab94, "conf94": conf94, "own_lab": own_lab.astype(str), "own_conf": own_conf, "nn_dist": nnd,
            "emb": emb.astype(np.float32), "tot": tot, "ngenes": ng, "dom": dom,
            "full": group_stats(X, grupo, None, args.seed), "p4": group_stats(X, grupo, CAP_P4, args.seed, quant=True)}
    cache.parent.mkdir(parents=True, exist_ok=True); joblib.dump(summ, cache, compress=3)
    log(f"{name}: {X.shape} resumido"); del X
    return summ


# ----------------------------------------------------------------------------- acesso a pseudobulks
def pb(summ, group, key="mean", min_cells=MIN_CELLS):
    """Vetor por gene do grupo (ou 'todas'/'fora_sangue'); None se < min_cells células."""
    full = summ["full"]
    if group in ("todas", "fora_sangue"):
        gs = [g for g in full if group == "todas" or g != BLOOD]
        n = sum(full[g]["n"] for g in gs)
        if n < min_cells: return None, n
        return sum(full[g]["n"] * full[g][key].astype(np.float64) for g in gs) / n, n
    if group not in full or full[group]["n"] < min_cells: return None, full.get(group, {"n": 0})["n"]
    return full[group][key].astype(np.float64), full[group]["n"]


def set_value(summ, group, idx):
    v, n = pb(summ, group)
    return (np.nan if v is None else float(v[idx].sum())), n


# ----------------------------------------------------------------------------- partes
def part1(S_, ctx, out, res, log):
    genes = ctx["genes"]; sets = ctx["sets"]; res["p1"] = {}
    stages_E101 = {"d1": ("E9.5", "E8.5"), "d2": ("E10.5", "E9.5"), "p1": (f"{K}|E11.5", "E10.5"),
                   "p2": (f"{K}|E12.5", f"{K}|E11.5")}
    stages_1a = {"d1": ("E9.5", "E8.5"), "d2": ("E10.5", "E9.5"), "p1": (f"{S}|E11.5", "E10.5"), "p2": (f"{S}|E12.5", f"{S}|E11.5")}
    rows = []; top_rows = []
    for rec, st in (("E101", stages_E101), ("1a_sub", stages_1a)):
        chain = ["E8.5", "E9.5", "E10.5", st["p1"][0], st["p2"][0]]
        for g in GROUP_ORDER:
            P = {s: pb(S_[s], g) for s in chain}
            if any(P[s][0] is None for s in chain[1:]): continue  # precisa de E9.5..E12.5 ao menos
            has85 = P["E8.5"][0] is not None
            L = {k: logfold(P[a][0], P[b][0]) for k, (a, b) in st.items() if P[a][0] is not None and P[b][0] is not None}
            def keepset(stages): return np.max([P[s][0] for s in stages], axis=0) >= 1.0
            row = {"receita": rec, "grupo": g, **{f"n_{s}": P[s][1] for s in chain}}
            for tag, (x, y, stg) in {"d2_p1": ("d2", "p1", ["E9.5", "E10.5", st["p1"][0]]),
                                     "d2_p2": ("d2", "p2", ["E9.5", "E10.5", st["p1"][0], st["p2"][0]]),
                                     "p1_p2": ("p1", "p2", ["E10.5", st["p1"][0], st["p2"][0]]),
                                     "d1_d2": ("d1", "d2", ["E8.5", "E9.5", "E10.5"])}.items():
                if x not in L or y not in L: continue
                ts = trend_stats(L[x], L[y], keepset(stg))
                row |= {f"{tag}_{k}": v for k, v in ts.items()}
            rows.append(row)
            if rec == "E101":
                ptot = logfold(P[chain[4]][0], P["E10.5"][0]); keep = keepset(["E10.5", chain[3], chain[4], "E9.5"])
                cand_v = pb(S_[f"{K}|cand"], g); s1_v = pb(S_[f"{S}|E12.5"], g); s1_11 = pb(S_[f"{S}|E11.5"], g)
                score = np.where(keep, ptot, np.nan)
                order = np.argsort(np.nan_to_num(score, nan=0.0))
                valid = np.flatnonzero(keep)
                srt = valid[np.argsort(ptot[valid])]
                for direc, ids in (("sobe", srt[::-1][:40]), ("desce", srt[:40])):
                    for i in ids:
                        r = {"grupo": g, "direcao": direc, "gene": genes[i], "logfc_p1": L["p1"][i], "logfc_p2": L["p2"][i],
                             "logfc_total": ptot[i], "d1": L["d1"][i] if "d1" in L else np.nan, "d2": L["d2"][i]}
                        for s in TRAJ:
                            v = pb(S_[s], g)[0]; r[f"cp10k_{TRAJ_SHORT[s]}"] = np.nan if v is None else v[i]
                        top_rows.append(r)
    tab = pd.DataFrame(rows); tab.to_csv(out / "p1_tendencia_grupos.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out / "p1_top_genes_E101.csv", index=False)
    res["p1"]["tendencia"] = tab[["receita", "grupo", "d2_p1_n_genes", "d2_p1_pearson", "d2_p1_slope",
                                  "d2_p1_frac_oposto", "d1_d2_pearson", "p1_p2_pearson"]].round(3).to_dict("records")
    # conjuntos: trajetória e log-folds por grupo
    srows = []
    for name, sdef in sets.items():
        idx = sdef["idx"]
        for g in GROUP_ORDER:
            vals = {}
            for s in TRAJ:
                v, n = set_value(S_[s], g, idx); vals[TRAJ_SHORT[s]] = v
            r = {"conjunto": name, "grupo": g, **{f"cp10k_{k}": v for k, v in vals.items()}}
            r |= {"lf_d1": logfold(vals["E9.5"], vals["E8.5"]), "lf_d2": logfold(vals["E10.5"], vals["E9.5"]),
                  "lf_p1_E101": logfold(vals["E11.5_E101"], vals["E10.5"]), "lf_p2_E101": logfold(vals["E12.5pool_E101"], vals["E11.5_E101"]),
                  "lf_p1_1a": logfold(vals["E11.5_1a"], vals["E10.5"]), "lf_p2_1a": logfold(vals["E12.5_1a"], vals["E11.5_1a"])}
            srows.append(r)
    pd.DataFrame(srows).to_csv(out / "p1_conjuntos_trajetoria.csv", index=False)
    log("p1 ok")


def part2(S_, ctx, out, res, log):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    panel = pd.read_csv(PANEL_CSV); pos = ctx["pos"]; rows = []; ausentes = []
    for _, r in panel.iterrows():
        if r["gene"] not in pos: ausentes.append(r["gene"]); continue
        i = pos[r["gene"]]
        for s in TRAJ:
            m, n = pb(S_[s], r["grupo_de_interesse"], "mean", min_cells=1); f, _ = pb(S_[s], r["grupo_de_interesse"], "frac", min_cells=1)
            rows.append({"gene": r["gene"], "grupo": r["grupo_de_interesse"], "pop": TRAJ_SHORT[s], "n_cel": n,
                         "cp10k": np.nan if m is None else m[i], "frac_expr": np.nan if f is None else f[i]})
    long = pd.DataFrame(rows); long.to_csv(out / "p2_painel_longo.csv", index=False)
    wide = long.pivot_table(index=["grupo", "gene"], columns="pop", values="cp10k", sort=False)[[TRAJ_SHORT[s] for s in TRAJ]]
    wide.to_csv(out / "p2_painel_cp10k.csv")
    fw = long.pivot_table(index=["grupo", "gene"], columns="pop", values="frac_expr", sort=False)[[TRAJ_SHORT[s] for s in TRAJ]]
    fw.to_csv(out / "p2_painel_frac.csv")
    w = wide.copy()
    w["lf_E10.5_vs_E9.5"] = logfold(w["E10.5"], w["E9.5"]); w["lf_pool_vs_E10.5"] = logfold(w["E12.5pool_E101"], w["E10.5"])
    w["lf_cand_vs_E10.5"] = logfold(w["E12.5cand_E101b"], w["E10.5"]); w["lf_1a_vs_E10.5"] = logfold(w["E12.5_1a"], w["E10.5"])
    w.to_csv(out / "p2_painel_resumo.csv")
    res["p2"] = {"genes_ausentes": sorted(set(ausentes))}
    top = w.reindex(w["lf_pool_vs_E10.5"].abs().sort_values(ascending=False).index).head(25)
    res["p2"]["maiores_mudancas_pool_vs_E10.5"] = [dict(grupo=i[0], gene=i[1], **{k: round(float(v), 3) for k, v in row.items()}) for i, row in top.iterrows()]
    xs = {"E8.5": 0, "E9.5": 1, "E10.5": 2, "E11.5_E101": 3, "E12.5pool_E101": 4, "E12.5cand_E101b": 4.15, "E11.5_1a": 3, "E12.5_1a": 4}
    for g in panel["grupo_de_interesse"].unique():
        sub = long[long["grupo"] == g]; genes_g = list(dict.fromkeys(sub["gene"]))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5)); cmap = plt.get_cmap("tab20")
        for k, gene in enumerate(genes_g):
            d = sub[sub["gene"] == gene].set_index("pop")
            for ax, col in zip(axes, ("cp10k", "frac_expr")):
                y = [d.loc[p, col] if p in d.index else np.nan for p in ["E8.5", "E9.5", "E10.5", "E11.5_E101", "E12.5pool_E101"]]
                ax.plot([0, 1, 2, 3, 4], np.array(y) + (1 if col == "cp10k" else 0), "-o", ms=3, color=cmap(k % 20), label=gene)
                y1 = [d.loc[p, col] for p in ["E10.5", "E11.5_1a", "E12.5_1a"]]
                ax.plot([2, 3, 4], np.array(y1) + (1 if col == "cp10k" else 0), "--", color=cmap(k % 20), alpha=.6)
        axes[0].set_yscale("log"); axes[0].set_ylabel("cp10k + 1 (pseudobulk)"); axes[1].set_ylabel("fração de células com X > 0")
        for ax in axes:
            ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["E8.5", "E9.5", "E10.5", "E11.5", "E12.5"]); ax.grid(alpha=.3)
        axes[1].legend(fontsize=6, ncol=2, loc="center left", bbox_to_anchor=(1.01, .5))
        fig.suptitle(f"{g}: contínuo = reais + E101 (pool); tracejado = 1a submissão a partir do E10.5"); fig.tight_layout()
        fig.savefig(out / f"fig_p2_{g}.png", dpi=110); plt.close(fig)
    log("p2 ok")


P3_ROWS = [("sarcomero", "cardiomiocitos"), ("mesenquima_colageno", "epicardio_pericardio"),
           ("mesenquima_colageno", "endocardio_valvar"), ("mesenquima_colageno", "progenitores_cardiacos"),
           ("epicardio", "epicardio_pericardio"), ("ciclo_celular", BLOOD), ("ciclo_celular", "cardiomiocitos"),
           ("globinas", "fora_sangue"), ("globinas", "cardiomiocitos"), ("ribossomais", "todas"),
           ("ribossomais", "cardiomiocitos"), ("ribossomais", BLOOD), ("mitocondriais", "todas"),
           ("mitocondriais", "cardiomiocitos"), ("mitocondriais", BLOOD)]
P3_STEPS = [
    ("d2_real_E10.5/E9.5", "E10.5", "E9.5"), ("d2_pred_insample/E9.5", f"{K}|insample", "E9.5"),
    ("a_vies_insample/E10.5real", f"{K}|insample", "E10.5"),
    ("p1_g1_sem_freio/E10.5real", f"{S}|E11.5", "E10.5"),
    ("b_gamma1->1.5_sem_freio", "E080_g15|E11.5", f"{S}|E11.5"),
    ("c_freio0_(g1.5)", "E084_g15_all|E11.5", "E080_g15|E11.5"), ("c_freio0.25", "E085_f0.25|E11.5", "E080_g15|E11.5"),
    ("c_freio0.5", "E085_f0.5|E11.5", "E080_g15|E11.5"), ("c_freio0.2", "E099_f0.2|E11.5", "E080_g15|E11.5"),
    ("c2_dentro_sangue0.3", f"{K}|E11.5", "E099_f0.2|E11.5"), ("c2_dentro_sangue0.5", "E101_in0.5|E11.5", "E099_f0.2|E11.5"),
    ("p1_total_E101/E10.5real", f"{K}|E11.5", "E10.5"),
    ("d_passo2_E101_pool/E11.5", f"{K}|E12.5", f"{K}|E11.5"), ("d_passo2_1a/E11.5", f"{S}|E12.5", f"{S}|E11.5"),
    ("e_sorteio_corte_cand/pool", f"{K}|cand", f"{K}|E12.5"),
    ("total_cand/E10.5real", f"{K}|cand", "E10.5"), ("total_1a/E10.5real", f"{S}|E12.5", "E10.5"),
]


def part3(S_, ctx, out, res, log):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    sets = ctx["sets"]; pops = list(S_); rows = []
    for name, sdef in sets.items():
        for g in list(GROUP_ORDER) + ["todas", "fora_sangue"]:
            for p in pops:
                v, n = set_value(S_[p], g, sdef["idx"]); rows.append({"conjunto": name, "grupo": g, "pop": p, "n_cel": n, "cp10k": v})
    long = pd.DataFrame(rows); long.to_csv(out / "p3_conjuntos_por_grupo_longo.csv", index=False)
    wide = long.pivot_table(index=["conjunto", "grupo"], columns="pop", values="cp10k", sort=False)
    attrib = []
    for name, g in P3_ROWS:
        v = wide.loc[(name, g)]; r = {"conjunto": name, "grupo": g, **{f"cp10k[{p}]": v.get(p, np.nan) for p in pops}}
        for lab, a, b in P3_STEPS: r[f"lf[{lab}]"] = logfold(v.get(a, np.nan), v.get(b, np.nan))
        attrib.append(r)
    A = pd.DataFrame(attrib); A.to_csv(out / "p3_atribuicao.csv", index=False)
    # qualidade por arquivo
    q = []
    for p in pops:
        s = S_[p]; q.append({"pop": p, "n": s["n"], "soma_expm1_media": s["tot"].mean(), "soma_expm1_min": s["tot"].min(),
                             "soma_expm1_max": s["tot"].max(), "genes_det_media": s["ngenes"].mean(),
                             "genes_det_mediana": float(np.median(s["ngenes"])), "genes_det_p5": float(np.quantile(s["ngenes"], .05)),
                             "genes_det_p95": float(np.quantile(s["ngenes"], .95)), "fracao_dominante_mediana": float(np.median(s["dom"]))})
    pd.DataFrame(q).to_csv(out / "p3_qualidade_por_arquivo.csv", index=False)
    labs = [l for l, _, _ in P3_STEPS]
    M = np.array([[r[f"lf[{l}]"] for l in labs] for r in attrib])
    fig, ax = plt.subplots(figsize=(15, 7)); vmax = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(attrib))); ax.set_yticklabels([f"{r['conjunto']} | {r['grupo']}" for r in attrib], fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, label="log2((a+1)/(b+1)) do cp10k do conjunto"); fig.tight_layout(); fig.savefig(out / "fig_p3_atribuicao.png", dpi=120); plt.close(fig)
    res["p3"] = {"atribuicao": A.round(3).to_dict("records"), "qualidade": pd.DataFrame(q).round(3).to_dict("records")}
    log("p3 ok")


def part4(S_, ctx, out, res, log):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cells, curves, mx_rows, hist_rows, quant_rows = [], [], [], [], []
    for p in P4_POPS:
        s = S_[p]
        for g in GROUP_ORDER:
            m = s["grupo"] == g
            if m.sum() < 50: continue
            cells.append({"pop": p, "grupo": g, "n": int(m.sum()), "genes_det_mediana": float(np.median(s["ngenes"][m])),
                          "genes_det_media": float(s["ngenes"][m].mean()), "fracao_dominante_mediana": float(np.median(s["dom"][m])),
                          "fracao_dominante_media": float(s["dom"][m].mean())})
            st = s["p4"][g]; mean = st["mean"].astype(float)
            dc = detection_curve(mean, st["frac"]).merge(cv2_curve(mean, st["var"]), on=["bin_lo", "bin_hi", "n_genes"])
            dc.insert(0, "grupo", g); dc.insert(0, "pop", p); dc.insert(2, "n_cel_p4", st["n"]); curves.append(dc)
            for b, v in enumerate(st["hist"] / max(st["hist"].sum(), 1)):
                hist_rows.append({"pop": p, "grupo": g, "x_centro": (HIST_BINS[b] + HIST_BINS[b + 1]) / 2, "densidade": v})
            quant_rows.append({"pop": p, "grupo": g, **{f"q{q}": v for q, v in zip(Q_LEVELS, st["quant"])}})
            if "E10.5" in S_ and g in S_["E10.5"]["p4"] and p != "E10.5":
                rmx = S_["E10.5"]["p4"][g]["max"]; d = st["max"] - rmx; ok = rmx > 0
                mx_rows.append({"pop": p, "grupo": g, "n_genes_ref": int(ok.sum()), "dif_max_mediana": float(np.median(d[ok])),
                                "frac_genes_max_acima_real_0.5": float((d[ok] > 0.5).mean()), "frac_genes_max_abaixo_real_0.5": float((d[ok] < -0.5).mean()),
                                "genes_com_max_zero_prev_e_real_pos": float((st["max"][ok] == 0).mean()),
                                "max_global_prev": float(st["max"].max()), "max_global_real": float(rmx.max())})
    C = pd.concat(curves); C.to_csv(out / "p4_curvas_deteccao_cv2.csv", index=False)
    pd.DataFrame(cells).to_csv(out / "p4_celula_por_grupo.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(out / "p4_hist_nao_nulos.csv", index=False)
    pd.DataFrame(quant_rows).to_csv(out / "p4_quantis_nao_nulos.csv", index=False)
    pd.DataFrame(mx_rows).to_csv(out / "p4_maximo_por_gene.csv", index=False)
    # resumo: razão de CV² e dif. de detecção vs real, por pop × grupo (bins com ≥30 genes nos dois)
    summ = []
    for (p, g), d in C.groupby(["pop", "grupo"]):
        if p == "E10.5": continue
        r = C[(C["pop"] == "E10.5") & (C["grupo"] == g)]
        if r.empty: continue
        mm = d.merge(r, on=["bin_lo", "bin_hi"], suffixes=("", "_r")); mm = mm[(mm["n_genes"] >= 30) & (mm["n_genes_r"] >= 30)]
        if mm.empty: continue
        summ.append({"pop": p, "grupo": g, "bins": len(mm), "log2_cv2_prev/real_medio": float(np.log2(mm["cv2_mediana"] / mm["cv2_mediana_r"]).mean()),
                     "dif_deteccao_media(prev-real)": float((mm["mean_frac"] - mm["mean_frac_r"]).mean())})
    SM = pd.DataFrame(summ); SM.to_csv(out / "p4_resumo_vs_real.csv", index=False)
    res["p4"] = {"celula": pd.DataFrame(cells).round(4).to_dict("records"), "resumo_vs_real": SM.round(3).to_dict("records"),
                 "maximo": pd.DataFrame(mx_rows).round(3).to_dict("records")}
    show = ["cardiomiocitos", "endocardio_valvar", "epicardio_pericardio", BLOOD]
    for fname, col, ylab, log_y in (("fig_p4_deteccao_media.png", "mean_frac", "fração de células > 0", False),
                                    ("fig_p4_cv2.png", "cv2_mediana", "CV² mediano", True)):
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, g in zip(axes, show):
            for p in P4_POPS:
                d = C[(C["pop"] == p) & (C["grupo"] == g) & (C["n_genes"] >= 10)]
                if len(d): ax.plot(np.sqrt(d["bin_lo"] * d["bin_hi"]), d[col], "-o", ms=3, label=p)
            ax.set_xscale("log"); ax.set_title(g); ax.set_xlabel("média cp10k do gene"); ax.set_ylabel(ylab); ax.grid(alpha=.3)
            if log_y: ax.set_yscale("log")
        axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out / fname, dpi=110); plt.close(fig)
    H = pd.DataFrame(hist_rows)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, g in zip(axes, show):
        for p in P4_POPS:
            d = H[(H["pop"] == p) & (H["grupo"] == g)]
            if len(d): ax.plot(d["x_centro"], d["densidade"], label=p)
        ax.set_title(g); ax.set_xlabel("X = log1p(cp10k), valores > 0"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(out / "fig_p4_hist.png", dpi=110); plt.close(fig)
    log("p4 ok")


def part5(S_, ctx, out, res, log):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ref = ctx["ref"]; real = S_["E10.5"]; hold = ref.hold
    rows, grows, drows, crows = [], [], [], []
    ref_med = float(np.median(real["nn_dist"][hold]))
    def add_pop(p, nnd, own_conf, c94, grupo, emb, note=""):
        rows.append({"pop": p, "n": len(nnd), "nn_media": nnd.mean(), "nn_mediana": np.median(nnd), "nn_p90": np.quantile(nnd, .9),
                     "nn_p99": np.quantile(nnd, .99), "razao_mediana_vs_retidas": np.median(nnd) / ref_med, "nota": note})
        crows.append({"pop": p, "own_conf_media": own_conf.mean(), "own_conf_mediana": np.median(own_conf), "own_frac_conf<0.6": (own_conf < .6).mean(),
                      "e094_maxproba_media": c94.mean(), "e094_maxproba_mediana": np.median(c94), "e094_frac<0.6": (c94 < .6).mean(), "nota": note})
        for g in GROUP_ORDER:
            m = grupo == g
            if m.sum() < 50: continue
            grows.append({"pop": p, "grupo": g, "n": int(m.sum()), "nn_mediana": np.median(nnd[m]), "own_conf_media": own_conf[m].mean()})
            drows.append({"pop": p, "grupo": g, "n": int(m.sum()), "dispersao_centroide": centroid_dispersion(emb[m])})
    add_pop("E10.5 real retidas (1000)", real["nn_dist"][hold], real["own_conf"][hold], real["conf94"][hold], real["grupo"][hold], real["emb"][hold],
            "referência; conf94 em treino do E094")
    # dispersão real: todas as 4.000 (por grupo oficial)
    for g in GROUP_ORDER:
        m = real["grupo"] == g
        if m.sum() >= 50: drows.append({"pop": "E10.5 real (4000)", "grupo": g, "n": int(m.sum()), "dispersao_centroide": centroid_dispersion(real["emb"][m])})
    for p in P5_POPS[1:]:
        s = S_[p]; add_pop(p, s["nn_dist"], s["own_conf"], s["conf94"], s["grupo"], s["emb"])
    D = pd.DataFrame(rows); D.to_csv(out / "p5_distancia_vizinho_real.csv", index=False)
    pd.DataFrame(grows).to_csv(out / "p5_distancia_por_grupo.csv", index=False)
    DD = pd.DataFrame(drows); DD.to_csv(out / "p5_dispersao_por_grupo.csv", index=False)
    pd.DataFrame(crows).to_csv(out / "p5_confianca_knn.csv", index=False)
    # razão de dispersão vs real
    base = DD[DD["pop"] == "E10.5 real (4000)"].set_index("grupo")["dispersao_centroide"]
    DD2 = DD[~DD["pop"].str.startswith("E10.5 real")].copy(); DD2["razao_vs_real"] = DD2.apply(lambda r: r["dispersao_centroide"] / base.get(r["grupo"], np.nan), axis=1)
    DD2.to_csv(out / "p5_dispersao_razao_vs_real.csv", index=False)
    # ambíguas
    from src.scripts.e086_celltype_knn import to_class
    arows = []
    for p in (f"{K}|cand", f"{K}|E12.5", f"{K}|E11.5", f"{S}|E12.5"):
        s = S_[p]; cls = to_class(s["lab94"]); amb = cls == "ambiguous"
        arows.append({"pop": p, "rotulo_fino": "TOTAL_ambiguous", "n": int(amb.sum()), "frac_pop": amb.mean(), "conf94_media": s["conf94"][amb].mean(),
                      "own_conf_media": s["own_conf"][amb].mean(), "concorda_own": float((s["own_lab"][amb] == s["lab94"][amb]).mean())})
        for lab in sorted(set(s["lab94"][amb])):
            m = amb & (s["lab94"] == lab)
            arows.append({"pop": p, "rotulo_fino": lab, "n": int(m.sum()), "frac_pop": m.mean(), "conf94_media": s["conf94"][m].mean(),
                          "own_conf_media": s["own_conf"][m].mean(), "concorda_own": float((s["own_lab"][m] == s["lab94"][m]).mean())})
    real_amb = to_class(real["fine"]) == "ambiguous"
    arows.append({"pop": "E10.5 real (rótulo oficial)", "rotulo_fino": "TOTAL_ambiguous", "n": int(real_amb.sum()), "frac_pop": real_amb.mean()})
    pd.DataFrame(arows).to_csv(out / "p5_ambiguas.csv", index=False)
    res["p5"] = {"referencia_mediana_nn_retidas": ref_med, "var_explicada_pca": ref.var_explained,
                 "distancia": D.round(4).to_dict("records"), "confianca": pd.DataFrame(crows).round(4).to_dict("records"),
                 "dispersao_razao": DD2.round(3).to_dict("records"), "ambiguas": pd.DataFrame(arows).round(4).to_dict("records")}
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    data = [real["nn_dist"][hold]] + [S_[p]["nn_dist"] for p in P5_POPS[1:]]; labs = ["E10.5 retidas"] + P5_POPS[1:]
    axes[0].boxplot(data, tick_labels=labs, showfliers=False); axes[0].set_ylabel("distância (PCA 50) ao vizinho real mais próximo")
    axes[0].tick_params(axis="x", rotation=60, labelsize=7)
    data = [real["own_conf"][hold]] + [S_[p]["own_conf"] for p in P5_POPS[1:]]
    axes[1].boxplot(data, tick_labels=labs, showfliers=False); axes[1].set_ylabel("confiança do kNN (fração de 15 vizinhos)")
    axes[1].tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_p5_distancias.png", dpi=110); plt.close(fig)
    log("p5 ok")


def part6(S_, ctx, out, res, log):
    km = pd.read_csv(PT / "E102/kmeans_passo1_E10.5real.csv")
    comp_cols = {g: f"comp_{g}" for g in GROUP_ORDER}
    s_real = km.set_index("kmeans")["prop_origem"].reindex(range(32)).fillna(0.0).to_numpy()
    E_real = {g: km.set_index("kmeans")[c].reindex(range(32)).fillna(0.0).to_numpy() for g, c in comp_cols.items()}
    epi_groups = [int(k) for k in km["kmeans"][km["comp_epicardio_pericardio"] >= 0.5]]
    pops = [f"{K}|E11.5", f"{K}|E12.5", f"{K}|cand", f"{S}|E11.5", f"{S}|E12.5"]
    rows, dec_rows, fine_rows, summary = [], [], [], []
    for p in pops:
        s = S_[p]; gid = s["gid"].astype(int); n = len(gid)
        sh = np.bincount(gid, minlength=32) / n
        E = {g: np.array([(s["grupo"][gid == k] == g).mean() if (gid == k).any() else 0.0 for k in range(32)]) for g in GROUP_ORDER}
        for g in GROUP_ORDER:
            d = decompose(s_real, E_real[g], sh, E[g]); dec_rows.append({"pop": p, "grupo": g, **d})
        for k in range(32):
            rows.append({"pop": p, "kmeans": k, "share_pred": sh[k], "share_real": s_real[k], "n_pred": int((gid == k).sum()),
                         "pureza_real": float(km.set_index("kmeans").loc[k, "pureza"]) if k in km["kmeans"].values else np.nan,
                         "dominante_real": km.set_index("kmeans")["grupo_dominante"].get(k, ""), "epi_real": E_real["epicardio_pericardio"][k],
                         **{f"pred_{g}": E[g][k] for g in GROUP_ORDER}})
        m = np.isin(gid, epi_groups); lab = s["fine"][m]
        for l, c in pd.Series(lab).value_counts().items(): fine_rows.append({"pop": p, "rotulo_kNN_em_grupos_epi": l, "n": int(c), "frac": c / m.sum()})
        epi_cells = s["grupo"] == "epicardio_pericardio"
        summary.append({"pop": p, "n": n, "share_em_grupos_epi": float(m.mean()), "share_real_em_grupos_epi": float(s_real[epi_groups].sum()),
                        "frac_epi_kNN_dentro_grupos_epi": float((s["grupo"][m] == "epicardio_pericardio").mean()) if m.any() else np.nan,
                        "frac_epi_real_dentro_grupos_epi(ponderada)": float((s_real[epi_groups] * E_real["epicardio_pericardio"][epi_groups]).sum() / s_real[epi_groups].sum()),
                        "frac_epi_total_kNN": float(epi_cells.mean()), "frac_epi_total_real": float((s_real * E_real["epicardio_pericardio"]).sum()),
                        "frac_celulas_epi_kNN_originadas_em_grupos_epi": float(m[epi_cells].mean()) if epi_cells.any() else np.nan,
                        "n_amostra_e_grupos_epi": int(m.sum())})
    pd.DataFrame(rows).to_csv(out / "p6_kmeans_composicao.csv", index=False)
    DEC = pd.DataFrame(dec_rows); DEC.to_csv(out / "p6_decomposicao_composicao_identidade.csv", index=False)
    pd.DataFrame(fine_rows).to_csv(out / "p6_rotulos_dentro_grupos_epi.csv", index=False)
    SM = pd.DataFrame(summary); SM.to_csv(out / "p6_resumo_epicardio.csv", index=False)
    res["p6"] = {"grupos_kmeans_epicardio_dominado(>=0.5 no real)": epi_groups,
                 "resumo": SM.round(4).to_dict("records"),
                 "decomposicao_epicardio": DEC[DEC["grupo"] == "epicardio_pericardio"].round(4).to_dict("records"),
                 "decomposicao_todos": DEC.round(4).to_dict("records")}
    log("p6 ok")


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", nargs="+", default=["p1", "p2", "p3", "p4", "p5", "p6"], choices=["p1", "p2", "p3", "p4", "p5", "p6"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-real", type=int, default=4000)
    ap.add_argument("--n-pred", type=int, default=5000)
    ap.add_argument("--output-dir", type=Path, default=PT / "E103")
    ap.add_argument("--recompute", action="store_true", help="ignora os resumos em cache")
    args = ap.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True)
    t0 = time.time(); lf = open(out / "logs" / "run.log", "a")
    def log(msg):
        line = f"[{time.time() - t0:7.0f}s] {msg}"; print(line, flush=True); lf.write(line + "\n"); lf.flush()
    (out / "config.json").write_text(json.dumps({**vars(args), "output_dir": str(args.output_dir), "cap_p4": CAP_P4,
                                                  "min_cells": MIN_CELLS, "mean_edges": MEAN_EDGES.tolist(), "grid": GRID,
                                                  "cand": str(CAND), "n_pca": 50, "n_hvg": 2000}, indent=2, default=str) + "\n")
    gmap = load_group_map(HERE / "e102_celltype_groups.csv")
    clf_obj = joblib.load(PT / "E094/knn_full.joblib"); clf = clf_obj["classifier"]; genes = np.asarray(clf_obj["genes_oficiais"], str)
    sets = resolve_gene_sets(HERE / "e102_gene_sets.csv", genes)
    ctx = {"out": out, "gmap": gmap, "clf": clf, "genes": genes, "sets": sets, "pos": {g: i for i, g in enumerate(genes)}}
    ctx["ref"] = Ref(args, log)
    specs = pop_specs(); S_ = {}
    for name in needed(args.parts):
        S_[name] = summarize(name, specs[name], ctx, args, log)
    res = {"seed": args.seed, "partes": args.parts, "populacoes": {k: {"n": v["n"], "path": v["path"]} for k, v in S_.items()},
           "ausentes_na_grade": [k for k in [f"{r}|{t}" for r in GRID for t in ("insample", "E11.5", "E12.5")] if k not in specs],
           "nota_group_id": "group_id = grupo K-means (clusterer do pipeline) da célula-âncora de origem (source_labels[selected]), não da saída"}
    for part, fn in (("p1", part1), ("p2", part2), ("p3", part3), ("p4", part4), ("p5", part5), ("p6", part6)):
        if part in args.parts: fn(S_, ctx, out, res, log)
    res["tempo_s"] = round(time.time() - t0, 1); res["pico_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    (out / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o)) + "\n")
    log(f"fim: {res['tempo_s']}s, pico {res['pico_rss_gb']} GB")


if __name__ == "__main__":
    main()
