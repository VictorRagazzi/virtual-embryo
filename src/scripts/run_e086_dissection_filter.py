"""E086: classificador kNN de tipo celular, composição e filtro de dissecção do E12.5 (só inferência).

Fase 1 (sempre): treino/validação do classificador + composição de referências. Gate: acurácia de classe >= 0,80.
Fase 2 (gate ok e gen5000 existente): braços control/partial/strong + diagnósticos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.m0_contract import validate_task1_output
from src.scripts.analyze_e079_production import LINEAGES, lineage_pct, lineage_shares
from src.scripts.e078_fixes import globin_diagnostics, globin_index, globin_share
from src.scripts.e086_celltype_knn import (ARMS, CLASSES, draw_arm, fit_classifier, load_stages, split_indices,
                                           to_class, top_variance_genes)
from src.scripts.run_e076_gamma_rollout_proxy import stored_max

OUT = Path("outputs/population_transformer/E086")
GATE = 0.80
REFS = {"sub1_E080_e12_5": "outputs/population_transformer/E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad",
        "sub1_E080_e11_5": "outputs/population_transformer/E080/prod_g1_g1_p15_none/e11_5_pred_5000.h5ad",
        "sub2_E085_e12_5": "outputs/population_transformer/E085/prod_g1.5_all_f0.5/e12_5_rollout_small_zero_0_1500.h5ad",
        "sub2_E085_e11_5": "outputs/population_transformer/E085/prod_g1.5_all_f0.5/e11_5_pred_5000.h5ad"}
GEN = OUT / "gen5000/e12_5_rollout_small_zero_0_5000.h5ad"


def composition(labels) -> dict:
    labels = np.asarray(labels, dtype=str); n = len(labels)
    fine = {k: 100 * float(v) / n for k, v in zip(*np.unique(labels, return_counts=True))}
    cls = to_class(labels)
    return {"fine_pct": dict(sorted(fine.items(), key=lambda kv: -kv[1])),
            "class_pct": {c: 100 * float((cls == c).mean()) for c in CLASSES},
            "fine_gt_1pct": int(sum(v > 1 for v in fine.values()))}


def accuracy_block(true, pred):
    tc, pc = to_class(true), to_class(pred)
    conf = {a: {b: int(((tc == a) & (pc == b)).sum()) for b in CLASSES} for a in CLASSES}
    return {"n": len(true), "fine_acc": float((np.asarray(true) == np.asarray(pred)).mean()),
            "class_acc": float((tc == pc).mean()), "confusion_class(rows=true)": conf}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md_table(header, rows) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def phase1(seed: int, log) -> tuple:
    stages, genes = load_stages(5000, seed)
    log(f"amostras: { {k: v[0].shape for k, v in stages.items()} }")
    top = top_variance_genes([v[0] for v in stages.values()])
    rep = {"seed": seed, "n_genes_hvg": len(top), "pca": 50, "knn": "k=15 distance", "stages": {}}
    tr_x, tr_y, te = [], [], {}
    for st, (x, y) in stages.items():
        tri, tei = split_indices(y, seed); tr_x.append(x[tri]); tr_y.append(y[tri]); te[st] = (x[tei], y[tei])
    clf = fit_classifier(np.concatenate(tr_x), np.concatenate(tr_y), top, seed=seed)
    allt, allp = [], []
    for st, (x, y) in te.items():
        p = clf.predict(x); rep["stages"][st] = accuracy_block(y, p); allt.append(y); allp.append(p)
    rep["global"] = accuracy_block(np.concatenate(allt), np.concatenate(allp))
    rep["gate_class_acc>=0.80"] = bool(rep["global"]["class_acc"] >= GATE)
    log(f"acurácia global: {rep['global']['fine_acc']:.4f} fino, {rep['global']['class_acc']:.4f} classe")
    del tr_x, te
    final = fit_classifier(np.concatenate([v[0] for v in stages.values()]),
                           np.concatenate([v[1] for v in stages.values()]), top, seed=seed)
    return stages, genes, final, rep


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "logs").mkdir(exist_ok=True)
    logf = open(OUT / "logs/run_e086.log", "a")
    def log(m): print(m, flush=True); logf.write(m + "\n"); logf.flush()
    cache = OUT / "phase1.joblib"
    if cache.exists():
        stages_lab, genes, final, rep = joblib.load(cache); log("fase 1 carregada do cache")
        stages = {k: (None, v) for k, v in stages_lab.items()}
    else:
        stages, genes, final, rep = phase1(args.seed, log)
    # composição de referências
    comp = {}
    if "composition" in rep:
        comp = rep["composition"]
    else:
        x105, y105 = stages["E10.5"]
        comp["E10.5_real_true"] = composition(y105)
        comp["E10.5_real_predicted"] = composition(final.predict(x105))
        for k, p in REFS.items():
            comp[k] = composition(final.predict(np.asarray(ad.read_h5ad(p).X)))
        rep["composition"] = comp
        joblib.dump(({k: v[1] for k, v in stages.items()}, genes, final, rep), cache)
    report = rep
    ok = rep["gate_class_acc>=0.80"]
    if not ok:
        log("GATE REPROVADO: sem passo 3"); write(report, None)
        return
    if not GEN.exists():
        log(f"gate ok; gere {GEN} (passo 3.1) e rode de novo"); write(report, None); return
    # ---- fase 2
    src = ad.read_h5ad(GEN); X = np.asarray(src.X); assert X.dtype == np.float32
    assert np.array_equal(src.var_names.to_numpy(str), genes)
    lab = final.predict(X); cls = to_class(lab)
    arms = {}
    for arm, w in ARMS.items():
        rows = draw_arm(cls, w, 1500, args.seed)
        a = ad.AnnData(X[rows].copy(), obs=src.obs.iloc[rows].copy(), var=src.var.copy()); a.var_names = src.var_names
        a.obs_names = [f"E12.5_dissect_{arm}_{i}" for i in range(a.n_obs)]
        a.obs = a.obs.drop(columns=[c for c in a.obs.columns if "type" in c.lower() or "label" in c.lower()])
        a.uns.update(dict(src.uns)); a.uns["dissection_filter"] = {"weights": w, "classifier": "E086 kNN"}
        c = validate_task1_output(a, genes, min_cells=638, max_cells=5118)
        d = OUT / "arms" / arm; d.mkdir(parents=True, exist_ok=True)
        path = d / f"e12_5_dissection_{arm}_1500.h5ad"; a.write_h5ad(path, compression="gzip")
        chk = ad.read_h5ad(path)
        arms[arm] = {"path": str(path), "sha256": sha(path), "contract": c, "obs_columns": list(chk.obs.columns),
                     "float32": chk.X.dtype == np.float32, "finite": bool(np.isfinite(chk.X).all()),
                     "nonneg": bool((chk.X >= 0).all()), "shape": list(chk.X.shape),
                     "gene_order_equal_source": bool(np.array_equal(chk.var_names.to_numpy(str), src.var_names.to_numpy(str))),
                     "rows_source_idx_first10": rows[:10].tolist()}
        log(f"{arm}: {path} {arms[arm]['sha256'][:12]}")
    report["arms"] = arms
    # diagnósticos
    gidx = globin_index(genes); real_max = stored_max("data/E105.h5ad")
    pos = {g: i for i, g in enumerate(genes)}
    lidx = {k: np.asarray([pos[g] for g in v if g in pos]) for k, v in LINEAGES.items()}
    thr = {k: float(np.quantile(v, .9)) for k, v in lineage_shares(stages["E10.5"][0], lidx).items()} \
        if stages["E10.5"][0] is not None else rep.get("lineage_thr")
    if thr is None:
        x105 = load_stages(5000, args.seed)[0]["E10.5"][0]
        thr = {k: float(np.quantile(v, .9)) for k, v in lineage_shares(x105, lidx).items()}
    rep["lineage_thr"] = thr
    targets = {"gen5000": (X, lab), "sub1_E080": (np.asarray(ad.read_h5ad(REFS["sub1_E080_e12_5"]).X), None),
               "sub2_E085": (np.asarray(ad.read_h5ad(REFS["sub2_E085_e12_5"]).X), None)}
    for arm, v in arms.items():
        targets[arm] = (np.asarray(ad.read_h5ad(v["path"]).X), None)
    diag = {}
    for name, (M, l) in targets.items():
        l = final.predict(M) if l is None else l
        s = globin_share(M, gidx); counts = np.expm1(M.astype(np.float64)); frac = counts.max(1) / counts.sum(1)
        diag[name] = {"cells": int(M.shape[0]), "composition": composition(l),
                      "pct_blood_ge5": 100 * float((s >= .05).mean()), "pct_blood_ge20": 100 * float((s >= .20).mean()),
                      "globin_diag": globin_diagnostics(M, gidx, real_max),
                      "lineage_pct": lineage_pct(M, lidx, thr), "zero_fraction": float((M == 0).mean()),
                      "genes_detected_per_cell_mean": float((M > 0).sum(1).mean()),
                      "genes_detected_per_cell_median": float(np.median((M > 0).sum(1))),
                      "top_gene_frac_median": float(np.median(frac)), "top_gene_frac_p90": float(np.quantile(frac, .9))}
    report["diagnostics"] = diag
    write(report, diag)


def write(report: dict, diag) -> None:
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    g = report["global"]; L = []
    L.append("# E086 - resumo\n\n## Acurácia (teste 20% por estágio)\n")
    L.append(md_table(["população", "n", "fino", "classe"],
                      [[k, v["n"], f"{v['fine_acc']:.4f}", f"{v['class_acc']:.4f}"] for k, v in
                       {**report["stages"], "global": g}.items()]))
    L.append("\n\nGate classe >= 0,80: " + str(report["gate_class_acc>=0.80"]))
    L.append("\n\n### Matriz de confusão de classes (global; linhas = verdadeiro)\n")
    c = g["confusion_class(rows=true)"]
    L.append(md_table(["true\\pred", *CLASSES], [[a, *[c[a][b] for b in CLASSES]] for a in CLASSES]))
    L.append("\n\n## Composição por classe (%)\n")
    L.append(md_table(["população", *CLASSES, "rótulos>1%"],
                      [[k, *[f"{v['class_pct'][c]:.1f}" for c in CLASSES], v["fine_gt_1pct"]]
                       for k, v in report["composition"].items()] +
                      ([[k, *[f"{v['composition']['class_pct'][c]:.1f}" for c in CLASSES],
                         v["composition"]["fine_gt_1pct"]] for k, v in diag.items()] if diag else [])))
    if diag:
        L.append("\n\n## Diagnósticos E12.5\n")
        keys = ["pct_blood_ge5", "pct_blood_ge20", "zero_fraction", "genes_detected_per_cell_median",
                "top_gene_frac_median", "top_gene_frac_p90"]
        lin = list(next(iter(diag.values()))["lineage_pct"])
        L.append(md_table(["população", *keys, *[f"lin_{k}" for k in lin]],
                          [[n, *[f"{d[k]:.4g}" for k in keys], *[f"{d['lineage_pct'][k]:.1f}" for k in lin]]
                           for n, d in diag.items()]))
        L.append("\n\n## SHA-256 dos braços\n")
        L.append(md_table(["braço", "sha256"], [[k, v["sha256"]] for k, v in report["arms"].items()]))
        L.append("\n\n## Composição fina (%, rótulos >1%)\n")
        for n, d in diag.items():
            L.append(f"- {n}: " + ", ".join(f"{k} {v:.1f}" for k, v in d["composition"]["fine_pct"].items() if v > 1))
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
