"""E097: diagnóstico (só leitura) da fração de expressão ribossomal ao longo do pipeline.

u = expm1(X); % do conjunto = soma de u nos genes do conjunto / soma de u na célula * 100. Nenhum arquivo existente é alterado.
Rodar: uv run --no-sync python -m src.scripts.run_e097_ribo_diag
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import CLASSES, to_class
from src.scripts.score_local import _genes_h5, _ler_linhas

OUT = Path("outputs/population_transformer/E097")
PT = Path("outputs/population_transformer")
SEED = 0; N_REAL = 3000
NUCLEAR = ("Malat1", "Meg3", "Neat1", "Kcnq1ot1", "Snhg11", "Gm42418")
REAL = {"E8.5": "data/E85.h5ad", "E9.5": "data/E95.h5ad", "E10.5": "data/E105.h5ad"}
PRED = {  # nome -> (caminho, descrição)
    "proxy1_E9.5real->E10.5 (E072 s53)": PT / "E072/gen/ae256_s53_mg3/e10_5_small_zero_0_1500.h5ad",
    "proxy1_E9.5real->E10.5 g3 (E081 s53 single)": PT / "E081/run/s53_single.h5ad",
    "proxy2_E8.5->E9.5->E10.5 g1.5/1.5 (E076)": PT / "E076/run/roll_g1.5_g1.5.h5ad",
    "proxy2_g2/2 (E081 s53)": PT / "E081/run/s53_g2.h5ad",
    "proxy2_prod g1/1+prop1.5 (E081 s53)": PT / "E081/run/s53_prod.h5ad",
    "prod_E10.5_insample (E086 gen5000)": PT / "E086/gen5000/e10_5_insample_small_zero_0_5000.h5ad",
    "prod_E11.5_pred (E086 gen5000)": PT / "E086/gen5000/e11_5_pred_5000.h5ad",
    "prod_E12.5_gen5000 (E086)": PT / "E086/gen5000/e12_5_rollout_small_zero_0_5000.h5ad",
    "filtro_E12.5_mid15 (E086)": PT / "E086/arms/mid15/e12_5_dissection_mid15_1500.h5ad",
    "filtro_E12.5_mid15_cut03 (E090)": PT / "E090/mid15_cut/e12_5_mid15_cut03_1500.h5ad",
    "filtro_E12.5_mid15_knnfull_cut03 (E094)": PT / "E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
}
TRANSITIONS = [
    ("real E9.5 -> real E10.5", "real_E9.5", "real_E10.5"),
    ("E9.5 real -> E10.5 proxy (E072)", "real_E9.5", "proxy1_E9.5real->E10.5 (E072 s53)"),
    ("E10.5 -> E11.5 previsto (gen5000)", "prod_E10.5_insample (E086 gen5000)", "prod_E11.5_pred (E086 gen5000)"),
    ("E11.5 -> E12.5 previsto (gen5000)", "prod_E11.5_pred (E086 gen5000)", "prod_E12.5_gen5000 (E086)"),
    ("E12.5 gen5000 -> mid15", "prod_E12.5_gen5000 (E086)", "filtro_E12.5_mid15 (E086)"),
    ("mid15 -> mid15+corte0,3 (E090)", "filtro_E12.5_mid15 (E086)", "filtro_E12.5_mid15_cut03 (E090)"),
    ("E090 -> E094 (kNN completo)", "filtro_E12.5_mid15_cut03 (E090)", "filtro_E12.5_mid15_knnfull_cut03 (E094)"),
    ("real E8.5 -> real E9.5", "real_E8.5", "real_E9.5"),
]


def gene_sets(genes):
    g = list(genes)
    pref = [i for i, x in enumerate(g) if re.match(r"^Rp[ls]", x)]
    strict = [i for i in pref if not re.search(r"-ps\d*$|^Rps6k|^Rps19bp1$|^Rps27rt$", g[i])]
    mt = [i for i, x in enumerate(g) if x.startswith("mt-")]
    nuc = [g.index(x) for x in NUCLEAR if x in g]
    return {"ribo": np.array(pref), "ribo_estrito": np.array(strict), "mt": np.array(mt), "nuclear": np.array(nuc)}


def pct_by_set(X, idx, chunk=500):
    """% por célula de expm1(X)[:, idx] sobre o total da célula (NaN se total = 0)."""
    out = np.empty(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        u = np.expm1(np.asarray(X[s:s + chunk], dtype=np.float64))
        tot = u.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[s:s + chunk] = np.where(tot > 0, u[:, idx].sum(1) / tot * 100, np.nan)
    return out


def shift_share(w0, r0, w1, r1):
    """Decomposição da mudança da média: composição (pesos mudam, r médio) + dentro (r muda, pesos médios)."""
    comp = within = 0.0
    for c in CLASSES:
        comp += (w1[c] - w0[c]) * (r0[c] + r1[c]) / 2
        within += (w0[c] + w1[c]) / 2 * (r1[c] - r0[c])
    return comp, within


def measure(X, classes, sets):
    res = {k: pct_by_set(X, v) for k, v in sets.items()}
    res["genes"] = np.array([(np.asarray(X[s:s + 500]) > 0).sum(1) for s in range(0, X.shape[0], 500)], dtype=object)
    res["genes"] = np.concatenate(list(res["genes"])).astype(float)
    stats = {"n": int(X.shape[0])}
    for k in ("ribo", "ribo_estrito", "mt", "nuclear", "genes"):
        v = res[k]; stats[k] = {"mediana": float(np.nanmedian(v)), "media": float(np.nanmean(v))}
    comp, per = {}, {}
    for c in CLASSES:
        m = classes == c
        comp[c] = float(m.mean())
        per[c] = {"n": int(m.sum()), "ribo_mediana": float(np.nanmedian(res["ribo"][m])) if m.any() else None,
                  "ribo_media": float(np.nanmean(res["ribo"][m])) if m.any() else 0.0}
    stats["composicao"] = comp; stats["por_classe"] = per
    return stats


def main():
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    n_ref, genes = _genes_h5("data/E105.h5ad")
    sets = gene_sets(genes)
    clf = joblib.load(PT / "E094/knn_full.joblib")
    assert list(clf["genes_oficiais"]) == list(genes)
    classifier = clf["classifier"]
    cfg = {"seed": SEED, "n_real": N_REAL, "pred": {k: str(v) for k, v in PRED.items()}, "real": REAL,
           "n_ribo_prefixo_Rp[ls]": len(sets["ribo"]), "n_ribo_estrito": len(sets["ribo_estrito"]),
           "n_mt": len(sets["mt"]), "n_nuclear": len(sets["nuclear"]),
           "ribo_genes": [genes[i] for i in sets["ribo"]], "ribo_estrito_genes": [genes[i] for i in sets["ribo_estrito"]],
           "mt_genes": [genes[i] for i in sets["mt"]], "nuclear_genes": [genes[i] for i in sets["nuclear"]],
           "classes_reais": "rótulos oficiais .obs['celltype'] via to_class", "classes_pred": "E094/knn_full.joblib"}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    results, missing = {}, []
    for st, path in REAL.items():
        n, _ = _genes_h5(path)
        idx = np.sort(np.random.default_rng(SEED).choice(n, N_REAL, replace=False))
        X = _ler_linhas(path, idx)
        lab = ad.read_h5ad(path, backed="r").obs["celltype"].to_numpy(str)[idx]
        results[f"real_{st}"] = measure(X, to_class(lab), sets); del X
        log(f"real_{st} ok")
    for name, path in PRED.items():
        if not path.exists():
            missing.append(str(path)); log(f"AUSENTE {path}"); continue
        a = ad.read_h5ad(path); X = a.X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        X = X.astype(np.float32)
        cls = np.array(classifier.predict(X), dtype=object); cls = to_class(cls)
        results[name] = measure(X, cls, sets); del X, a
        log(f"{name} ok")
    decomp = {}
    for nome, a, b in TRANSITIONS:
        if a not in results or b not in results:
            continue
        ra, rb = results[a], results[b]
        # classes ausentes numa etapa: r por classe = 0 com peso 0 (sem contribuição)
        r0 = {c: ra["por_classe"][c]["ribo_media"] for c in CLASSES}; r1 = {c: rb["por_classe"][c]["ribo_media"] for c in CLASSES}
        comp, within = shift_share(ra["composicao"], r0, rb["composicao"], r1)
        total = rb["ribo"]["media"] - ra["ribo"]["media"]
        decomp[nome] = {"delta_media": total, "composicao": comp, "dentro_da_classe": within, "resto": total - comp - within,
                        "delta_mediana": rb["ribo"]["mediana"] - ra["ribo"]["mediana"]}
    (OUT / "metrics.json").write_text(json.dumps({"etapas": results, "decomposicao": decomp, "ausentes": missing}, indent=1,
                                                 ensure_ascii=False) + "\n")
    f = lambda x: "-" if x is None else f"{x:.1f}"
    L = ["# E097: % de expressão ribossomal por etapa", "",
         f"Genes: ribo (prefixo Rp[ls]) {len(sets['ribo'])}, ribo estrito {len(sets['ribo_estrito'])}, mt- {len(sets['mt'])}, nucleares {len(sets['nuclear'])}.", "",
         "| etapa | n | ribo med | ribo média | ribo estrito med | mt med | mt média | nuc med | nuc média | genes/cél med | genes/cél média |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in results.items():
        L.append(f"| {k} | {s['n']} | {f(s['ribo']['mediana'])} | {f(s['ribo']['media'])} | {f(s['ribo_estrito']['mediana'])} | "
                 f"{f(s['mt']['mediana'])} | {f(s['mt']['media'])} | {f(s['nuclear']['mediana'])} | {f(s['nuclear']['media'])} | "
                 f"{s['genes']['mediana']:.0f} | {s['genes']['media']:.0f} |")
    L += ["", "## Por classe: % da célula (composição) e mediana de % ribo", "",
          "| etapa | " + " | ".join(f"{c} %cél / ribo med" for c in CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for k, s in results.items():
        L.append(f"| {k} | " + " | ".join(f"{100 * s['composicao'][c]:.1f} / {f(s['por_classe'][c]['ribo_mediana'])}" for c in CLASSES) + " |")
    L += ["", "## Decomposição (média de % ribo, shift-share com pesos/valores médios)", "",
          "| transição | Δ média | composição | dentro da classe | resto | Δ mediana |", "|---|---|---|---|---|---|"]
    for k, d in decomp.items():
        L.append(f"| {k} | {d['delta_media']:+.2f} | {d['composicao']:+.2f} | {d['dentro_da_classe']:+.2f} | {d['resto']:+.2f} | {d['delta_mediana']:+.2f} |")
    if missing:
        L += ["", "Ausentes: " + ", ".join(missing)]
    (OUT / "tabela.md").write_text("\n".join(L) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
