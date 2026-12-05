"""E111: painel de diagnóstico biológico único para candidatas E12.5 (só leitura).

Indicadores das análises anteriores (E078–E107): composição (kNN E094; real = rótulo oficial), globina fora do sangue,
perfil do sangue (hemoglobina, genes, eritroides acessórios, Mki67), gene dominante, sarcômero nos cardiomiócitos,
epicárdio, colágenos, ribossomais, mitocondriais, genes/célula, valores acima do máximo real, gêmeas, diversidade.

    uv run --no-sync python -m src.scripts.analyze_e111_full_diag nome=arquivo.h5ad ...   (sempre inclui E10.5 real)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import scipy.sparse as sp

from src.scripts.e078_fixes import globin_index
from src.scripts.e086_celltype_knn import to_class
from src.scripts.run_e106_self_anchor import twin_stats

KNN = Path("outputs/population_transformer/E094/knn_full.joblib")
SETS = {"sarcomero": ("Myh6", "Myh7", "Myl7", "Myl2", "Tnnt2", "Actc1"), "epicardio": ("Wt1", "Tbx18", "Tcf21", "Upk3b"),
        "colageno": ("Col1a1", "Col3a1", "Prrx1", "Twist1"), "ciclo": ("Mki67", "Top2a", "Ccnb1"),
        "eritroide_acess": ("Slc25a21", "Slc25a37", "Mt1")}
REAL_MAX = 7.756


def diag(X, fine, genes):
    cls = to_class(fine); pos = {g: i for i, g in enumerate(genes)}; gidx = globin_index(np.asarray(genes))
    u = np.expm1(X.astype(np.float64)); tot = u.sum(1, keepdims=True); f = u / tot
    glob = f[:, gidx].sum(1); setv = {k: (u[:, [pos[g] for g in v]].sum(1) / tot[:, 0] * 1e4) for k, v in SETS.items()}
    ribo = np.array([g.startswith(("Rpl", "Rps")) for g in genes]); mt = np.array([g.startswith("mt-") for g in genes])
    cm = np.array([str(x).endswith("-CM") for x in fine]); epi = np.isin(fine, ["Epicardium", "Proepicardium"])
    b = cls == "blood"; nb = ~b; ng = (X > 0).sum(1); dom = f.max(1)
    vals, cnt = np.unique(fine, return_counts=True); frac = cnt / cnt.sum()
    r = lambda x, d=2: round(float(x), d)
    return {
        "composicao_pct": {c: r(100 * (cls == c).mean(), 1) for c in ("cardiac", "blood", "surrounding", "ambiguous")},
        "tipos_finos_ge1pct": int((frac >= 0.01).sum()), "maior_tipo_fino": [str(vals[frac.argmax()]), r(100 * frac.max(), 1)],
        "globina_fora_sangue": {"celulas_ge5pct": r(100 * (glob[nb] >= 0.05).mean()), "media_pct_cardiaco": r(100 * glob[cls == "cardiac"].mean(), 3),
                                "media_pct_ambiguo": r(100 * glob[cls == "ambiguous"].mean(), 3), "media_pct_ao_redor": r(100 * glob[cls == "surrounding"].mean(), 3)},
        "sangue": {"hemo_mediana": r(np.median(glob[b]), 3), "genes_mediana": float(np.median(ng[b])),
                   "eritroide_acess_cp10k": r(setv["eritroide_acess"][b].mean(), 1), "ciclo_cp10k": r(setv["ciclo"][b].mean(), 1)} if b.any() else {},
        "dominante": {"p90": r(np.quantile(dom, .9), 3), "celulas_gt30pct": r(100 * (dom > .3).mean())},
        "sarcomero_CM_cp10k": r(setv["sarcomero"][cm].mean(), 1), "epicardio_EPI_cp10k": r(setv["epicardio"][epi].mean(), 1) if epi.any() else None,
        "colageno_nao_sangue_cp10k": r(setv["colageno"][nb].mean(), 1), "ciclo_CM_cp10k": r(setv["ciclo"][cm].mean(), 1),
        "ribossomais_pct_mediana": r(100 * np.median(f[:, ribo].sum(1)), 1), "mitocondriais_pct_mediana": r(100 * np.median(f[:, mt].sum(1)), 1),
        "genes_por_celula_mediana": float(np.median(ng)), "celulas_acima_max_real_pct": r(100 * (X.max(1) > REAL_MAX).mean()),
        "soma_cp10k_min": r(tot.min(), 0)} | twin_stats(X, cls)


def main(jobs):
    clf = joblib.load(KNN)["classifier"]; res = {}
    real = ad.read_h5ad("data/E105.h5ad", backed="r"); rows = np.sort(np.random.default_rng(0).choice(real.n_obs, 1500, replace=False))
    R = real.X[rows]; R = np.asarray(R.toarray() if sp.issparse(R) else R, dtype=np.float32)
    res["E10.5_real"] = diag(R, real.obs["celltype"].to_numpy(str)[rows], real.var_names.to_numpy(str).tolist())
    for job in jobs:
        name, path = job.split("=", 1); a = ad.read_h5ad(path); X = np.asarray(a.X, dtype=np.float32)
        res[name] = diag(X, clf.predict(X), [str(g) for g in a.var_names]); print(name, "ok", flush=True)
    out = Path("outputs/population_transformer/E111"); out.mkdir(parents=True, exist_ok=True)
    (out / "diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    keys = [("composicao_pct", None), ("globina_fora_sangue", None), ("sangue", None), ("dominante", None)]
    flat = {n: {**{f"{k}.{s}": x for k, _ in keys for s, x in (v.get(k) or {}).items()},
                **{k: x for k, x in v.items() if not isinstance(x, (dict, list))}} for n, v in res.items()}
    cols = list(flat); rowsk = list(dict.fromkeys(k for v in flat.values() for k in v))
    lines = ["| indicador | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += ["| " + k + " | " + " | ".join(str(flat[c].get(k, "")) for c in cols) + " |" for k in rowsk]
    (out / "diag.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
