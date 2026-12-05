"""E121: candidata E12.5 conservadora (receita E094 + freio 0,25 + dissecção por cota + corte 0,1 no sangue).

Desenho aprovado pelo responsável (2026-11-17):
- pool: `run_e075_rollout_e125` modelo seed 53 (checkpoint E077), γ 1,5/1,5, gate all fator 0,25 (sem freio dentro
  do sangue), âncora = vizinho mais próximo (padrão), E10.5 16.667 → E11.5 5.000 → E12.5 5.000, seed 42;
- sorteio de 1.500 (seed 42) com classes do kNN do E094 e **cotas exatas**: tecido ao redor 6,5%, ambíguos 4,5%;
  o restante sai de coração + sangue com sorteio uniforme (sangue natural, sem peso extra);
- corte x < 0,3 → 0; nas células classificadas como sangue, x < 0,1 → 0.
Fase proxy: ensaio do E099 (E8.5 → E9.5 → E10.5, sem dissecção, sangue natural, sorteios 42/43/44) com fator 0,5
(controle = E099) e 0,25, corte 0,3 / 0,1 no sangue.

    uv run --no-sync python -m src.scripts.run_e121_conservative --phase {draw,proxy}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import CLASSES, to_class

OUT = Path("outputs/population_transformer/E121")
POOL = OUT / "gen5000_f0.25/e12_5_rollout_small_zero_0_5000.h5ad"
KNN = Path("outputs/population_transformer/E094/knn_full.joblib")
QUOTAS = {"surrounding": 0.065, "ambiguous": 0.045}
N_OUT = 1500; SEED = 42; CUT = 0.3; BLOOD_CUT = 0.1
REFS = {
    "sub1_68.93": "outputs/population_transformer/E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad",
    "sub2_E110g2_65.09": "outputs/population_transformer/E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad",
    "E094": "outputs/population_transformer/E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
}


def quota_draw(classes: np.ndarray, quotas: dict, n: int, seed: int) -> np.ndarray:
    """Cota exata por classe em `quotas`; o resto de n sai uniforme das demais classes. Índices ordenados."""
    rng = np.random.default_rng(seed); rows = []
    for c, q in quotas.items():
        idx = np.flatnonzero(classes == c); k = int(round(q * n))
        if len(idx) < k:
            raise ValueError(f"{c}: {len(idx)} células para cota {k}")
        rows.append(rng.choice(idx, k, replace=False))
    rest = np.flatnonzero(~np.isin(classes, list(quotas))); k = n - sum(len(r) for r in rows)
    if len(rest) < k:
        raise ValueError(f"restante: {len(rest)} células para {k}")
    rows.append(rng.choice(rest, k, replace=False))
    return np.sort(np.concatenate(rows))


def cut(M: np.ndarray, classes: np.ndarray) -> np.ndarray:
    thr = np.full((len(M), 1), CUT, dtype=np.float32); thr[classes == "blood"] = BLOOD_CUT
    return np.where(M < thr, 0, M).astype(np.float32)


def stats(M: np.ndarray, cls: np.ndarray, gidx) -> dict:
    u = np.expm1(M.astype(np.float64)); tot = u.sum(1); glob = u[:, gidx].sum(1) / tot; g5 = glob >= 0.05
    return {"comp": {c: round(100 * float((cls == c).mean()), 1) for c in CLASSES},
            "hemoglobina_ge5": round(100 * float(g5.mean()), 1),
            "hemoglobina_ge20": round(100 * float((glob >= 0.2).mean()), 1),
            "sujas_ge5_nao_sangue": round(100 * float((g5 & (cls != "blood")).mean()), 1),
            "genes_por_celula_mediana": float(np.median((M > 0).sum(1))),
            "dominante_mediana": round(float(np.median(u.max(1) / tot)), 4),
            "dominante_p90": round(float(np.quantile(u.max(1) / tot, 0.9)), 4),
            "min_nao_zero": round(float(M[M > 0].min()), 4)}


def phase_draw(log) -> None:
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    clf = joblib.load(KNN)["classifier"]
    src = ad.read_h5ad(POOL); X = np.asarray(src.X, dtype=np.float32); genes = src.var_names.to_numpy(str)
    gidx = globin_index(genes)
    cls = to_class(clf.predict(X))
    res = {"config": {"pool": str(POOL), "knn": str(KNN), "quotas": QUOTAS, "n": N_OUT, "seed": SEED,
                      "cut": CUT, "blood_cut": BLOOD_CUT},
           "pool": stats(X, cls, gidx) | {"n": int(len(X))}}
    log(f"pool: {res['pool']}")
    rows = quota_draw(cls, QUOTAS, N_OUT, SEED); c = cls[rows]
    M = cut(X[rows], c)
    a = ad.AnnData(M, obs=src.obs.iloc[rows].copy(), var=src.var.copy()); a.var_names = src.var_names
    a.obs_names = [f"E12.5_E121_{i}" for i in range(a.n_obs)]
    a.uns["e121"] = {"quotas": QUOTAS, "classifier": "E094 kNN", "cut": CUT, "blood_cut": BLOOD_CUT}
    contract = validate_task1_output(a, list(genes), min_cells=638, max_cells=5118)
    path = OUT / "e12_5_E121_conservative_1500.h5ad"; a.write_h5ad(path, compression="gzip")
    chk = np.asarray(ad.read_h5ad(path).X)
    res["candidata"] = {"arquivo": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "contract": contract, "shape": list(chk.shape), "float32": chk.dtype == np.float32,
                        "finite": bool(np.isfinite(chk).all()), "nonneg": bool((chk >= 0).all()),
                        "gene_order_equal": bool(np.array_equal(ad.read_h5ad(path, backed="r").var_names.to_numpy(str), genes)),
                        } | stats(chk, c, gidx)
    log(f"candidata: {res['candidata']}")
    res["referencias"] = {}
    for name, p in REFS.items():
        R = np.asarray(ad.read_h5ad(p).X, dtype=np.float32)
        res["referencias"][name] = stats(R, to_class(clf.predict(R)), gidx); log(f"{name}: {res['referencias'][name]}")
    (OUT / "results_draw.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")


def phase_proxy(log) -> None:
    import src.scripts.run_e099_blood_weight as e099
    e099.OUT = OUT / "proxy"; e099.OUT.mkdir(parents=True, exist_ok=True)
    e099.FACTORS = (0.5, 0.25); e099.PROXY_TARGETS = (None,); e099.BLOOD_CUT = BLOOD_CUT
    e099.phase_proxy(log)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--phase", choices=["draw", "proxy"], required=True)
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    (phase_draw if a.phase == "draw" else phase_proxy)(log)
    log("fim")


if __name__ == "__main__":
    main()
