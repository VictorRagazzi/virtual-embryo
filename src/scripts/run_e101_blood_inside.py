"""E101: freio da hemoglobina também dentro das células de sangue (fator 0,75 / 0,5 / 0,2; fora do sangue 0,2).

Motivo (E100): a inflação vem da mudança decodificada das globinas nas próprias células de sangue (E11.5 0,92 mesmo
com γ=1; real 0,17). Receita = E099 f0.2 (γ 1,5/1,5, gate all fator 0,2, modelo seed 53, seed 42, pool 10k) +
`--blood-inside-factor`. Critério declarado antes (sangue depois do corte 0,3): genes/célula mediana > 1.000 e
hemoglobina mediana ≤ 60%. Sorteio igual ao E099/E100. 0,2 dentro = referência de dose (o responsável acha forte demais).
Rodar: uv run --no-sync python -m src.scripts.run_e101_blood_inside
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import to_class
from src.scripts.run_e099_blood_weight import CUT, KNN, N_OUT, SURR_W, TARGETS, solve_blood_weight, stats
from src.scripts.run_e100_blood_gamma1 import blood_profile

OUT = Path("outputs/population_transformer/E101")
INSIDE = (0.75, 0.5, 0.2)


def main(inside=INSIDE, blood_cut=None):
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    import src.scripts.run_e099_blood_weight as e099
    e099.BLOOD_CUT = blood_cut; sfx = "" if blood_cut is None else f"_bc{blood_cut}"
    clf = joblib.load(KNN)["classifier"]; res = {"blood_cut": blood_cut}
    for b in inside:
        d = OUT / f"gen10k_f0.2_in{b}"
        e11 = np.asarray(ad.read_h5ad(d / "e11_5_pred_10000.h5ad").X, dtype=np.float32)
        src = ad.read_h5ad(d / "e12_5_rollout_small_zero_0_10000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
        genes = [str(g) for g in src.var_names]; gidx = globin_index(np.array(genes))
        res[f"in{b}_E11.5"] = blood_profile(e11, to_class(clf.predict(e11)) == "blood", gidx); del e11
        cls = to_class(clf.predict(X)); blood = cls == "blood"
        res[f"in{b}_pool"] = stats(X, cls, gidx) | {"sangue_antes_corte": blood_profile(X, blood, gidx),
                                                    "sangue_depois_corte": blood_profile(e099.apply_cut(X, cls), blood, gidx)}
        print(b, "E11.5", res[f"in{b}_E11.5"], "\npool", json.dumps(res[f"in{b}_pool"], ensure_ascii=False), flush=True)
        base = {"surrounding": SURR_W, "ambiguous": 1.0, "cardiac": 1.0}
        for t in TARGETS:
            name = f"f0.2_in{b}_sangue{'nat' if t is None else int(round(100 * t))}{sfx}"
            try:
                w, r = solve_blood_weight(cls, base, t)
            except ValueError as e:
                res[name] = {"erro": str(e)}; print(name, e); continue
            M = e099.apply_cut(X[r], cls[r])
            a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
            a.obs_names = [f"E12.5_{name}_{i}" for i in range(a.n_obs)]
            validate_task1_output(a, genes, min_cells=638, max_cells=5118)
            p = OUT / f"arms/{name}/e12_5_{name}_{N_OUT}.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
            res[name] = {"peso_sangue": round(w["blood"], 3), "arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} \
                | stats(M, cls[r], gidx) | {"sangue": blood_profile(M, cls[r] == "blood", gidx)}
            print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
    (OUT / f"results{sfx}{'' if inside == INSIDE else '_in' + '_'.join(map(str, inside))}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


def proxy(b: float, blood_cut=None):
    """Ensaio E8.5→E9.5→E10.5 do E099 (f0.2, sangue 15%, sorteios 42/43/44) com o fator dentro do sangue = b.
    Comparação direta: E099 f0.2_sangue15 (b = 1) = 59,60."""
    import functools
    import src.scripts.e084_lineage_gate as g
    import src.scripts.run_e099_blood_weight as e099
    g.make_gate = functools.partial(g.make_gate, blood_inside_factor=b)
    e099.FACTORS = (0.2,); e099.PROXY_TARGETS = (0.15,); e099.BLOOD_CUT = blood_cut
    e099.OUT = OUT / f"proxy_in{b}{'' if blood_cut is None else f'_bc{blood_cut}'}"; e099.OUT.mkdir(parents=True, exist_ok=True)
    e099.phase_proxy(lambda m: print(m, flush=True))


if __name__ == "__main__":
    import sys
    # uso: [--proxy B [BLOOD_CUT]] | [--arms B1,B2 [BLOOD_CUT]] | (sem args = E101 original)
    a = sys.argv[1:]; bc = float(a[2]) if len(a) > 2 else None
    if a and a[0] == "--proxy": proxy(float(a[1]), bc)
    elif a and a[0] == "--arms": main(tuple(float(x) for x in a[1].split(",")), bc)
    else: main()
