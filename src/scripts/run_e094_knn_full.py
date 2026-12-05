"""E094: classificador kNN do E086 retreinado com todas as células de E8.5/E9.5/E10.5 (~58,8 mil).

Mesmo método (2.000 genes de maior variância do E086, padronização, PCA 50, kNN k=15 por distância); só muda o nº de
células de referência. Validação: 20% de todas as células (estratificado por rótulo fino, por estágio) como teste comum;
(a) treino = 4.000 células/estágio do restante (≈ protocolo do E086) vs (b) treino = todo o restante.
Depois: modelo final com 100% das células (salvo), reclassificação das 5.000 E12.5 da mid15 e comparação com o E086;
se ≥3% das células mudarem de classe, refaz o sorteio da mid15 (pesos e seed do E086b) + corte 0,3.
Rodar: uv run --no-sync python -m src.scripts.run_e094_knn_full
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np

from src.scripts.e086_celltype_knn import CLASSES, STAGES, draw_arm, fit_classifier, split_indices, to_class

OUT = Path("outputs/population_transformer/E094")
E086 = Path("outputs/population_transformer/E086")
GEN = E086 / "gen5000/e12_5_rollout_small_zero_0_5000.h5ad"
MID15 = E086 / "arms/mid15/e12_5_dissection_mid15_1500.h5ad"
WEIGHTS = {"surrounding": 0.15, "ambiguous": 1.0, "cardiac": 1.0, "blood": 1.0}
SEED = 42; CUT = 0.3; CHANGE_LIMIT = 0.03


def acc(y, p):
    tc, pc = to_class(y), to_class(p)
    return {"n": int(len(y)), "fino": round(float((y == p).mean()), 4), "classe": round(float((tc == pc).mean()), 4),
            "classe_por_grupo": {c: round(float((pc[tc == c] == c).mean()), 4) for c in CLASSES if (tc == c).any()}}


def main():
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    _, genes86, old, _ = joblib.load(E086 / "phase1.joblib")
    top = old.genes
    X, Y, S = [], [], []
    for st, path in STAGES.items():
        a = ad.read_h5ad(path, backed="r")
        x = a.X[:, top]; x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)
        X.append(x); Y.append(a.obs["celltype"].to_numpy(str)); S.append(np.full(len(x), st))
        log(f"{st}: {x.shape}")
    rng = np.random.default_rng(SEED)
    full = lambda x: np.pad(x, ((0, 0), (0, 0)))  # já está só nas colunas top
    # o Classifier indexa colunas `genes`; aqui as matrizes já estão reduzidas -> índices 0..1999
    idx_local = np.arange(len(top))
    res = {"n_celulas": {st: int(len(x)) for st, x in zip(STAGES, X)}, "validacao": {}}
    tr_a, tr_b, te = [], [], []
    off = 0
    for x, y in zip(X, Y):
        tri, tei = split_indices(y, SEED)
        tr_b.append(tri + off); te.append(tei + off)
        tr_a.append(off + rng.choice(tri, min(4000, len(tri)), replace=False))
        off += len(x)
    XA, YA, SA = np.concatenate(X), np.concatenate(Y), np.concatenate(S); del X
    te = np.concatenate(te)
    for name, tr in (("a_4000_por_estagio", np.concatenate(tr_a)), ("b_todo_o_restante", np.concatenate(tr_b))):
        clf = fit_classifier(XA[tr], YA[tr], idx_local, seed=SEED)
        p = clf.predict(XA[te])
        res["validacao"][name] = {"n_treino": int(len(tr)), "global": acc(YA[te], p),
                                  "por_estagio": {st: acc(YA[te][SA[te] == st], p[SA[te] == st]) for st in STAGES}}
        log(f"{name}: {res['validacao'][name]['global']}")
    final = fit_classifier(XA, YA, idx_local, seed=SEED)
    final.genes = top  # volta a indexar as colunas oficiais
    joblib.dump({"classifier": final, "genes_oficiais": genes86, "n_treino": int(len(XA)), "seed": SEED},
                OUT / "knn_full.joblib", compress=3)
    log("modelo final salvo")

    G = np.asarray(ad.read_h5ad(GEN).X, dtype=np.float32)
    c_old, c_new = to_class(old.predict(G)), to_class(final.predict(G))
    changed = float((c_old != c_new).mean())
    res["mid15_gen5000"] = {"frac_mudou_classe": round(changed, 4),
                            "composicao_antigo": {c: round(100 * float((c_old == c).mean()), 1) for c in CLASSES},
                            "composicao_novo": {c: round(100 * float((c_new == c).mean()), 1) for c in CLASSES},
                            "transicoes": {f"{a}->{b}": int(((c_old == a) & (c_new == b)).sum()) for a in CLASSES for b in CLASSES if a != b}}
    log(f"mid15: {res['mid15_gen5000']}")
    if changed >= CHANGE_LIMIT:
        from src.m0_contract import validate_task1_output
        src = ad.read_h5ad(GEN); rows = draw_arm(c_new, WEIGHTS, 1500, SEED)
        M = np.asarray(src.X, dtype=np.float32)[rows]; M = np.where(M < CUT, 0, M).astype(np.float32)
        a = ad.AnnData(M, obs=src.obs.iloc[rows].copy(), var=src.var.copy()); a.var_names = src.var_names
        a.obs_names = [f"E12.5_dissect_mid15_knnfull_{i}" for i in range(a.n_obs)]
        validate_task1_output(a, [str(g) for g in src.var_names], min_cells=638, max_cells=5118)
        p = OUT / "e12_5_mid15_knnfull_cut03_1500.h5ad"; a.write_h5ad(p)
        sel = c_new[rows]
        res["nova_candidata"] = {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                 "composicao": {c: round(100 * float((sel == c).mean()), 1) for c in CLASSES},
                                 "linhas_em_comum_com_mid15": None}
        log(f"nova candidata: {res['nova_candidata']}")
    else:
        res["nova_candidata"] = "não gerada: mudança de classe < 3%; mid15 + corte 0,3 continua valendo"
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
