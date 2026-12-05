"""E088: diagnóstico do variograma no proxy E10.5 (sem treino).

Usa as previsões do E087 (rollout 2 passos E8.5→E10.5, seed 53, gate all f0.5) e os gabaritos do placar
T1:val (orig e 5% de tecido ao redor). Perguntas:
  1. referências: teto (meia-metade real vs outra metade) e piso (E9.5) para o variograma;
  2. onde está o erro: decomposição por faixa de detecção do gene e por genes que mudaram E9.5→E10.5;
  3. zeros ou intensidade: cirurgias contrafactuais (quantile-mapping, só intensidade, só zeros);
  4. quanto o variograma depende da estrutura conjunta (embaralhar genes independentemente);
  5. por que o filtro piora o variograma (g2_orig vs g2_s05).
Rodar: uv run --no-sync python -m src.scripts.run_e088_variogram_diag
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import numpy as np

from common import core_metrics as cm

E087 = Path("outputs/population_transformer/E087")
OUT = Path("outputs/population_transformer/E088")
FLOOR, CEIL = 0.005219, 0.000158
N_SEEDS = 20
DET_BINS = [(-1, 0.0, "0"), (0.0, 0.01, "≤1%"), (0.01, 0.05, "1-5%"), (0.05, 0.2, "5-20%"),
            (0.2, 0.5, "20-50%"), (0.5, 1.01, ">50%")]


def lb(v):
    return 100 * cm.skill(v, FLOOR, CEIL, lower_is_better=True)


def pairs_official(nP, nT, G, seed=0, n_pairs=20000, n_cells=1500):
    """Reproduz o sorteio de veckit.variogram_score (células e pares)."""
    rng = np.random.default_rng(seed)
    a = rng.choice(nP, min(n_cells, nP), replace=False)
    b = rng.choice(nT, min(n_cells, nT), replace=False)
    i = rng.integers(0, G, n_pairs); j = rng.integers(0, G, n_pairs)
    k = i != j
    return a, b, i[k], j[k]


def pair_stats(P, T, seed=0):
    a, b, i, j = pairs_official(P.shape[0], T.shape[0], P.shape[1], seed)
    A, B = P[a], T[b]
    va = np.empty(len(i), np.float64); vb = np.empty(len(i), np.float64)
    for s in range(0, len(i), 4000):
        ii, jj = i[s:s + 4000], j[s:s + 4000]
        va[s:s + 4000] = np.sqrt(np.abs(A[:, ii] - A[:, jj])).mean(0)
        vb[s:s + 4000] = np.sqrt(np.abs(B[:, ii] - B[:, jj])).mean(0)
    return i, j, va, vb


def vario(P, T, seed=0):
    _, _, va, vb = pair_stats(P, T, seed)
    return float(((va - vb) ** 2).mean())


def vario_multi(P, T):
    v = np.array([vario(P, T, s) for s in range(N_SEEDS)])
    s = np.array([lb(x) for x in v])
    return {"raw_s0": round(float(v[0]), 6), "lb_s0": round(float(s[0]), 2),
            "lb_mean": round(float(s.mean()), 2), "lb_sd": round(float(s.std(ddof=1)), 2)}


def gene_stats(X):
    det = (X > 0).mean(0)
    mean = X.mean(0)
    nzmean = np.where(det > 0, X.sum(0) / np.maximum((X > 0).sum(0), 1), 0.0)
    return det, mean, nzmean


def cell_stats(X):
    return {"genes_detectados_mediana": float(np.median((X > 0).sum(1))),
            "libsize_expm1_mediana": float(np.median(np.expm1(X.astype(np.float64)).sum(1))),
            "soma_log_mediana": float(np.median(X.sum(1)))}


def decompose(P, T, detT, changed):
    """Erro por par, agrupado pela maior detecção (no gabarito) entre os dois genes do par."""
    i, j, va, vb = pair_stats(P, T, 0)
    err = (va - vb) ** 2; tot = err.sum()
    dmax = np.maximum(detT[i], detT[j])
    out = {}
    for lo, hi, name in DET_BINS:
        m = (dmax > lo) & (dmax <= hi) if lo >= 0 else dmax == 0
        out[name] = {"frac_pares": round(float(m.mean()), 4), "frac_erro": round(float(err[m].sum() / tot), 4),
                     "vies_medio_pred_menos_true": round(float((va - vb)[m].mean()), 4) if m.any() else None}
    ch = changed[i] | changed[j]
    out["par_com_gene_que_mudou"] = {"frac_pares": round(float(ch.mean()), 4),
                                     "frac_erro": round(float(err[ch].sum() / tot), 4)}
    out["vies_global"] = round(float((va - vb).mean()), 4)
    return out


def quantile_map(P, T, rng):
    """Marginal de cada gene = a do gabarito; ordem das células (estrutura conjunta) = a da previsão."""
    nP, G = P.shape; nT = T.shape[0]
    Ts = np.sort(T, axis=0)
    idx = np.minimum(((np.arange(nP) + 0.5) / nP * nT).astype(int), nT - 1)
    Q = np.empty_like(P)
    for s in range(0, G, 4000):
        blk = P[:, s:s + 4000] + rng.uniform(0, 1e-6, (nP, min(4000, G - s))).astype(np.float32)
        r = np.argsort(np.argsort(blk, axis=0), axis=0)
        Q[:, s:s + 4000] = np.take_along_axis(Ts[idx, s:s + 4000], r, axis=0)
    return Q


def intensity_only(P, T):
    _, _, nzP = gene_stats(P); _, _, nzT = gene_stats(T)
    f = np.where((nzP > 0) & (nzT > 0), nzT / np.maximum(nzP, 1e-12), 1.0).astype(np.float32)
    return P * f


def zeros_only(P, T, rng):
    """Ajusta só a fração de detecção por gene: zera os menores valores ou acende zeros com valores da própria previsão."""
    Q = P.copy(); detT = (T > 0).mean(0); nP = P.shape[0]
    for g in range(P.shape[1]):
        x = Q[:, g]; nz = np.flatnonzero(x > 0); want = int(round(detT[g] * nP))
        if len(nz) > want:
            x[nz[np.argsort(x[nz])[:len(nz) - want]]] = 0
        elif len(nz) < want:
            z = np.flatnonzero(x == 0); add = rng.choice(z, want - len(nz), replace=False)
            pool = x[nz] if len(nz) else T[:, g][T[:, g] > 0]
            x[add] = rng.choice(pool, len(add))
    return Q


def shuffle_genes(X, rng):
    return np.stack([X[rng.permutation(X.shape[0]), g] for g in range(X.shape[1])], 1) if False else \
        np.take_along_axis(X, np.argsort(rng.random(X.shape), axis=0), axis=0)


def main():
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(88)

    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); hA, hB = cm.split_half(len(sub), 0)
    lab_all = ad.read_h5ad("data/E105.h5ad", backed="r").obs["celltype"].to_numpy(str)
    keys = {}
    for hname, h, sd in (("A", hA, 0), ("B", hB, 1)):
        rows = sub[h]; X = cm.to_dense(_ler_linhas("data/E105.h5ad", rows)).astype(np.float32)
        cls = to_class(lab_all[rows]); s = np.flatnonzero(cls == "surrounding"); o = int((cls != "surrounding").sum())
        perm = np.random.default_rng(sd).permutation(s); k = int(round(0.05 * o / 0.95))
        keep = np.ones(len(cls), bool); keep[perm[k:]] = False
        keys[f"{hname}_orig"] = X; keys[f"{hname}_s05"] = X[keep]
        log(f"metade {hname}: {X.shape[0]} células, s05 {int(keep.sum())}")
    T = keys["A_s05"]
    preds = {n: np.asarray(ad.read_h5ad(E087 / "preds" / f"{n}.h5ad").X, dtype=np.float32)
             for n in ("g2_s05", "g2_orig", "g15_orig", "g1_orig")}

    res = {"config": {"n_seeds_pares": N_SEEDS, "rng": 88, "gabarito_principal": "A_s05 (= E087 s05)",
                      "anchors": [FLOOR, CEIL]}}

    # 1. referências e reprodução
    e087 = json.loads((E087 / "scores/results.json").read_text())["scores"]
    v = vario(preds["g2_s05"], T)
    res["reproducao"] = {"g2_s05__s05_aqui": round(v, 6), "g2_s05__s05_E087": e087["g2_s05__s05"]["raw"]["variogram"]}
    log(f"reprodução: {res['reproducao']}")
    res["referencias"] = {
        "teto_metadeB_s05_vs_A_s05": vario_multi(keys["B_s05"], T),
        "teto_metadeB_orig_vs_A_orig": vario_multi(keys["B_orig"], keys["A_orig"]),
        "piso_E95_vs_A_s05": vario_multi(ref, T),
        "piso_E95_vs_A_orig": vario_multi(ref, keys["A_orig"]),
    }
    res["previsoes"] = {f"{n}__A_s05": vario_multi(P, T) for n, P in preds.items()}
    res["previsoes"] |= {f"{n}__A_orig": vario_multi(P, keys["A_orig"]) for n, P in preds.items()}
    log("referências e previsões ok")

    # 2. decomposição
    detT, meanT, nzT = gene_stats(T); _, meanR, _ = gene_stats(ref)
    d = np.abs(meanT - meanR); changed = d >= np.quantile(d[detT > 0], 0.95)
    res["genes"] = {"frac_genes_nunca_detectados_no_gabarito": round(float((detT == 0).mean()), 4),
                    "genes_por_faixa": {n: int(((detT > lo) & (detT <= hi)).sum() if lo >= 0 else (detT == 0).sum())
                                        for lo, hi, n in DET_BINS}}
    res["decomposicao"] = {f"{n}__A_s05": decompose(P, T, detT, changed) for n, P in
                           (("g2_s05", preds["g2_s05"]), ("g2_orig", preds["g2_orig"]),
                            ("g1_orig", preds["g1_orig"]), ("teto_B_s05", keys["B_s05"]), ("piso_E95", ref))}
    log("decomposição ok")

    # 3. marginais por gene: previsão vs gabarito
    marg = {}
    for n, P in (("g2_s05", preds["g2_s05"]), ("g2_orig", preds["g2_orig"]), ("teto_B_s05", keys["B_s05"]),
                 ("piso_E95", ref)):
        detP, meanP, nzP = gene_stats(P); m = detT > 0.01
        marg[n] = {"det_razao_mediana(pred/true, genes>1%)": round(float(np.median(detP[m] / detT[m])), 3),
                   "nzmean_razao_mediana": round(float(np.median(nzP[m] / np.maximum(nzT[m], 1e-9))), 3),
                   "genes_detectados_pred_mas_nunca_true": int(((detP > 0) & (detT == 0)).sum()),
                   "genes_nunca_pred_mas_true>1%": int(((detP == 0) & (detT > 0.01)).sum()),
                   "corr_det": round(float(np.corrcoef(detP, detT)[0, 1]), 4),
                   "corr_nzmean(genes>1%)": round(float(np.corrcoef(nzP[m], nzT[m])[0, 1]), 4)} | cell_stats(P)
    marg["gabarito_A_s05"] = cell_stats(T)
    res["marginais"] = marg
    log("marginais ok")

    # 4. cirurgias
    cir = {}
    for n in ("g2_s05", "g2_orig"):
        P = preds[n]
        cir[f"{n}_quantile_map"] = vario_multi(quantile_map(P, T, rng), T)
        cir[f"{n}_so_intensidade"] = vario_multi(intensity_only(P, T), T)
        cir[f"{n}_so_zeros"] = vario_multi(zeros_only(P, T, rng), T)
        cir[f"{n}_quantile_map_embaralhado"] = vario_multi(shuffle_genes(quantile_map(P, T, rng), rng), T)
        log(f"cirurgias {n} ok")
    cir["teto_B_s05_embaralhado"] = vario_multi(shuffle_genes(keys["B_s05"], rng), T)
    res["cirurgias"] = cir

    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
