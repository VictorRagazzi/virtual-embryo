"""E128: verifica src.approaches.pseudo_truth.fast_score contra o veckit e as ancoras oficiais T1:val.

    uv run --no-sync python -m src.scripts.run_e128_verify_fast_score
"""
from __future__ import annotations

import json
import resource
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy.stats
from common import core_metrics as cm

from src.approaches.pseudo_truth import fast_score as fs
from src.scripts.score_local import (N_E95, N_E105, _genes_h5, _ler_linhas, _mwu_em_blocos, _subamostra,
                                     _validar_previsao)

PT = Path("outputs/population_transformer")
GAB = PT / "E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad"
PREDS = {"E094": PT / "E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
         "E110": PT / "E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad"}
OFICIAIS = {"de_score": (0.0, 0.8464), "de_direction": (0.0, 0.7901),
            "mmd_u": (0.08359, 0.00406), "variogram": (0.005219, 0.000158)}
OUT = PT / "E128"


def veckit_direto(pred, truth, ref):
    orig = scipy.stats.mannwhitneyu
    scipy.stats.mannwhitneyu = _mwu_em_blocos(orig)
    try:
        d = cm.de_score(pred, truth, ref)
        return {"de_score": d["score"], "de_direction": cm.de_direction(pred, truth, ref),
                "mmd_u": cm.mmd_unbiased(pred, truth, seed=0),
                "variogram": cm.variogram_score(pred, truth, seed=0), "n_true_de": d["n_true"]}
    finally:
        scipy.stats.mannwhitneyu = orig


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    res = {}
    # ---------------- (a) ancoras T1:val
    n105, genes = _genes_h5("data/E105.h5ad")
    ref95 = _ler_linhas("data/E95.h5ad", _subamostra(N_E95))
    T105 = _ler_linhas("data/E105.h5ad", _subamostra(N_E105))
    rc95 = fs.RefCache(ref95)
    a = {}
    for exact in (False, True):
        t0 = time.time()
        r = fs.score_board(T105, {}, rc95, exact_de=exact)
        dt = time.time() - t0
        med = r["anchors"]["medidas_round"]
        a[f"exact_de={exact}"] = {
            "tempo_s": dt, "n_up": r["info"]["n_up"], "n_dn": r["info"]["n_dn"],
            "piso_medido": med["piso"], "teto_medido": med["teto"],
            "oficial": {k: list(v) for k, v in OFICIAIS.items()},
            "confere": {"de_score_teto": med["teto"]["de_score"] == OFICIAIS["de_score"][1],
                        "de_direction_teto": med["teto"]["de_direction"] == OFICIAIS["de_direction"][1],
                        "mmd_piso": med["piso"]["mmd_u"] == OFICIAIS["mmd_u"][0],
                        "mmd_teto": med["teto"]["mmd_u"] == OFICIAIS["mmd_u"][1],
                        "variogram_piso": med["piso"]["variogram"] == OFICIAIS["variogram"][0],
                        "variogram_teto": med["teto"]["variogram"] == OFICIAIS["variogram"][1]}}
        print("(a)", exact, json.dumps(a[f"exact_de={exact}"], indent=1), flush=True)
    res["a_ancoras_T1val"] = a
    del T105, ref95, rc95

    # ---------------- (b) gabarito E080, previsoes E094/E110
    ref = _ler_linhas("data/E105.h5ad", _subamostra(N_E105))
    rc = fs.RefCache(ref)
    T, _ = _validar_previsao(GAB, genes, False)
    P = {k: _validar_previsao(v, genes, False)[0] for k, v in PREDS.items()}
    pcs = {k: fs.PredCache.from_array(v, k) for k, v in P.items()}
    ia, ib = cm.split_half(len(T), 0)
    direto = {k: veckit_direto(v, T[ia], ref) for k, v in P.items()}
    direto["_teto"] = veckit_direto(T[ib], T[ia], ref)
    direto["_piso"] = veckit_direto(ref, T[ia], ref)
    b = {"veckit_direto": direto}
    for exact in (False, True):
        r = fs.score_board(T, pcs, rc, exact_de=exact, round_server=False)
        cmp = {}
        for k in P:
            cmp[k] = {m: {"modulo": r["preds"][k]["brutas"][m], "veckit": direto[k][m],
                          "rel_diff": (abs(r["preds"][k]["brutas"][m] - direto[k][m]) /
                                       max(1e-30, abs(direto[k][m])))} for m in fs.PESOS}
        for nm, key in (("_piso", "piso"), ("_teto", "teto")):
            cmp[nm] = {m: {"modulo": r["anchors"]["medidas"][key][m], "veckit": direto[nm][m]} for m in fs.PESOS}
        b[f"exact_de={exact}"] = {"info": r["info"], "comparacao": cmp,
                                  "skills_total": {k: {"skills": r["preds"][k]["skills"], "total": r["preds"][k]["total"]}
                                                   for k in P},
                                  "ancoras_usadas": r["anchors"]["usadas"]}
        print("(b)", exact, json.dumps(b[f"exact_de={exact}"], indent=1, default=float), flush=True)
    res["b_E080_vs_E094_E110"] = b

    # ---------------- (c) tempo e memoria: N=1276, 5 previsoes de 1500 celulas
    rng = np.random.default_rng(0)
    base = list(P.values())
    extras = [np.clip(base[0] + rng.normal(0, 0.05, base[0].shape).astype(np.float32) * (base[0] > 0), 0, None).astype(np.float32),
              np.ascontiguousarray(0.5 * (base[0] + base[1]), dtype=np.float32), base[1][::-1].copy()]
    P5 = {f"p{i}": x for i, x in enumerate(base + extras)}
    t0 = time.time()
    pcs5 = {k: fs.PredCache.from_array(v, k) for k, v in P5.items()}
    t_cache = time.time() - t0
    T1276 = T[:1276]
    c = {"t_construir_predcache_5_s": t_cache}
    for exact in (False, True):
      for nt in (None, 4):
        rss0 = rss_mb()
        tracemalloc.start()
        t0 = time.time()
        r1 = fs.score_board(T1276, pcs5, rc, exact_de=exact, n_threads=nt)
        key = f"exact_de={exact},n_threads={nt}"
        c[key] = {"tempo_s": time.time() - t0,
                  "pico_alocado_numpy_MB": tracemalloc.get_traced_memory()[1] / 2**20,
                  "rss_pico_antes_MB": rss0, "rss_pico_depois_MB": rss_mb()}
        tracemalloc.stop()
        # segunda chamada com T diferente (cache de predicoes quente)
        t0 = time.time()
        fs.score_board(T[100:1376], pcs5, rc, exact_de=exact, n_threads=nt)
        c[key]["tempo_chamada_quente_s"] = time.time() - t0
        c[key]["total_p0"] = r1["preds"]["p0"]["total"]
    c["memoria_PredCache_MB"] = sum(p.rows.nbytes for p in pcs5.values()) / 2**20
    print("(c)", json.dumps(c, indent=1), flush=True)
    res["c_tempo_memoria"] = c

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_fast_score.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
