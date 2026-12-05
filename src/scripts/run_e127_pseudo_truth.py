"""E127: pontua candidatas E12.5 usando a 1ª submissão (E080, LB 68,93) como gabarito.

Pseudo-verdade = todas as 1.500 células do arquivo da 1ª submissão. Referência (controle do DE)
= E10.5 real subamostrado a 10% (seed 0), como o servidor faz com o estágio de entrada.
Métricas oficiais do veckit; skill com as âncoras do T1:val (as do T1:test não são conhecidas),
então a escala 0-100 é só aproximada. Braços de sanidade: a própria 1ª submissão (teto) e
copy_last (1.500 células do E10.5, seed 0).

    uv run --no-sync python -m src.scripts.run_e127_pseudo_truth
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.scripts.score_local import (ANCORAS, N_E105, PESOS, _ler_linhas, _mwu_em_blocos,
                                     _subamostra, _validar_previsao, _genes_h5)

PT = Path("outputs/population_transformer")
GABARITO = PT / "E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad"
BRACOS = {
    "E094": PT / "E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
    "E110_g2 (2a sub)": PT / "E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad",
    "E121": PT / "E121/e12_5_E121_conservative_1500.h5ad",
}
OUT = PT / "E127"


def main():
    from common import core_metrics as cm
    import scipy.stats

    _, genes = _genes_h5("data/E105.h5ad")
    verdade, _ = _validar_previsao(GABARITO, genes, False)
    ref = _ler_linhas("data/E105.h5ad", _subamostra(N_E105))
    copy_idx = np.sort(np.random.default_rng(0).choice(N_E105, 1500, replace=False))
    preds = {"sanidade: 1a sub (teto)": verdade,
             "sanidade: copy_last E10.5": _ler_linhas("data/E105.h5ad", copy_idx)}
    for nome, p in BRACOS.items():
        preds[nome], _ = _validar_previsao(p, genes, False)

    original = scipy.stats.mannwhitneyu
    scipy.stats.mannwhitneyu = _mwu_em_blocos(original)
    res = {}
    try:
        for nome, P in preds.items():
            de = cm.de_score(P, verdade, ref)["score"]
            b = {"de_score": None if de is None or not np.isfinite(de) else float(de),
                 "de_direction": float(cm.de_direction(P, verdade, ref)),
                 "mmd_u": float(cm.mmd_unbiased(P, verdade, seed=0)),
                 "variogram": float(cm.variogram_score(P, verdade, seed=0))}
            comp = {k: 0.0 if b[k] is None else 100 * cm.skill(b[k], *ANCORAS[k][:2], lower_is_better=ANCORAS[k][2])
                    for k in PESOS}
            tot = sum(PESOS[k] * comp[k] for k in PESOS)
            res[nome] = {"brutas": b, "componentes_escala_val": comp, "total_escala_val": tot}
            print(nome, json.dumps(b), {k: round(v, 2) for k, v in comp.items()}, round(tot, 2), flush=True)
    finally:
        scipy.stats.mannwhitneyu = original

    OUT.mkdir(parents=True, exist_ok=True)
    cfg = {"gabarito": str(GABARITO), "referencia": "E10.5 subamostra 10% seed 0",
           "ancoras": "T1:val", "copy_last": "1500 células E10.5, rng seed 0",
           "bracos": {k: str(v) for k, v in BRACOS.items()}}
    (OUT / "results.json").write_text(json.dumps({"config": cfg, "resultados": res}, indent=2))


if __name__ == "__main__":
    main()
