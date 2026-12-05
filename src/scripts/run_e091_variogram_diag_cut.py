"""E091: diagnóstico do variograma (como E088) na previsão de passo único 64,94 com corte 0,3 (E089).

Gabarito = metade A do placar T1:val (1.249, orig); teto = metade B; piso = E9.5 do placar.
Rodar: uv run --no-sync python -m src.scripts.run_e091_variogram_diag_cut
"""
import json
from pathlib import Path

import anndata as ad
import numpy as np

from common import core_metrics as cm
from src.scripts.run_e088_variogram_diag import (decompose, gene_stats, intensity_only, pair_stats, quantile_map,
                                                 vario_multi, zeros_only)

PRED = Path("outputs/population_transformer/E072/gen/ae256_s53_mg3/e10_5_small_zero_0_1500.h5ad")
OUT = Path("outputs/population_transformer/E091")


def main():
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra
    OUT.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(91)
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); hA, hB = cm.split_half(len(sub), 0)
    T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[hA])).astype(np.float32)
    TB = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[hB])).astype(np.float32)
    a105 = ad.read_h5ad("data/E105.h5ad", backed="r"); genes = a105.var_names.to_numpy(str)
    clsT = to_class(a105.obs["celltype"].to_numpy(str)[sub[hA]])
    P0 = np.asarray(ad.read_h5ad(PRED).X, dtype=np.float32); P = np.where(P0 < 0.3, 0, P0).astype(np.float32)

    res = {}
    Z = zeros_only(P, T, rng)
    res["variantes"] = {"controle": vario_multi(P0, T), "corte_0.3": vario_multi(P, T), "teto_B": vario_multi(TB, T),
                        "piso_E95": vario_multi(ref, T),
                        "corte+zeros_por_gene": vario_multi(Z, T), "corte+intensidade": vario_multi(intensity_only(P, T), T),
                        "corte+zeros+intensidade": vario_multi(intensity_only(Z, T), T),
                        "corte+marginais_completas": vario_multi(quantile_map(P, T, rng), T)}
    print(json.dumps(res["variantes"], ensure_ascii=False), flush=True)

    detT, meanT, nzT = gene_stats(T); detP, meanP, nzP = gene_stats(P); detR, meanR, _ = gene_stats(ref)
    d = np.abs(meanT - meanR); changed = d >= np.quantile(d[detT > 0], 0.95)
    res["decomposicao"] = {"corte_0.3": decompose(P, T, detT, changed), "teto_B": decompose(TB, T, detT, changed),
                           "piso_E95": decompose(ref, T, detT, changed)}

    # detecção por gene: excesso vs falta
    m = detT > 0.05
    res["deteccao_por_gene(genes>5%)"] = {
        "n_genes": int(m.sum()),
        "frac_pred_detecta_>1.2x": round(float((detP[m] > 1.2 * detT[m]).mean()), 3),
        "frac_pred_detecta_<0.8x": round(float((detP[m] < 0.8 * detT[m]).mean()), 3),
        "razao_mediana": round(float(np.median(detP[m] / detT[m])), 3),
        "razao_nzmean_mediana": round(float(np.median(nzP[m] / nzT[m])), 3)}

    # genes que mudaram: quanto do caminho E9.5 -> E10.5 a previsão percorre
    ch = changed & (detT + detR > 0)
    frac_path = (meanP[ch] - meanR[ch]) / (meanT[ch] - meanR[ch])
    up = (meanT[ch] > meanR[ch])
    res["genes_que_mudaram"] = {"n": int(ch.sum()), "n_subiram": int(up.sum()), "n_desceram": int((~up).sum()),
                                "fracao_do_caminho_mediana_subiram": round(float(np.median(frac_path[up])), 3),
                                "fracao_do_caminho_mediana_desceram": round(float(np.median(frac_path[~up])), 3),
                                "frac_direcao_errada": round(float((frac_path < 0).mean()), 3)}

    # contribuição por gene ao erro (5 seeds de pares)
    G = P.shape[1]; contrib = np.zeros(G); cnt = np.zeros(G)
    for s in range(5):
        i, j, va, vb = pair_stats(P, T, s); e = (va - vb) ** 2
        np.add.at(contrib, i, e); np.add.at(contrib, j, e); np.add.at(cnt, i, 1); np.add.at(cnt, j, 1)
    share = contrib / contrib.sum()
    order = np.argsort(-share)
    res["concentracao"] = {f"top{k}_genes_frac_erro": round(float(share[order[:k]].sum()), 3) for k in (50, 200, 1000, 3000)}
    classes = ["cardiac", "blood", "surrounding", "ambiguous"]
    grp_mean = np.stack([T[clsT == c].mean(0) for c in classes])
    top = []
    for g in order[:30]:
        top.append({"gene": genes[g], "frac_erro": round(float(share[g]), 4), "det_true": round(float(detT[g]), 3),
                    "det_pred": round(float(detP[g]), 3), "det_E95": round(float(detR[g]), 3),
                    "media_true": round(float(meanT[g]), 3), "media_pred": round(float(meanP[g]), 3),
                    "media_E95": round(float(meanR[g]), 3), "mudou": bool(changed[g]),
                    "grupo_que_mais_expressa": classes[int(np.argmax(grp_mean[:, g]))]})
    res["top30_genes"] = top
    over = (detP > detT)[order[:1000]].mean()
    res["top1000_frac_pred_detecta_mais"] = round(float(over), 3)
    res["top1000_frac_mudou"] = round(float(changed[order[:1000]].mean()), 3)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print("fim", flush=True)


if __name__ == "__main__":
    main()
