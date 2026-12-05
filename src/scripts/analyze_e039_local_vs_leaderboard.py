"""E039: o pseudo-teste local prediz o ranking do leaderboard E10.5?

Constroi uma tabela candidata x (metricas locais, componentes do leaderboard) e calcula
Spearman, Kendall tau-b (com p-valor de permutacao) e concordancia par-a-par.
Nao le dados h5ad nem E10.5; usa apenas JSONs veckit ja gerados e scores informados pelo
responsavel (copiados em LEADERBOARD, com fonte). Execucao:
    uv run python -m src.scripts.analyze_e039_local_vs_leaderboard
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PT = "outputs/population_transformer"
W = {"de": 0.25, "dir": 0.25, "mmd": 0.30, "var": 0.20}
LB_COLS = ["lb_de", "lb_dir", "lb_mmd", "lb_var", "lb_total"]
# metrica local -> sinal (+1: maior e melhor; -1: menor e melhor)
LOCAL_SIGN = {
    "de_score": 1, "de_direction": 1, "mmd_u": -1, "variogram": -1,
    "pb_rel_err": -1, "composition_JSD": -1, "pseudobulk_pearson": 1,
}
P95 = "E8.5->E9.5 holdout, 512 celulas alvo/512 saida, K=32 (E029/E035)"
P825 = "E8.25->E8.5 externo, 1024 celulas (E021)"

# Scores do leaderboard informados pelo responsavel (DE, direcao, MMD, variograma, total|None).
# total None => recomputado com pesos 0.25/0.25/0.30/0.20 a partir dos componentes exibidos.
# Fontes: docs/EXPERIMENTS.md (secoes citadas), docs/STATUS.md, docs/apresentacao_*.html (E033/E034).
LEADERBOARD = {
    "copy_last": ((50.0, 50.0, 50.0, 50.0), 50.0, "docs/EXPERIMENTS.md (baseline informado = 50 por construcao)"),
    "E020": ((37.9, 46.2, 38.8, 42.7), 41.21, "docs/EXPERIMENTS.md E021 (tabela 'E020 anterior')"),
    "E021": ((38.8, 51.4, 48.4, 48.5), 46.77, "docs/EXPERIMENTS.md E021"),
    "E029_group_delta": ((44.8, 56.5, 54.0, 34.4), 48.405, "docs/EXPERIMENTS.md E029"),
    "E029_small": ((46.3, 58.0, 54.6, 30.8), 48.615, "docs/EXPERIMENTS.md E029"),
    "E030_small_0.125": ((38.9, 52.2, 49.5, 48.1), 47.245, "docs/EXPERIMENTS.md E030"),
    "E030_small_0.25": ((39.7, 52.7, 49.9, 48.0), 47.67, "docs/EXPERIMENTS.md E030"),
    "E031": ((40.5, 53.2, 49.6, 46.8), None, "docs/EXPERIMENTS.md/STATUS E031 (modelo do trio NAO especificado)"),
    "E032_small_b0.2": ((45.5, 54.9, 56.1, 43.1), 50.55, "docs/EXPERIMENTS.md E032/E035 (total 50,55)"),
    "E033": ((37.7, 51.3, 48.6, 46.0), 46.0, "docs/apresentacao_virtual_embryo_E028_E034.html slide 14 (config nao identificada)"),
    "E034": ((43.5, 53.4, 50.6, 39.5), 47.3, "docs/apresentacao_virtual_embryo_E028_E034.html slide 12/14 (config inferida do texto)"),
    "E035_pca32_k32": ((45.6, 55.0, 56.2, 43.1), 50.62, "outputs/population_transformer/E035/leaderboard_reported.json"),
    "E035_pca64_k64": ((44.5, 53.5, 55.8, 42.4), 49.68, "outputs/population_transformer/E035/leaderboard_reported.json"),
    "E036_b0.10": ((45.5, 54.7, 56.2, 45.5), 51.00, "outputs/population_transformer/E036/leaderboard_reported.json"),
    "E036_b0.30": ((45.7, 55.3, 56.1, 41.2), 50.33, "outputs/population_transformer/E036/leaderboard_reported.json"),
}

# Metricas locais inline (somente quando nao ha JSON): E021 (docs/EXPERIMENTS.md, tabela E021 vs copy_last).
E021_LOCAL = {"de_score": 0.0917, "de_direction": 0.1261, "mmd_u": 0.06169, "variogram": 0.001256,
              "pb_rel_err": 0.1049, "composition_JSD": 0.0062, "pseudobulk_pearson": 0.9941}

# candidato -> (arquivo veckit local | "inline:E021" | None, protocolo, match, nota)
LOCAL = {
    "copy_last": ("outputs/analysis/E039/copy_last_E029_seed42_k32_n512.json", P95, "exact",
                  "veckit com --input=reference (gerado nesta tarefa, seed 0); DE/direcao = 0 por construcao; "
                  "valores identicos no alvo E035"),
    "E020": (None, None, "none", "sem metrica local registrada para a candidata enviada"),
    "E021": ("inline:E021", P825, "approx",
             "local = run confirm anchored_0.25 n1024; candidata final retreinada 3 epocas com todos os dados; "
             "copy_last local DE/dir = 0 (0,0917/0,1261 sao do modelo)"),
    "E029_group_delta": (f"{PT}/E029/seed42_k32_n512/veckit_group_delta.json", P95, "same_config_diff_run",
                         "candidata final: 2.500 celulas, 24 grupos ativos, pool 5.000 E9.5"),
    "E029_small": (f"{PT}/E029/seed42_k32_n512/veckit_small.json", P95, "same_config_diff_run",
                   "mesmo checkpoint epoca 246; final 2.500 celulas"),
    "E030_small_0.125": (None, None, "none", "sem scorer local para escala 0,125"),
    "E030_small_0.25": (f"{PT}/E031/seed42_k32_n512/veckit_small_rigid.json", P95, "approx",
                        "proxy: ancoragem rigida E031 (escala expressa 0,25, preserva zeros) ~ E030; nao e a mesma execucao"),
    "E031": (f"{PT}/E031/seed42_k32_n512/veckit_small_selective.json", P95, "approx",
             "modelo do LB nao especificado; assumido small (group_delta/medium disponiveis no mesmo diretorio)"),
    "E032_small_b0.2": (f"{PT}/E032/seed42_k32_n512/veckit_small_zero_0.2.json", P95, "same_config_diff_run",
                        "candidata historica 1.500 celulas nao reproduzida bit a bit (E035)"),
    "E033": (None, None, "none", "config enviada nao identificavel"),
    "E034": (f"{PT}/E034/pca32_k32_seed42_n512/veckit_small.json", P95, "approx",
             "PCA32/K32 small inferido do texto da apresentacao; candidata E10.5 nao existe em outputs/"),
    "E035_pca32_k32": (f"{PT}/E035/pca32_k32_seed42/local/veckit_small_zero_0.2.json", P95, "exact",
                       "mesmo checkpoint/config; final 1.500 celulas"),
    "E035_pca64_k64": (f"{PT}/E035/pca64_k64_seed42/local/veckit_small_zero_0.2.json", P95, "exact",
                       "mesmo checkpoint/config; final 1.500 celulas"),
    "E036_b0.10": (f"{PT}/E032/seed42_k32_n512/veckit_small_zero_0.1.json", P95, "same_config_diff_run",
                   "beta 0,1 do E032 (mesmo checkpoint epoca 246); nao rodado dentro do E036"),
    "E036_b0.30": (None, None, "none", "beta 0,30 nunca avaliado localmente"),
}


def build_table(root: Path) -> pd.DataFrame:
    rows = []
    for cid, (comp, tot, src) in LEADERBOARD.items():
        total = tot if tot is not None else sum(w * c for w, c in zip(W.values(), comp))
        row = {"candidate": cid, "lb_de": comp[0], "lb_dir": comp[1], "lb_mmd": comp[2], "lb_var": comp[3],
               "lb_total": round(total, 3), "lb_total_source": "reported" if tot is not None else "recomputed",
               "lb_source": src}
        path, proto, match, note = LOCAL[cid]
        row.update({k: math.nan for k in LOCAL_SIGN})
        row.update({"local_source": path, "local_protocol": proto, "match": match, "note": note,
                    "local_n_cells": math.nan, "local_scorer_seed": math.nan})
        if path == "inline:E021":
            row.update(E021_LOCAL); row["local_n_cells"] = 1024
        elif path:
            d = json.loads((root / path).read_text())
            row.update({k: d["metrics"][k] for k in LOCAL_SIGN}); row["local_n_cells"] = d["meta"]["truth_cells"]
            row["local_scorer_seed"] = 0 if "analysis/E039" in path or "E035" in path else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def _perm_idx(n: int, n_perm: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.argsort(rng.random((n_perm, n)), axis=1)


def spearman_perm(x, y, perms):
    rx, ry = _ranks(x), _ranks(y)
    def corr(a, b):
        a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
        den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
        return np.where(den > 0, (a * b).sum(-1) / np.where(den > 0, den, 1), np.nan)
    obs = float(corr(rx, ry))
    null = corr(rx[None, :], ry[perms])
    return obs, _pval(obs, null)


def kendall_perm(x, y, perms):
    sx = np.sign(x[:, None] - x[None, :]); sy = np.sign(y[:, None] - y[None, :])
    den = math.sqrt(np.abs(sx).sum() * np.abs(sy).sum())
    if den == 0:
        return math.nan, math.nan
    obs = float((sx * sy).sum() / den)
    sp = sy[perms[:, :, None], perms[:, None, :]]
    null = (sx[None] * sp).sum((1, 2)) / den
    return obs, _pval(obs, null)


def _pval(obs, null):
    if np.isnan(obs):
        return math.nan
    return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (len(null) + 1))


def pairwise_agreement(local_better: np.ndarray, lb: np.ndarray):
    """Fracao de pares (i<j) em que local (ja com sinal 'maior melhor') e LB ordenam igual.
    Pares com empate em qualquer lado sao excluidos. Retorna (fracao, n_pares)."""
    agree = tot = 0
    for i, j in itertools.combinations(range(len(lb)), 2):
        dl, dr = local_better[i] - local_better[j], lb[i] - lb[j]
        if dl == 0 or dr == 0:
            continue
        tot += 1; agree += (dl > 0) == (dr > 0)
    return (agree / tot if tot else math.nan), tot


def correlations(df: pd.DataFrame, n_perm: int, seed: int) -> pd.DataFrame:
    groups = {
        "P95_all": df[df.local_protocol == P95],
        "P95_excl_copy_last": df[(df.local_protocol == P95) & (df.candidate != "copy_last")],
        "P95_exact": df[(df.local_protocol == P95) & (df.match == "exact")],
        "P95_exact_or_same_config": df[(df.local_protocol == P95) & df.match.isin(["exact", "same_config_diff_run"])],
        "mixed_protocols_CONFOUNDED": df[df.local_protocol.notna()],
    }
    out = []
    for gname, g in groups.items():
        for lm, sign in LOCAL_SIGN.items():
            for lb in LB_COLS:
                sub = g[[lm, lb]].dropna()
                n = len(sub)
                rec = {"group": gname, "local_metric": lm, "lb_target": lb, "n": n, "spearman": math.nan,
                       "spearman_p_perm": math.nan, "kendall_tau": math.nan, "kendall_p_perm": math.nan,
                       "pair_agreement": math.nan, "n_pairs": 0}
                if n >= 3:
                    x = sign * sub[lm].to_numpy(float); y = sub[lb].to_numpy(float)  # + = local acha melhor
                    perms = _perm_idx(n, n_perm, seed)
                    rec["spearman"], rec["spearman_p_perm"] = spearman_perm(x, y, perms)
                    rec["kendall_tau"], rec["kendall_p_perm"] = kendall_perm(x, y, perms)
                    rec["pair_agreement"], rec["n_pairs"] = pairwise_agreement(x, y)
                out.append(rec)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/E039"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = build_table(a.root)
    cor = correlations(df, a.n_perm, a.seed)
    df.to_csv(a.out / "table.csv", index=False)
    cor.to_csv(a.out / "correlations.csv", index=False)
    (a.out / "config.json").write_text(json.dumps({
        "seed": a.seed, "n_perm": a.n_perm, "weights": W, "local_sign": LOCAL_SIGN,
        "leaderboard": {k: {"components_de_dir_mmd_var": v[0], "total_reported": v[1], "source": v[2]}
                        for k, v in LEADERBOARD.items()},
        "local_sources": {k: {"file": v[0], "protocol": v[1], "match": v[2], "note": v[3]} for k, v in LOCAL.items()},
        "note": "p-valores bicaudais por permutacao; sem correcao para multiplos testes; n pequeno"}, indent=2))
    key = cor[(cor.group == "P95_all")]
    print(df[["candidate", "match", "de_score", "de_direction", "mmd_u", "variogram", "lb_de", "lb_dir", "lb_mmd", "lb_var", "lb_total"]].to_string())
    print(key[key.local_metric.isin(["de_score", "de_direction", "mmd_u", "variogram"])].round(3).to_string())


if __name__ == "__main__":
    main()
