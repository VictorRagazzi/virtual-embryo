"""E078: correções pós-hoc da inflação de globinas no rollout (reutilizáveis; não alteram o padrão de nenhum script).

A) clip por gene: limita cada gene ao máximo observado no último estágio REAL disponível e renormaliza
   cada célula para CP10k + log1p (iterado até nenhum valor passar do teto, porque a renormalização
   reescala para cima os genes restantes).
B) γ=1 em grupos eritroides: grupo (K-means da origem do passo) cuja mediana por célula da fração de
   contagens de globinas é >= limiar.
"""
from __future__ import annotations

import h5py
import numpy as np

GLOBINS = ("Hbb-y", "Hba-x", "Hbb-bh1", "Hba-a1", "Hbb-bs", "Hbb-bt", "Hba-a2")


def globin_index(genes) -> np.ndarray:
    pos = {g: i for i, g in enumerate(np.asarray(genes, dtype=str))}
    return np.asarray([pos[g] for g in GLOBINS if g in pos], dtype=np.int64)


def gene_max_from_h5ad(path) -> np.ndarray:
    """Máximo por gene da matriz .X (CSC em disco, lida inteira só em data/indptr; sem densificar)."""
    with h5py.File(path, "r") as f:
        x = f["X"]
        if x.attrs.get("encoding-type") != "csc_matrix":
            raise ValueError(f"{path}: esperado csc_matrix")
        data, indptr = x["data"][:], x["indptr"][:]
    out = np.zeros(len(indptr) - 1, dtype=np.float32)
    nonempty = np.flatnonzero(np.diff(indptr) > 0)
    out[nonempty] = np.maximum.reduceat(data, indptr[:-1][nonempty])
    return np.maximum(out, 0)


def clip_to_gene_max(matrix: np.ndarray, gene_max: np.ndarray, max_iter: int = 50, tol: float = 1e-4):
    """A) teto por gene + renormalização CP10k/log1p, iterada. Retorna (matriz float32, estatísticas)."""
    x = np.asarray(matrix, dtype=np.float32)
    cap = np.asarray(gene_max, dtype=np.float32)[None, :]
    first = x > cap + tol
    stats = {"pct_values_clipped_first_pass": 100 * float(first.mean()),
             "pct_cells_with_clip_first_pass": 100 * float(first.any(1).mean())}
    iters = 0
    for iters in range(1, max_iter + 1):
        x = np.minimum(x, cap)
        counts = np.expm1(x.astype(np.float64))
        x = np.log1p(counts * (1e4 / counts.sum(1, keepdims=True))).astype(np.float32)
        if not (x > cap + tol).any():
            break
    stats |= {"iterations": iters, "pct_values_above_cap_final": 100 * float((x > cap + tol).mean())}
    return x, stats


def globin_share(matrix: np.ndarray, idx: np.ndarray) -> np.ndarray:
    counts = np.expm1(np.asarray(matrix, dtype=np.float64))
    return counts[:, idx].sum(1) / counts.sum(1)


def erythroid_flags(matrix, labels, groups: int, idx, threshold: float = 0.05):
    """B) grupos com mediana da fração de globinas por célula >= threshold (só células da origem)."""
    share = globin_share(matrix, idx)
    flags = np.zeros(groups, dtype=bool); table = {}
    for g in range(groups):
        members = share[labels == g]
        if len(members):
            med = float(np.median(members)); flags[g] = med >= threshold
            if flags[g]: table[int(g)] = {"cells": int(len(members)), "median_globin_share": round(med, 4)}
    return flags, table


def globin_diagnostics(matrix, idx, real_max: float, threshold: float = 0.05) -> dict:
    counts = np.expm1(np.asarray(matrix, dtype=np.float64))
    share = counts.max(1) / counts.sum(1); top = counts.argmax(1)
    gshare = counts[:, idx].sum(1) / counts.sum(1)
    return {"cells": int(matrix.shape[0]),
            "pct_cells_above_real_max": 100 * float((np.asarray(matrix).max(1) > real_max).mean()),
            "top_share_median_pct": 100 * float(np.median(share)), "top_share_p90_pct": 100 * float(np.quantile(share, .9)),
            "pct_top_gene_globin": 100 * float(np.isin(top, idx).mean()),
            "pct_cells_erythroid": 100 * float((gshare >= threshold).mean())}


def erythroid_gamma_fn(step_gamma: float, idx, groups: int, threshold: float = 0.05, erythroid_gamma: float = 1.0,
                       fixed_flags=None, sink: dict | None = None):
    """B) fábrica para rollout_step(group_gamma_fn=...): γ por grupo = erythroid_gamma nos grupos eritroides,
    step_gamma nos demais. Com fixed_flags, reutiliza flags (ids de grupo do passo 1); senão aplica a regra
    às células de origem do próprio passo. `sink` recebe flags/tabela para o relatório."""
    def fn(source, labels):
        if fixed_flags is None:
            flags, table = erythroid_flags(source, labels, groups, idx, threshold)
        else:
            flags = np.asarray(fixed_flags, dtype=bool)
            share = globin_share(source, idx)
            table = {int(g): {"cells": int((labels == g).sum()),
                              "median_globin_share": round(float(np.median(share[labels == g])), 4) if (labels == g).any() else None}
                     for g in np.flatnonzero(flags)}
        if sink is not None:
            sink.update(flags=flags.tolist(), flagged=table, mode="fixed_ids" if fixed_flags is not None else "per_step")
        return np.where(flags, erythroid_gamma, step_gamma).astype(np.float64)
    return fn


def blood_prop_freeze_fn(idx, groups: int, threshold: float = 0.05, sink: list | None = None):
    """E110: fábrica para rollout_step(prop_gamma_fn=...): γ de proporção = 0 nos grupos de sangue (mediana de
    globinas >= limiar; a fração da origem é mantida), base_gamma nos demais."""
    def fn(source, labels, base_gamma):
        flags, table = erythroid_flags(source, labels, groups, idx, threshold)
        if sink is not None: sink.append({"flagged": table, "base_gamma": base_gamma})
        return np.where(flags, 0.0, base_gamma).astype(np.float64)
    return fn
