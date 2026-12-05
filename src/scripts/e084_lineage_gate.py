"""E084: restringe a mudança decodificada dos genes marcadores às células da própria linhagem.

Motivo (E083): o decoder soma a mesma mudança de globinas (e de marcadores de mesênquima/epitélio) a qualquer célula
com alguma leitura desses genes, o que transforma células de outros tipos em "sangue". Com o gate, a mudança de um
gene marcador da linhagem L é zerada nas células cuja âncora não é da linhagem L; os demais genes não são tocados.
Linhagem da célula = fração das contagens (expm1) da âncora nos marcadores: sangue ≥ 5% (critério do E078);
mesênquima/epitélio > p90 da fração na população real de partida (limiares do E079).
"""
from __future__ import annotations

import numpy as np

from src.scripts.e078_fixes import GLOBINS

MARKERS = {"blood": GLOBINS, "mesenchyme": ("Prrx1", "Col1a1", "Col3a1", "Twist1"),
           "epithelium_ectoderm": ("Krt8", "Krt18", "Epcam")}
GATE_SETS = {"blood": ("blood",), "all": ("blood", "mesenchyme", "epithelium_ectoderm")}
BLOOD_THRESHOLD = 0.05


def shares(matrix, idx: dict) -> dict:
    out = {k: np.zeros(len(matrix)) for k in idx}
    for s in range(0, len(matrix), 2000):
        counts = np.expm1(np.asarray(matrix[s:s + 2000], dtype=np.float64)); total = counts.sum(1)
        for k, v in idx.items(): out[k][s:s + 2000] = counts[:, v].sum(1) / total
    return out


def make_gate(genes, reference, lineages, factor=0.0, blood_inside_factor=1.0, blood_inside_all=False, blood_globin_extra=1.0):
    """`reference` = população real de partida do rollout (define os limiares p90). Devolve gate(anchor, change).
    E085: `factor` ≠ 0 multiplica (em vez de zerar) a mudança dos marcadores nas células fora da linhagem.
    E101: `blood_inside_factor` multiplica a mudança das globinas nas próprias células de sangue (1 = inalterado).
    E107: blood_inside_all=True aplica blood_inside_factor a toda a mudança (todos os genes) das células de sangue
    E107b: blood_globin_extra multiplica, além do fator geral, a mudança das globinas nas células de sangue"""
    if blood_globin_extra != 1.0 and not blood_inside_all:
        raise ValueError("blood_globin_extra exige blood_inside_all")
    pos = {g: i for i, g in enumerate(genes)}
    idx = {k: np.array([pos[g] for g in MARKERS[k] if g in pos]) for k in lineages}
    ref = shares(reference, idx)
    thr = {k: BLOOD_THRESHOLD if k == "blood" else float(np.quantile(ref[k], .9)) for k in lineages}
    member = lambda k, s: s >= thr[k] if k == "blood" else s > thr[k]

    def gate(anchor, change):
        s = shares(anchor, idx); calls = {}; blood_cells = None
        for k in lineages:
            outside = ~member(k, s[k])
            if factor == 0.0: change[np.ix_(outside, idx[k])] = 0
            else: change[np.ix_(outside, idx[k])] *= factor
            if k == "blood" and (blood_inside_factor != 1.0 or blood_globin_extra != 1.0):
                if blood_inside_all: blood_cells = ~outside
                else: change[np.ix_(~outside, idx[k])] *= blood_inside_factor
            calls[k] = 100 * float((~outside).mean())
        if blood_cells is not None: change[blood_cells, :] *= blood_inside_factor
        if blood_globin_extra != 1.0 and blood_cells is not None: change[np.ix_(blood_cells, idx["blood"])] *= blood_globin_extra
        gate.info["calls_pct_cells_in_lineage"].append(calls)
        return change

    gate.info = {"lineages": list(lineages), "factor": factor, "blood_inside_factor": blood_inside_factor, "blood_inside_all": blood_inside_all, "blood_globin_extra": blood_globin_extra, "thresholds": thr, "genes": {k: [str(genes[i]) for i in v] for k, v in idx.items()},
                 "reference_pct_in_lineage": {k: 100 * float(member(k, ref[k]).mean()) for k in lineages},
                 "calls_pct_cells_in_lineage": []}
    return gate
