"""E128f: substituto rapido (so pseudobulk) para DE e direcao do placar T1.

DE e direcao dependem do gabarito apenas pela media por gene (verdade = metade A) contra a referencia;
o conjunto DE usa so o limiar |lfc| >= MIN_LFC (sem MWU, como exact_de=False). O teto depende das celulas
e por isso entra como parametro (medido numa avaliacao completa).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from . import fast_score as fs
from . import fit
from common import core_metrics as cm


def skill_from(valor, teto: float, chance_floor: float = 0.0) -> float:
    """Arredondamento do servidor (4 casas) -> skill 0-100 com piso 0 e teto dado (como fs._skills)."""
    if valor is None or not np.isfinite(valor):
        return 0.0
    v = round(float(valor), 4)
    s = 100 * cm.skill(v, chance_floor, teto, lower_is_better=False)
    return float(s) if np.isfinite(s) else 0.0


def de_dir_raw(pb, ref: "fs.RefCache", pc: "fs.PredCache"):
    """(de_score, de_direction) brutos para pseudobulk `pb` da verdade; replica TruthCtx.de_score/de_direction."""
    lfc = np.asarray(pb, np.float64) - ref.pb
    sig = np.where(np.abs(lfc) >= fs.MIN_LFC)[0]
    up, dn = sig[lfc[sig] > 0], sig[lfc[sig] < 0]
    dt = lfc
    sdt = np.std(dt)
    dp, order, _ = pc.dp_info(ref)
    # de_score
    if len(up) + len(dn) == 0 or sdt < 1e-12:
        de = float("nan")
    elif np.std(dp) < 1e-2 * sdt:
        de = 0.0
    else:
        c_up = fs._overlap(ref.order_pos, up, dn)
        c_dn = fs._overlap(ref.order_neg, up, dn)
        chance = max(c_up, c_dn)
        raw = fs._overlap(order, up, dn)
        de = float((raw - chance) / (1 - chance)) if chance < 1 else float("nan")
    # de_direction
    if sdt < 1e-12 or np.std(dp) < 1e-2 * sdt:
        di = 0.0
    else:
        C = np.corrcoef(np.vstack([pc.rank_dp(ref), cm._ranks(dt), ref.rank_pb]))
        if not np.all(np.isfinite(C)) or 1.0 - abs(C[0, 2]) < 1e-6:
            di = 0.0
        else:
            num = C[0, 1] - C[0, 2] * C[1, 2]
            den = np.sqrt(max((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2), 1e-12))
            r = num / den
            di = float(np.clip(r, -1.0, 1.0)) if np.isfinite(r) else 0.0
    return de, di


class PBSurrogate:
    def __init__(self, av, n_per_cluster: int = 64, seed: int = 0):
        self.av = av
        self.K = av.K
        self.sizes = av.mapper.sizes
        rng = np.random.default_rng(seed)
        sel = []
        for k in range(self.K):
            ix = np.where(av.rot == k)[0]
            sel.append(np.sort(rng.choice(ix, min(n_per_cluster, len(ix)), replace=False)))
        self.sel = sel
        self.rows = np.concatenate(sel)
        self.lab = np.concatenate([np.full(len(s), k) for k, s in enumerate(sel)])
        self.n_rows = np.array([len(s) for s in sel])
        self.Xs = av.Mr[self.rows].tocsr()
        self.grp = av.grupo_cl[self.lab] if av.G > 0 else None

    def counts(self, x):
        return fit.counts_from_w(fit.softmax(x[:self.K]), self.sizes, self.av.mapper.n_total)

    def pb_truth_ref(self, x):
        """Versao de referencia (lenta): usa aplicar_delta_grupos do script."""
        from src.scripts.run_e128_real_fit import aplicar_delta, aplicar_delta_grupos
        av = self.av
        x = np.asarray(x, float)
        cnt = self.counts(x)
        keep = (cnt > 0)[self.lab]
        a = x[av.K:av.K + av.nb]
        tau = float(av.tau_de(x[av.K + av.nb])) if av.use_tau else 0.0
        delta = a @ av.D
        X = self.Xs[keep]
        if av.G > 0:
            dg = av.coef_grupo(x) @ av.D[:av.gnb]
            Xt = aplicar_delta_grupos(X, delta, self.grp[keep], dg, tau)
        else:
            Xt = aplicar_delta(X, delta, tau)
        w = (cnt / np.maximum(self.n_rows, 1))[self.lab][keep]
        P = np.asarray(Xt.T @ w, dtype=np.float64).ravel() / cnt.sum()
        return P

    def de_dir_skills(self, P, ceilings):
        """ceilings: (c_de, c_dir) global ou {nome: (c_de, c_dir)}. Devolve {nome: {de_score, de_direction}}."""
        out = {}
        for name, pc in self.av.preds.items():
            c = ceilings[name] if isinstance(ceilings, dict) else ceilings
            de, di = de_dir_raw(P, self.av.ref, pc)
            out[name] = {"de_score": skill_from(de, c[0]), "de_direction": skill_from(di, c[1])}
        return out

    # ---- versao rapida: opera nos dados do CSR (c = expm1 pre-calculado; exp(delta) por gene)
    def _prep_fast(self):
        X = self.Xs
        self._indptr, self._ind = X.indptr, X.indices.astype(np.int64)
        self._c0 = np.expm1(X.data.astype(np.float64))
        cnt_row = np.diff(X.indptr)
        self._row_of = np.repeat(np.arange(X.shape[0]), cnt_row)
        self._ne = cnt_row > 0
        self._starts = X.indptr[:-1][self._ne]
        g = self.grp if self.grp is not None else np.zeros(X.shape[0], int)
        self._gflat = g[self._row_of].astype(np.int64) * X.shape[1] + self._ind
        self._fast = True

    def _rowsum(self, v):
        s = np.zeros(self.Xs.shape[0])
        s[self._ne] = np.add.reduceat(v, self._starts)
        return s

    def pb_truth(self, x):
        if not getattr(self, "_fast", False):
            self._prep_fast()
        av = self.av
        x = np.asarray(x, float)
        cnt = self.counts(x)
        a = x[av.K:av.K + av.nb]
        tau = float(av.tau_de(x[av.K + av.nb])) if av.use_tau else 0.0
        delta = a @ av.D
        tab = np.exp(delta[None, :] + (av.coef_grupo(x) @ av.D[:av.gnb] if av.G > 0 else 0.0))
        tab = np.broadcast_to(tab, (max(av.G, 1), tab.shape[-1])).ravel() if tab.ndim == 2 else tab
        c = self._c0 * tab[self._gflat]
        s = self._rowsum(c)
        fac = np.where(s > 0, 1e4 / np.where(s > 0, s, 1.0), 0.0)
        c = c * fac[self._row_of]
        if tau > 0:
            # x' = log1p(c) em (0, tau)  <=>  c em (0, expm1(tau)); (float32 em x' ignorado: erro ~1e-7)
            c = np.where((c > 0) & (c < np.expm1(tau)), 0.0, c)
            s = self._rowsum(c)
            fac = np.where(s > 0, 1e4 / np.where(s > 0, s, 1.0), 0.0)
            c = c * fac[self._row_of]
        w = (cnt / np.maximum(self.n_rows, 1))[self.lab][self._row_of]
        return np.bincount(self._ind, weights=w * np.log1p(c), minlength=self.Xs.shape[1]) / cnt.sum()
