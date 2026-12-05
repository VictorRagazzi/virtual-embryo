"""Placar T1 do veckit com cache, para avaliar milhares de gabaritos hipoteticos T contra previsoes fixas.

Reimplementa (resultado identico ao veckit ate o arredondamento do servidor) `de_score`, `de_direction`,
`mmd_unbiased` e `variogram_score` de `common.core_metrics`, reaproveitando:
  * por previsao (`PredCache`): pseudobulk, delta vs referencia, ordem/ranks, linhas sorteadas e, por
    tamanho de verdade, as medias |xi-xj|^p do variograma;
  * por referencia (`RefCache`): pseudobulk, ranks e ordens usados no "chance" do de_score;
  * por gabarito (`TruthCtx`): um unico PCA, conjunto de DE, e (por n de previsao) a amostra B, a
    largura gamma0, os termos Kbb do MMD e as medias do variograma da verdade.

Sequencia do rng: em mmd_unbiased e variogram_score o rng(seed) sorteia primeiro as linhas da previsao,
depois as da verdade (e o variograma, depois, os pares de genes). Os indices dependem so de
(n_pred, n_true, G) e sao reproduzidos pelas mesmas chamadas `choice`/`integers`, memorizadas.

Memoria: cada PredCache guarda em float32 denso a uniao das linhas sorteadas (<= n_pred x G x 4 bytes).

Uso:
    ref = RefCache(ref_array)
    preds = {"E094": PredCache.from_array(X94), ...}
    res = score_board(T, preds, ref, exact_de=False)
"""
from __future__ import annotations

import numpy as np

try:
    from common import core_metrics as cm
except ImportError as e:  # pragma: no cover
    raise ImportError("requer o pacote veckit (common.core_metrics)") from e

PESOS = {"de_score": 0.25, "de_direction": 0.25, "mmd_u": 0.30, "variogram": 0.20}
LOWER_IS_BETTER = {"de_score": False, "de_direction": False, "mmd_u": True, "variogram": True}
CASAS = {"de_score": 4, "de_direction": 4, "mmd_u": 5, "variogram": 6}
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
MIN_LFC = cm.MIN_LFC
N_MMD, N_PC, N_VG_CELLS, N_PAIRS, VG_P = 2000, 30, 1500, 20000, 0.5

_IDX_CACHE: dict = {}


def _f32(X):
    X = cm.to_dense(X)
    return np.ascontiguousarray(X, dtype=np.float32)


def round_like_server(brutas: dict) -> dict:
    """Arredondamento do servidor: de_score 4, de_direction 4, mmd 5, variograma 6 casas (nan -> None)."""
    out = {}
    for k, v in brutas.items():
        out[k] = None if v is None or not np.isfinite(v) else round(float(v), CASAS[k])
    return out


# ------------------------------------------------------------------ indices do rng (memorizados)
def _mmd_idx(n_pred, n_true, seed=0):
    key = ("mmd", n_pred, n_true, seed)
    if key not in _IDX_CACHE:
        rng = np.random.default_rng(seed)
        ia = rng.choice(n_pred, min(N_MMD, n_pred), replace=False)
        ib = rng.choice(n_true, min(N_MMD, n_true), replace=False)
        _IDX_CACHE[key] = (ia, ib)
    return _IDX_CACHE[key]


def _vg_idx(n_pred, n_true, G, seed=0):
    key = ("vg", n_pred, n_true, G, seed)
    if key not in _IDX_CACHE:
        rng = np.random.default_rng(seed)
        ia = rng.choice(n_pred, min(N_VG_CELLS, n_pred), replace=False)
        ib = rng.choice(n_true, min(N_VG_CELLS, n_true), replace=False)
        i = rng.integers(0, G, N_PAIRS)
        j = rng.integers(0, G, N_PAIRS)
        keep = i != j
        _IDX_CACHE[key] = (ia, ib, i[keep], j[keep])
    return _IDX_CACHE[key]


# ------------------------------------------------------------------ DE helpers
def _overlap(order, up_t, dn_t):
    """Equivalente a core_metrics._signed_overlap dado `order = argsort(-lfc_pred)`."""
    n_up, n_dn = len(up_t), len(dn_t)
    if n_up + n_dn == 0:
        return float("nan")
    pred_up = order[:n_up]
    pred_dn = order[len(order) - n_dn:] if n_dn else np.array([], int)
    hit = len(np.intersect1d(pred_up, up_t)) + len(np.intersect1d(pred_dn, dn_t))
    return hit / (n_up + n_dn)


def _de_sets(truth, ref, lfc, exact, alpha=0.05, min_lfc=MIN_LFC, min_cells=10, bloco=1000):
    """Conjunto de genes DE (up, down). exact=True replica de_genes (MWU + BH); False so o limiar de lfc."""
    if truth.shape[0] < min_cells or ref.shape[0] < min_cells:
        return np.array([], int), np.array([], int)
    if exact:
        from scipy.stats import mannwhitneyu
        ps = []
        with np.errstate(all="ignore"):
            for s in range(0, truth.shape[1], bloco):
                ps.append(mannwhitneyu(truth[:, s:s + bloco], ref[:, s:s + bloco], axis=0,
                                       alternative="two-sided")[1])
        p = np.nan_to_num(np.concatenate(ps), nan=1.0)
        order = np.argsort(p)
        m = len(p)
        below = p[order] <= alpha * (np.arange(1, m + 1) / m)
        k = int(np.max(np.where(below)[0]) + 1) if below.any() else 0
        sig = order[:k]
        if min_lfc > 0:
            sig = sig[np.abs(lfc[sig]) >= min_lfc]
    else:
        sig = np.where(np.abs(lfc) >= min_lfc)[0]
    return sig[lfc[sig] > 0], sig[lfc[sig] < 0]


# ------------------------------------------------------------------ caches
class RefCache:
    """Referencia (E10.5 subamostrado): pseudobulk, ranks e ordens do 'chance' do de_score."""

    def __init__(self, X):
        self.X = _f32(X)
        self.n, self.G = self.X.shape
        self.pb = cm.pseudobulk(self.X)
        self.rank_pb = cm._ranks(self.pb)
        self.order_pos = np.argsort(-np.asarray(self.pb, float))
        self.order_neg = np.argsort(-np.asarray(-self.pb, float))
        self._self_pred = None

    def as_pred(self):
        if self._self_pred is None:
            self._self_pred = PredCache.from_array(self.X, name="ref")
        return self._self_pred


class PredCache:
    """Previsao fixa. Guarda pseudobulk e as linhas que os metodos amostrais usam."""

    def __init__(self, name, n, G, pb, rows, pos_mmd, pos_vg):
        self.name, self.n, self.G, self.pb = name, n, G, pb
        self.rows, self.pos_mmd, self.pos_vg = rows, pos_mmd, pos_vg
        self._dp = {}      # id(ref) -> (dp, order, rank)
        self._va = {}      # n_true -> mean |xi-xj|^p da previsao

    @classmethod
    def from_array(cls, X, name="pred"):
        """As linhas sorteadas dependem so de n_pred (primeira chamada `choice` do rng seed 0)."""
        seed = 0
        X = _f32(X)
        n, G = X.shape
        ia = np.random.default_rng(seed).choice(n, min(N_MMD, n), replace=False)
        iv = np.random.default_rng(seed).choice(n, min(N_VG_CELLS, n), replace=False)
        union = np.unique(np.concatenate([ia, iv]))
        rows = X[union]
        pos_mmd = np.searchsorted(union, ia)
        pos_vg = np.searchsorted(union, iv)
        return cls(name, n, G, cm.pseudobulk(X), rows, pos_mmd, pos_vg)

    def dp_info(self, ref: RefCache):
        k = id(ref)
        if k not in self._dp:
            dp = self.pb - ref.pb
            self._dp[k] = (dp, np.argsort(-np.asarray(dp, float)), None)
        return self._dp[k]

    def rank_dp(self, ref):
        dp, order, rk = self.dp_info(ref)
        if rk is None:
            rk = cm._ranks(dp)
            self._dp[id(ref)] = (dp, order, rk)
        return rk

    def va(self, n_true, i, j):
        if n_true not in self._va:
            ia, _, ii, jj = _vg_idx(self.n, n_true, self.G)
            A = self.rows[self.pos_vg]
            self._va[n_true] = (np.abs(A[:, ii] - A[:, jj]) ** VG_P).mean(0)
        return self._va[n_true]


class TruthCtx:
    """Tudo que depende so do gabarito (e da referencia): DE, PCA e termos por n de previsao."""

    def __init__(self, truth, ref: RefCache, exact_de=False):
        from sklearn.decomposition import PCA
        self.truth = _f32(truth)
        self.ref, self.exact_de = ref, exact_de
        self.n, self.G = self.truth.shape
        self.pb = cm.pseudobulk(self.truth)
        self.lfc = self.pb - ref.pb
        self.dt = self.lfc
        self.up, self.dn = _de_sets(self.truth, ref.X, self.lfc, exact_de)
        c_up = _overlap(ref.order_pos, self.up, self.dn)
        c_dn = _overlap(ref.order_neg, self.up, self.dn)
        self.chance = max(c_up, c_dn)
        self.rank_dt = cm._ranks(self.dt)
        self.std_dt = np.std(self.dt)
        self.pca = PCA(n_components=min(N_PC, self.G), random_state=0).fit(self.truth)
        self._grp = {}

    def group(self, n_pred):
        """Termos da verdade que dependem do n da previsao (via sequencia do rng)."""
        if n_pred in self._grp:
            return self._grp[n_pred]
        from sklearn.metrics.pairwise import euclidean_distances
        _, ib = _mmd_idx(n_pred, self.n)
        B = self.pca.transform(self.truth[ib])
        d2 = np.sum((B[:, None] - B[None, :]) ** 2, -1)
        gamma0 = 1.0 / (np.median(d2[d2 > 0]) + 1e-9)
        nb = B.shape[0]
        dbb = euclidean_distances(B, B, squared=True)
        kbb = []
        for s in SCALES:
            K = dbb.copy()
            K *= -(gamma0 * s)
            np.exp(K, K)
            np.fill_diagonal(K, 0.0)
            kbb.append(K.sum() / (nb * (nb - 1)))
        _, ibv, ii, jj = _vg_idx(n_pred, self.n, self.G)
        Bv = self.truth[ibv]
        vb = (np.abs(Bv[:, ii] - Bv[:, jj]) ** VG_P).mean(0)
        g = {"B": B, "gamma0": gamma0, "kbb": kbb, "vb": vb}
        self._grp[n_pred] = g
        return g

    # ---- metricas
    def de_score(self, pc: PredCache):
        up, dn = self.up, self.dn
        if len(up) + len(dn) == 0:
            return float("nan")
        if np.std(self.dt) < 1e-12:
            return float("nan")
        dp, order, _ = pc.dp_info(self.ref)
        if np.std(dp) < 1e-2 * np.std(self.dt):
            return 0.0
        raw = _overlap(order, up, dn)
        return float((raw - self.chance) / (1 - self.chance)) if self.chance < 1 else float("nan")

    def de_direction(self, pc: PredCache):
        dp = pc.dp_info(self.ref)[0]
        dt = self.dt
        if np.std(dt) < 1e-12 or np.std(dp) < 1e-2 * np.std(dt):
            return 0.0
        C = np.corrcoef(np.vstack([pc.rank_dp(self.ref), self.rank_dt, self.ref.rank_pb]))
        if not np.all(np.isfinite(C)):
            return 0.0
        if 1.0 - abs(C[0, 2]) < 1e-6:
            return 0.0
        num = C[0, 1] - C[0, 2] * C[1, 2]
        den = np.sqrt(max((1 - C[0, 2] ** 2) * (1 - C[1, 2] ** 2), 1e-12))
        r = num / den
        return float(np.clip(r, -1.0, 1.0)) if np.isfinite(r) else 0.0

    def mmd_u(self, pc: PredCache):
        from sklearn.metrics.pairwise import euclidean_distances
        g = self.group(pc.n)
        A = self.pca.transform(pc.rows[pc.pos_mmd])
        na = A.shape[0]
        daa = euclidean_distances(A, A, squared=True)
        dab = euclidean_distances(A, g["B"], squared=True)
        tot = 0.0
        for s, kbb in zip(SCALES, g["kbb"]):
            gm = g["gamma0"] * s
            Kaa = daa.copy(); Kaa *= -gm; np.exp(Kaa, Kaa)
            Kab = dab.copy(); Kab *= -gm; np.exp(Kab, Kab)
            np.fill_diagonal(Kaa, 0.0)
            tot += (Kaa.sum() / (na * (na - 1)) + kbb - 2 * Kab.mean())
        return float(tot / len(SCALES))

    def variogram(self, pc: PredCache):
        g = self.group(pc.n)
        va = pc.va(self.n, None, None)
        return float(((va - g["vb"]) ** 2).mean())

    def metrics(self, pc: PredCache) -> dict:
        return {"de_score": self.de_score(pc), "de_direction": self.de_direction(pc),
                "mmd_u": self.mmd_u(pc), "variogram": self.variogram(pc)}


# ------------------------------------------------------------------ placar
def _skills(vals, anchors):
    sk = {}
    for k in PESOS:
        v = vals[k]
        floor, ceil = anchors[k]
        sk[k] = 0.0 if v is None else 100 * cm.skill(v, floor, ceil, lower_is_better=LOWER_IS_BETTER[k])
        if not np.isfinite(sk[k]):
            sk[k] = 0.0
    return sk


def score_board(T, preds: dict, ref: RefCache, exact_de=False, seed=0, split=True,
                round_server=True, anchors=None, fixed_de_floor=True, n_threads=None) -> dict:
    """Placar para varias previsoes contra um gabarito hipotetico T.

    T: matriz (N x G) float32; se split=True, verdade = T[a], teto = T[b] com (a, b) = split_half(N, seed).
    n_threads: limita as threads BLAS/OpenMP (threadpoolctl); com 16 nucleos o PCA/SVD fica 4-10x mais lento por
    oversubscription (medido), mas o PCA muda ~1e-6 relativo no MMD (diferenca de soma BLAS), entao o
    padrao None (nao limitar) e o unico modo bit-identico ao veckit rodado com as threads padrao.
    ref: RefCache. anchors: dict opcional {metrica: (piso, teto)} para usar ancoras fixas em vez das medidas.
    Devolve {"preds": {nome: {brutas, brutas_round, skills, total}}, "anchors": {...}, "info": {...}}.
    """
    if n_threads:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=n_threads):
            return score_board(T, preds, ref, exact_de, seed, split, round_server, anchors, fixed_de_floor, None)
    T = _f32(T)
    if split:
        a, b = cm.split_half(T.shape[0], seed)
        truth, half = T[a], T[b]
    else:
        truth, half = T, None
    ctx = TruthCtx(truth, ref, exact_de=exact_de)
    medidas = {"piso": ctx.metrics(ref.as_pred())}
    if half is not None:
        medidas["teto"] = ctx.metrics(PredCache.from_array(half, name="teto"))
    conv = (lambda d: round_like_server(d)) if round_server else (lambda d: d)
    med_c = {k: conv(v) for k, v in medidas.items()}
    usadas = {}
    for k in PESOS:
        piso = 0.0 if (fixed_de_floor and k in ("de_score", "de_direction")) else med_c["piso"][k]
        teto = med_c["teto"][k] if "teto" in med_c else None
        usadas[k] = (piso, teto)
    if anchors:
        usadas.update({k: tuple(v) for k, v in anchors.items()})
    out = {}
    for name, pc in preds.items():
        br = ctx.metrics(pc)
        brc = conv(br)
        sk = _skills(brc, usadas)
        out[name] = {"brutas": br, "brutas_round": round_like_server(br), "skills": sk,
                     "total": float(sum(PESOS[k] * sk[k] for k in PESOS))}
    return {"preds": out,
            "anchors": {"medidas": medidas, "medidas_round": {k: round_like_server(v) for k, v in medidas.items()},
                        "usadas": {k: list(v) for k, v in usadas.items()}},
            "info": {"n_true": int(ctx.n), "n_up": int(len(ctx.up)), "n_dn": int(len(ctx.dn)),
                     "exact_de": exact_de}}
