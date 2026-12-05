"""E128 (real): pseudo-gabarito T so com celulas REAIS (E85/E95/E105) deslocadas por gene.

x = [z (K logits de cluster K-means das celulas reais), a (coef. de deslocamento por arquivo da base)].
delta = sum_j a_j (pb_j - pb_ref); celulas: c' = c*exp(delta), renormalizadas a CP10k, log1p.
Base = alvos da busca. bahia nunca entra como alvo nem base (so e pontuado, cego).

    uv run --no-sync python -m src.scripts.run_e128_real_fit --alvos E080,E110,E094,daniel --budget 500 --seed 0 --tag all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from src.approaches.pseudo_truth import fit
from src.scripts.run_e128_pseudo_truth_fit import ALVOS as ALVOS3
from src.scripts.run_e128_pseudo_truth_fit import COMPS, N_TRUTH, OUT, Avaliador, carregar_pool, rss_mb, tabela

ALVOS = {**ALVOS3, "daniel": {"de_score": 67.3, "de_direction": 68.0, "mmd_u": 69.9, "variogram": 64.6},
         # bahia: nota informada em 2026-11-24; só entra como alvo se pedida em --alvos
         "bahia": {"de_score": 65.2, "de_direction": 73.4, "mmd_u": 59.5, "variogram": 57.5}}
REAIS = ("E85", "E95", "E105")
K_CL = 48
LB_REAL = {"E080": 68.93, "E110": 65.09, "E094": 70.66, "daniel": 67.72, "bahia": 64.00}


def _renorm(X: sparse.csr_matrix, c: np.ndarray) -> sparse.csr_matrix:
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    s = np.bincount(rows, weights=c, minlength=X.shape[0])
    fator = np.where(s > 0, 1e4 / np.where(s > 0, s, 1.0), 0.0)
    X.data = np.log1p(c * fator[rows]).astype(np.float32)
    return X


def aplicar_delta(Xr: sparse.csr_matrix, delta: np.ndarray, tau: float = 0.0) -> sparse.csr_matrix:
    """c = expm1(x); c' = c*exp(delta); linhas renormalizadas a soma 1e4 (soma 0 -> 0); x' = log1p(c'). Zeros ficam zero.
    tau > 0: valores x' em (0, tau) viram 0 e a linha e renormalizada de novo a CP10k (zeros ficam zero)."""
    X = Xr.tocsr().astype(np.float32, copy=True)
    c = np.expm1(X.data.astype(np.float64)) * np.exp(delta[X.indices].astype(np.float64))
    X = _renorm(X, c)
    if tau > 0:
        c2 = np.where((X.data > 0) & (X.data < tau), 0.0, np.expm1(X.data.astype(np.float64)))
        X = _renorm(X, c2)
        X.eliminate_zeros()
    return X


def aplicar_delta_grupos(Xr: sparse.csr_matrix, delta_comum: np.ndarray, grupo_linha: np.ndarray,
                         delta_grupo: np.ndarray, tau: float = 0.0) -> sparse.csr_matrix:
    """delta por linha = delta_comum + delta_grupo[grupo_linha]; aplicado por bloco de linhas do mesmo grupo
    (renormalizacao por linha => equivalente a aplicar linha a linha). delta_grupo: (G, n_genes)."""
    Xr = Xr.tocsr()
    blocos, ordem = [], []
    for g in np.unique(grupo_linha):
        ix = np.where(grupo_linha == g)[0]
        blocos.append(aplicar_delta(Xr[ix], delta_comum + delta_grupo[g], tau))
        ordem.append(ix)
    X = sparse.vstack(blocos, format="csr")
    inv = np.empty(len(grupo_linha), dtype=np.int64)
    inv[np.concatenate(ordem)] = np.arange(len(grupo_linha))
    return X[inv]


def _pb(X: sparse.csr_matrix) -> np.ndarray:
    return np.asarray(X.sum(0)).ravel().astype(np.float64) / X.shape[0]


def base_real(Mr, fonte_real, n_pc: int) -> tuple[np.ndarray, list[str]]:
    """Base de delta sem arquivos de previsao: t1, t2 (diferencas de pseudobulk real) + componentes SVD. Normalizada p99,9|v|=1."""
    cache = OUT / f"basis_real_npc{n_pc}.npz"
    nomes = ["t1", "t2"] + [f"pc{i}" for i in range(n_pc)]
    if cache.exists():
        z = np.load(cache)
        return z["D"], nomes
    from sklearn.decomposition import TruncatedSVD
    pbs = {s: _pb(Mr[fonte_real == s]) for s in REAIS}
    rng = np.random.default_rng(0)
    amostra = []
    for s in REAIS:
        ix = np.where(fonte_real == s)[0]
        n = min(len(ix), int(round(20000 * len(ix) / len(fonte_real))))
        amostra.append(rng.choice(ix, n, replace=False))
    amostra = np.sort(np.concatenate(amostra))
    svd = TruncatedSVD(n_components=n_pc, random_state=0).fit(Mr[amostra])
    D = np.vstack([pbs["E105"] - pbs["E95"], pbs["E95"] - pbs["E85"], svd.components_]).astype(np.float64)
    D /= np.maximum(np.percentile(np.abs(D), 99.9, axis=1, keepdims=True), 1e-12)
    np.savez(cache, D=D, n_amostra=len(amostra))
    return D, nomes


class AvaliadorReal(Avaliador):
    def __init__(self, M, fonte, emb, alvos, base, seed=0, basis="files", n_pc=30, use_tau=False,
                 group_delta=0, group_nb=8):
        from sklearn.cluster import KMeans
        super().__init__(M, fonte, np.zeros(len(fonte), dtype=np.int32), alvos=alvos)
        self.real_idx = np.where(np.isin(fonte, REAIS))[0]
        self.Mr = M[self.real_idx]
        self.fonte_real = fonte[self.real_idx]
        rot = KMeans(K_CL, random_state=0, n_init=3).fit_predict(emb[self.real_idx])
        self.rot = rot
        self.mapper = fit.TruthMapper(rot, N_TRUTH)
        self.K = K_CL
        self.basis, self.use_tau = basis, use_tau
        if basis == "real":
            self.D, self.base = base_real(self.Mr, self.fonte_real, n_pc)
        else:
            self.base = list(base)
            self.D = np.stack([self.preds[j].pb - self.ref.pb for j in self.base]).astype(np.float64)
        self.nb = len(self.base)
        self.G, self.gnb = int(group_delta), min(int(group_nb), self.nb)
        if self.G > 0:
            cent = np.stack([emb[self.real_idx][rot == k].mean(0) for k in range(K_CL)])
            self.grupo_cl = KMeans(self.G, random_state=0, n_init=10).fit_predict(cent)
        else:
            self.grupo_cl = None
        self.M = None  # libera o reservatorio completo (so linhas reais + PredCache ficam)
        import gc
        gc.collect()

    @staticmethod
    def tau_de(u):
        return 0.8 / (1.0 + np.exp(-u))

    def x0(self):
        p = np.bincount(self.rot[self.fonte_real == "E105"], minlength=self.K) / (self.fonte_real == "E105").sum()
        a0 = np.zeros(self.nb) if self.basis == "real" else np.full(self.nb, 1.0 / self.nb)
        return np.concatenate([np.log(np.maximum(p, 1e-3)), a0] + ([[-3.0]] if self.use_tau else [])
                              + ([np.zeros(self.G * self.gnb)] if self.G > 0 else []))

    def n_base_params(self):
        return self.K + self.nb + (1 if self.use_tau else 0)

    def coef_grupo(self, x):
        if self.G == 0:
            return None
        return np.asarray(x[self.n_base_params():self.n_base_params() + self.G * self.gnb]).reshape(self.G, self.gnb)

    def T(self, x):
        z, a = x[:self.K], x[self.K:self.K + self.nb]
        tau = self.tau_de(x[self.K + self.nb]) if self.use_tau else 0.0
        idx, cnt = self.mapper.indices(z)
        delta = a @ self.D
        if self.G > 0:
            dg = self.coef_grupo(x) @ self.D[:self.gnb]
            Xs = aplicar_delta_grupos(self.Mr[idx], delta, self.grupo_cl[self.rot[idx]], dg, tau)
        else:
            Xs = aplicar_delta(self.Mr[idx], delta, tau)
        return Xs.toarray(), idx, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alvos", default="E080,E110,E094,daniel")
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma0", type=float, default=0.5)
    ap.add_argument("--tag", default="all")
    ap.add_argument("--basis", choices=["files", "real"], default="files")
    ap.add_argument("--n-pc", type=int, default=30)
    ap.add_argument("--tau", action="store_true")
    ap.add_argument("--group-delta", type=int, default=0)
    ap.add_argument("--group-nb", type=int, default=8)
    ap.add_argument("--warm", default=None)
    args = ap.parse_args()
    names = args.alvos.split(",")
    alvos = {k: ALVOS[k] for k in names}
    M, fonte, _ = carregar_pool()
    emb = np.load(OUT / "pool" / "emb.npy")
    av = AvaliadorReal(M, fonte, emb, alvos, base=names, seed=args.seed, basis=args.basis, n_pc=args.n_pc,
                       use_tau=args.tau, group_delta=args.group_delta, group_nb=args.group_nb)
    del M
    x0 = av.x0()
    if args.warm:
        wp = Path(args.warm) / "melhor_x.npy"
        if not wp.exists():
            raise SystemExit(f"--warm: {wp} nao existe (busca anterior ainda nao gravou melhor_x.npy)")
        xw = np.load(wp)
        nbp = av.n_base_params()
        if len(xw) != nbp:
            raise SystemExit(f"--warm: dimensao {len(xw)} != {nbp} esperada (K, base, tau devem coincidir)")
        x0[:nbp] = xw
        print(f"warm start de {wp} ({nbp} params)", flush=True)
    nb = av.nb

    def coef(bx):
        return dict(zip(av.base, map(float, bx[av.K:av.K + nb])))

    def tau_of(bx):
        return float(av.tau_de(bx[av.K + nb])) if av.use_tau else 0.0
    def grupos_info():
        if av.G == 0:
            return None
        gl = av.grupo_cl[av.rot]
        return [{"grupo": g, "clusters": [int(k) for k in np.where(av.grupo_cl == g)[0]], "n_celulas_reais": int((gl == g).sum()),
                 "fontes": {s: int(((gl == g) & (av.fonte_real == s)).sum()) for s in REAIS}} for g in range(av.G)]

    def coef_g(bx):
        c = av.coef_grupo(bx)
        return None if c is None else {str(g): dict(zip(av.base[:av.gnb], map(float, c[g]))) for g in range(av.G)}
    out = OUT / f"real_fit_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()

    def on_gen(gen, n, bx, bf, bd, gmin, sigma):
        idx, cnt = av.mapper.indices(bx[:av.K])
        w = fit.softmax(bx[:av.K])
        top = np.argsort(-w)[:5]
        comp = {s: int((av.fonte_real[idx] == s).sum()) for s in REAIS}
        log.append({"gen": gen, "n_eval": n, "melhor": bf, "min_geracao": gmin, "sigma": sigma, "erros": bd,
                    "a": coef(bx), "tau": tau_of(bx), "rss_mb_x": 0,
                    "top5": [(int(k), float(w[k])) for k in top], "composicao": comp,
                    "t_s": round(time.time() - t0, 1), "rss_mb": round(rss_mb())})
        (out / "log.json").write_text(json.dumps(log, indent=1))
        np.save(out / "melhor_x.npy", bx)
        print(f"gen {gen} n {n} melhor {bf:.1f} min_ger {gmin:.1f} sigma {sigma:.3f} a "
              + " ".join(f"{j}:{v:.2f}" for j, v in list(coef(bx).items())[:6]) + f" tau {tau_of(bx):.3f} rss {rss_mb():.0f} comp {comp} t {time.time()-t0:.0f}s", flush=True)

    bx, bf, hist = fit.minimize(av, x0, args.budget, sigma0=args.sigma0, seed=args.seed, on_generation=on_gen)
    t_busca = time.time() - t0
    r, idx, cnt = av.score(bx, exact=True, n_threads=None)
    perda_exata = sum((r["preds"][n]["skills"][c] - alvos[n][c]) ** 2 for n in alvos for c in COMPS)
    res = {"config": vars(args) | {"K": K_CL, "n_truth": N_TRUTH, "base": av.base, "base_tipo": args.basis, "n_pc": args.n_pc, "tau_flag": args.tau},
           "perda_busca": bf, "perda_exata": perda_exata,
           "tabela_exata": tabela(r, {**ALVOS}), "composicao": {s: int((av.fonte_real[idx] == s).sum()) for s in REAIS},
           "a": coef(bx), "tau": tau_of(bx), "G": av.G, "group_nb": av.gnb, "warm": args.warm,
           "grupos": grupos_info(), "coef_grupo": coef_g(bx), "ancoras": r["anchors"]["usadas"], "info": r["info"],
           "segundos_busca": t_busca, "seg_por_aval": t_busca / max(1, av.n_eval), "pico_rss_mb": rss_mb(),
           "segundos": time.time() - t0}
    (out / "resultado.json").write_text(json.dumps(res, indent=1, default=float))
    np.save(out / "melhor_idx.npy", av.real_idx[idx])
    np.save(out / "melhor_x.npy", bx)
    print(json.dumps({k: res[k] for k in ("perda_busca", "perda_exata", "composicao", "tau", "a")}, indent=1))
    for n, d in res["tabela_exata"].items():
        print(n, " ".join(f"{c}:{d[c]['alvo']}/{d[c]['obtido']:.1f}" for c in COMPS), f"total {d['total_obtido']:.2f}")


if __name__ == "__main__":
    main()
