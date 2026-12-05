"""E128: parametrizacao w=softmax(z) -> gabarito T, e sep-CMA-ES em numpy (Ros & Hansen 2008)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ w -> T
def softmax(z):
    z = np.asarray(z, float)
    e = np.exp(z - z.max())
    return e / e.sum()


def counts_from_w(w, sizes, n_total):
    """Contagens por cluster: maior resto de n_total*w, com teto = tamanho do cluster (excesso redistribuido
    proporcionalmente entre os clusters ainda com folga)."""
    sizes = np.asarray(sizes, int)
    if n_total > sizes.sum():
        raise ValueError("n_total maior que o reservatorio")
    w = np.asarray(w, float)
    cnt = np.zeros(len(w), int)
    livre = np.ones(len(w), bool)
    resto = n_total
    for _ in range(len(w) + 1):
        ww = np.where(livre, w, 0.0)
        if ww.sum() <= 0:
            ww = np.where(livre, 1.0, 0.0)
        alvo = resto * ww / ww.sum()
        base = np.floor(alvo).astype(int)
        falta = resto - base.sum()
        if falta > 0:
            idx = np.argsort(-(alvo - base), kind="stable")[:falta]
            base[idx] += 1
        cheio = livre & (base >= sizes - cnt)
        if not cheio.any():
            cnt += base
            return cnt
        cnt[cheio] = sizes[cheio]
        livre &= ~cheio
        resto = n_total - cnt.sum()
        if resto == 0:
            return cnt
    raise RuntimeError("counts_from_w nao convergiu")


class TruthMapper:
    """Mapa deterministico w -> indices do reservatorio (numeros aleatorios comuns)."""

    def __init__(self, cluster, n_total=1276, seed_perm=0, seed_order=1):
        self.cluster = np.asarray(cluster)
        self.K = int(self.cluster.max()) + 1
        self.n_total = n_total
        rng = np.random.default_rng(seed_perm)
        self.perm = [rng.permutation(np.where(self.cluster == k)[0]) for k in range(self.K)]
        self.sizes = np.array([len(p) for p in self.perm])
        self.key = np.random.default_rng(seed_order).random(len(self.cluster))

    def indices(self, z):
        cnt = counts_from_w(softmax(z), self.sizes, self.n_total)
        sel = np.concatenate([self.perm[k][:cnt[k]] for k in range(self.K)])
        return sel[np.argsort(self.key[sel], kind="stable")], cnt


# ------------------------------------------------------------------ sep-CMA-ES
class SepCMAES:
    """CMA-ES com covariancia diagonal (minimiza)."""

    def __init__(self, x0, sigma0=1.0, popsize=None, seed=0):
        n = len(x0)
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.lam = popsize or int(4 + 3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        m = self.mueff
        self.cc = (4 + m / n) / (n + 4 + 2 * m / n)
        self.cs = (m + 2) / (n + m + 5)
        fator = (n + 2) / 3.0
        self.c1 = min(1.0, fator * 2 / ((n + 1.3) ** 2 + m))
        self.cmu = min(1 - self.c1, fator * 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m))
        self.damps = 1 + 2 * max(0, np.sqrt((m - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.mean = np.asarray(x0, float).copy()
        self.sigma = float(sigma0)
        self.C = np.ones(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.gen = 0
        self._Y = None

    def ask(self):
        self._Y = self.rng.standard_normal((self.lam, self.n)) * np.sqrt(self.C)
        return self.mean + self.sigma * self._Y

    def tell(self, f):
        f = np.asarray(f, float)
        idx = np.argsort(f, kind="stable")[:self.mu]
        Y = self._Y[idx]
        yw = self.w @ Y
        self.mean = self.mean + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * yw / np.sqrt(self.C)
        self.gen += 1
        hs = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin
              < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (self.pc ** 2 + (1 - hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * (self.w @ (Y ** 2)))
        self.C = np.maximum(self.C, 1e-20)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))


def minimize(fun, x0, budget, sigma0=1.0, seed=0, on_generation=None):
    """fun(x)->(perda, detalhes). Devolve (melhor_x, melhor_perda, historico[(n_aval, melhor_ate_agora)])."""
    es = SepCMAES(x0, sigma0, seed=seed)
    best_x, best_f, n_eval, hist = np.asarray(x0, float).copy(), np.inf, 0, []
    while n_eval < budget:
        X = es.ask()
        fs, dets = [], []
        for x in X:
            f, d = fun(x)
            fs.append(f); dets.append(d)
            n_eval += 1
            if f < best_f:
                best_f, best_x, best_d = f, x.copy(), d
            hist.append((n_eval, best_f))
        es.tell(fs)
        if on_generation:
            on_generation(es.gen, n_eval, best_x, best_f, best_d, float(np.min(fs)), es.sigma)
    return best_x, best_f, hist
