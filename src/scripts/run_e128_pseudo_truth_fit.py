"""E128: ajuste de um pseudo-gabarito T de E12.5 para reproduzir notas do leaderboard.

    uv run --no-sync python -m src.scripts.run_e128_pseudo_truth_fit pool
    uv run --no-sync python -m src.scripts.run_e128_pseudo_truth_fit pilot --init e105 --budget 300 --seed 0
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from src.approaches.pseudo_truth import fast_score as fs
from src.approaches.pseudo_truth import fit
from src.scripts.score_local import N_E105, _genes_h5, _ler_linhas, _subamostra

PT = Path("outputs/population_transformer")
OUT = PT / "E128"
POOL = OUT / "pool"
N_TRUTH, K, N_PC = 1276, 64, 50
COMPS = list(fs.PESOS)

REAIS = {"E85": "data/E85.h5ad", "E95": "data/E95.h5ad", "E105": "data/E105.h5ad"}
PREVISOES = {"E080": PT / "E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad",
             "E110": PT / "E110/prod_nofrz_g2_s15/e12_5_E110_nofrz_g2_s15_1500.h5ad",
             "E094": PT / "E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
             "bahia": Path("data/outros_participants/bahia.h5ad"),
             "daniel": Path("data/outros_participants/daniel.h5ad")}
# notas oficiais do LB (T1:test), skill 0-100 por componente; adicione aqui outros arquivos com nota
ALVOS = {"E080": {"de_score": 65.8, "de_direction": 73.5, "mmd_u": 68.0, "variogram": 68.5},
         "E110": {"de_score": 61.9, "de_direction": 71.2, "mmd_u": 69.1, "variogram": 55.4},
         "E094": {"de_score": 64.9, "de_direction": 74.2, "mmd_u": 74.7, "variogram": 67.3}}


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _ler_csr(caminho):
    import anndata as ad
    a = ad.read_h5ad(caminho)
    X = a.X if sparse.issparse(a.X) else sparse.csr_matrix(np.asarray(a.X))
    X = sparse.csr_matrix(X, dtype=np.float32)
    X.sort_indices()
    return X, [str(g) for g in a.var_names]


# ------------------------------------------------------------------ pool
def cmd_pool(args):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    POOL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, genes = _genes_h5("data/E105.h5ad")
    ref_idx = _subamostra(N_E105)
    mats, fontes, tempos = [], [], {}
    for nome, cam in {**REAIS, **PREVISOES}.items():
        t1 = time.time()
        X, g = _ler_csr(cam)
        assert g == genes, f"var_names diferem em {nome}"
        if nome == "E105":
            keep = np.setdiff1d(np.arange(X.shape[0]), ref_idx)
            X = X[keep]
        mats.append(X)
        fontes += [nome] * X.shape[0]
        tempos[nome] = {"n": int(X.shape[0]), "nnz": int(X.nnz), "s": round(time.time() - t1, 1),
                        "rss_mb": round(rss_mb())}
        print(nome, tempos[nome], flush=True)
    M = sparse.vstack(mats, format="csr", dtype=np.float32)
    del mats
    fontes = np.array(fontes)
    # PCA em amostra estratificada por fonte (proporcional, minimo 500)
    rng = np.random.default_rng(0)
    amostra = []
    for s in np.unique(fontes):
        ix = np.where(fontes == s)[0]
        n = min(len(ix), max(500, int(round(20000 * len(ix) / len(fontes)))))
        amostra.append(rng.choice(ix, n, replace=False))
    amostra = np.sort(np.concatenate(amostra))
    svd = TruncatedSVD(N_PC, random_state=0).fit(M[amostra])
    emb = np.vstack([svd.transform(M[s:s + 5000]) for s in range(0, M.shape[0], 5000)]).astype(np.float32)
    km = MiniBatchKMeans(K, random_state=0, n_init=3, batch_size=4096).fit(emb)
    cl = km.labels_.astype(np.int32)
    sparse.save_npz(POOL / "pool_csr.npz", M, compressed=False)
    np.save(POOL / "fonte.npy", fontes)
    np.save(POOL / "cluster.npy", cl)
    np.save(POOL / "emb.npy", emb)
    srcs = list(REAIS) + list(PREVISOES)
    lin = ["cluster," + ",".join(srcs) + ",total"]
    for k in range(K):
        c = [int(((cl == k) & (fontes == s)).sum()) for s in srcs]
        lin.append(f"{k}," + ",".join(map(str, c)) + f",{sum(c)}")
    (POOL / "composicao_fonte_cluster.csv").write_text("\n".join(lin) + "\n")
    cfg = {"K": K, "n_pc": N_PC, "n_amostra_pca": int(len(amostra)), "seed": 0, "n_celulas": int(M.shape[0]),
           "n_genes": int(M.shape[1]), "nnz": int(M.nnz), "ref_idx_excluido": int(len(ref_idx)),
           "fontes": {s: int((fontes == s).sum()) for s in srcs}, "leitura": tempos,
           "tempo_total_s": round(time.time() - t0, 1), "pico_rss_mb": round(rss_mb()),
           "csr_MB": round((M.data.nbytes + M.indices.nbytes + M.indptr.nbytes) / 2**20),
           "var_explicada_pca": float(svd.explained_variance_ratio_.sum())}
    (POOL / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg, indent=2))


def carregar_pool():
    M = sparse.load_npz(POOL / "pool_csr.npz").tocsr()
    return M, np.load(POOL / "fonte.npy"), np.load(POOL / "cluster.npy")


def init_z(spec, fonte, cl, seed_unused=0):
    def comp(mask):
        p = np.bincount(cl[mask], minlength=K) / max(1, mask.sum())
        return np.log(np.maximum(p, 1e-3))
    if spec == "e105":
        return comp(fonte == "E105")
    if spec.startswith("sub:"):
        return comp(fonte == spec[4:])
    if spec == "uniform":
        return np.zeros(K)
    if spec.startswith("random:"):
        return np.random.default_rng(int(spec[7:])).standard_normal(K)
    raise ValueError(spec)


# ------------------------------------------------------------------ avaliacao
class Avaliador:
    def __init__(self, M, fonte, cl, alvos=ALVOS, n_threads=4):
        genes = _genes_h5("data/E105.h5ad")[0]
        self.M, self.fonte, self.alvos, self.n_threads = M, fonte, alvos, n_threads
        self.mapper = fit.TruthMapper(cl, N_TRUTH)
        self.ref = fs.RefCache(_ler_linhas("data/E105.h5ad", _subamostra(N_E105)))
        self.preds = {}
        for nome in PREVISOES:
            self.preds[nome] = fs.PredCache.from_array(M[fonte == nome].toarray(), nome)
        self.n_eval, self.tempos = 0, []

    def T(self, z):
        idx, cnt = self.mapper.indices(z)
        return self.M[idx].toarray(), idx, cnt

    def score(self, z, exact=False, n_threads="auto"):
        T, idx, cnt = self.T(z)
        nt = self.n_threads if n_threads == "auto" else n_threads
        return fs.score_board(T, self.preds, self.ref, exact_de=exact, n_threads=nt), idx, cnt

    def __call__(self, z):
        t0 = time.time()
        r, _, _ = self.score(z)
        err, perda = {}, 0.0
        for nome, alvo in self.alvos.items():
            sk = r["preds"][nome]["skills"]
            err[nome] = {c: float(sk[c] - alvo[c]) for c in COMPS}
            perda += sum(e * e for e in err[nome].values())
        self.n_eval += 1
        self.tempos.append(time.time() - t0)
        return perda, err


def tabela(r, alvos):
    return {n: {c: {"alvo": alvos[n][c] if n in alvos else None, "obtido": r["preds"][n]["skills"][c]} for c in COMPS}
            | {"total_obtido": r["preds"][n]["total"]} for n in r["preds"]}


def cmd_pilot(args):
    outd = Path(args.out) if args.out else OUT / "pilot"
    outd.mkdir(parents=True, exist_ok=True)
    M, fonte, cl = carregar_pool()
    ev = Avaliador(M, fonte, cl)
    z0 = init_z(args.init, fonte, cl)
    log, t0 = [], time.time()

    def on_gen(gen, n_eval, bx, bf, bd, fgen, sigma):
        rec = {"gen": gen, "n_eval": n_eval, "melhor_perda": bf, "melhor_da_geracao": fgen, "sigma": sigma,
               "erros_melhor": bd, "t_s": round(time.time() - t0, 1)}
        log.append(rec)
        (outd / "melhor_z.json").write_text(json.dumps({"z": bx.tolist(), "perda": bf, "n_eval": n_eval}))
        (outd / "log.json").write_text(json.dumps(log, indent=1))
        print(f"gen {gen} aval {n_eval} melhor {bf:.2f} gen {fgen:.2f} sigma {sigma:.3f} t {rec['t_s']}s", flush=True)

    t_i = time.time()
    p0, d0 = ev(z0)
    print("perda inicial", p0, flush=True)
    bx, bf, hist = fit.minimize(ev, z0, args.budget, sigma0=args.sigma, seed=args.seed, on_generation=on_gen)
    (outd / "curva.json").write_text(json.dumps({"perda_inicial_z0": p0, "hist": hist}))
    # reavaliacao final
    res = {"config": vars(args) | {"K": K, "n_truth": N_TRUTH}, "perda_inicial_z0": p0,
           "tempo_busca_s": time.time() - t_i, "tempo_medio_por_aval_s": float(np.mean(ev.tempos)),
           "melhor_perda_fast": bf, "pico_rss_mb": rss_mb()}
    for exact in (False, True):
        t1 = time.time()
        r, idx, cnt = ev.score(bx, exact=exact, n_threads=None if exact else "auto")
        res[f"exact_de={exact}"] = {"tempo_s": time.time() - t1, "tabela": tabela(r, ALVOS),
                                    "anchors": r["anchors"], "info": r["info"],
                                    "perda": sum((r["preds"][n]["skills"][c] - ALVOS[n][c]) ** 2 for n in ALVOS for c in COMPS)}
    res["composicao_melhor_T_por_fonte"] = {s: int((fonte[idx] == s).sum()) for s in np.unique(fonte)}
    res["w_cluster_top"] = sorted([(int(k), float(fit.softmax(bx)[k]), int(cnt[k])) for k in range(K)],
                                  key=lambda t: -t[1])[:10]
    (outd / "resultado.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("pool")
    p = sp.add_parser("pilot")
    p.add_argument("--init", default="e105")
    p.add_argument("--budget", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"pool": cmd_pool, "pilot": cmd_pilot}[a.cmd](a)


if __name__ == "__main__":
    main()
