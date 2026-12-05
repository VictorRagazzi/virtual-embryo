"""E128f: valida o substituto de pseudobulk contra o placar completo (exact_de=False), 30 x = warm + N(0, 0.3^2)."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

from src.approaches.pseudo_truth.pb_surrogate import PBSurrogate
from src.scripts.run_e128_real_fit import ALVOS, AvaliadorReal
from src.scripts.run_e128_pseudo_truth_fit import OUT, carregar_pool

NOMES = ["E080", "E110", "E094", "daniel", "bahia"]


def carregar_av(alvos=NOMES):
    M, fonte, _ = carregar_pool()
    emb = np.load(OUT / "pool" / "emb.npy")
    av = AvaliadorReal(M, fonte, emb, {k: ALVOS[k] for k in alvos}, base=alvos, seed=0, basis="real", n_pc=30,
                       use_tau=True, group_delta=5, group_nb=8)
    return av


def ceilings_de(r):
    u = r["anchors"]["usadas"]
    return (u["de_score"][1], u["de_direction"][1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", default=str(OUT / "real_fit_d_all"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--npc", default="64,128,256")
    ap.add_argument("--mae-max", type=float, default=1.5)
    a = ap.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    av = carregar_av()
    x0 = av.x0()
    xw = np.load(Path(a.warm) / "melhor_x.npy")
    x0[:len(xw)] = xw
    rng = np.random.default_rng(0)
    xs = [x0 + rng.normal(0, 0.3, len(x0)) for _ in range(a.n)]
    exatos, tetos, t_ex = [], [], []
    for x in xs:
        t = time.time()
        r, _, _ = av.score(x, exact=False, n_threads=4)
        t_ex.append(time.time() - t)
        exatos.append({n: {c: r["preds"][n]["skills"][c] for c in ("de_score", "de_direction")} for n in r["preds"]})
        tetos.append(ceilings_de(r))
    res = {"n": a.n, "seed": 0, "sigma": 0.3, "warm": a.warm, "t_aval_completa_s": float(np.mean(t_ex)), "por_n_per_cluster": {}}
    for npc in [int(v) for v in a.npc.split(",")]:
        t = time.time()
        sur = PBSurrogate(av, npc, 0)
        t_init = time.time() - t
        ts, comp = [], {}
        for x, ex, tt in zip(xs, exatos, tetos):
            t = time.time()
            P = sur.pb_truth(x)
            sk = sur.de_dir_skills(P, tt)
            ts.append(time.time() - t)
            for n in ex:
                for c in ex[n]:
                    comp.setdefault(f"{n}/{c}", ([], []))
                    comp[f"{n}/{c}"][0].append(ex[n][c]); comp[f"{n}/{c}"][1].append(sk[n][c])
        met = {}
        for k, (e, s) in comp.items():
            e, s = np.array(e), np.array(s)
            met[k] = {"mae": float(np.abs(e - s).mean()), "corr": float(np.corrcoef(e, s)[0, 1]) if e.std() > 0 and s.std() > 0 else None,
                      "std_exato": float(e.std())}
        mae_glob = float(np.mean([m["mae"] for m in met.values()]))
        res["por_n_per_cluster"][npc] = {"mae_medio": mae_glob, "mae_max": max(m["mae"] for m in met.values()),
                                         "t_por_aval_s": float(np.mean(ts)), "t_init_s": t_init, "componentes": met}
        print(npc, "MAE medio", round(mae_glob, 3), "max", round(res["por_n_per_cluster"][npc]["mae_max"], 3),
              "t/aval", round(float(np.mean(ts)), 3), flush=True)
        if mae_glob <= a.mae_max:
            break
    (OUT / "f_surrogate_validation.json").write_text(json.dumps(res, indent=1))
    for npc, d in res["por_n_per_cluster"].items():
        for k, m in d["componentes"].items():
            print(npc, k, {q: (round(v, 3) if v is not None else None) for q, v in m.items()})


if __name__ == "__main__":
    main()
