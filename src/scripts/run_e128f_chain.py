"""E128f: busca em cadeia. Rodada = (A) CMA-ES com substituto de pseudobulk (DE/direcao) + (B) CMA-ES com placar completo.

    uv run --no-sync python -m src.scripts.run_e128f_chain --alvos E080,E110,E094,daniel,bahia \
        --warm outputs/population_transformer/E128/real_fit_e_all --tag f_all --rounds 2 --budget-a 20000 --budget-b 500
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

from src.approaches.pseudo_truth import fit
from src.approaches.pseudo_truth.pb_surrogate import PBSurrogate
from src.scripts.run_e128_pseudo_truth_fit import COMPS, OUT, N_TRUTH, rss_mb, tabela
from src.scripts.run_e128_real_fit import ALVOS, REAIS, K_CL
from src.scripts.run_e128f_validate_surrogate import carregar_av, ceilings_de


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alvos", required=True)
    ap.add_argument("--warm", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--budget-a", type=int, default=20000)
    ap.add_argument("--budget-b", type=int, default=500)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-per-cluster", type=int, default=64)
    args = ap.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    wp = Path(args.warm) / "melhor_x.npy"
    if not wp.exists():
        raise SystemExit(f"--warm: {wp} nao existe (busca anterior ainda nao gravou melhor_x.npy)")
    xw = np.load(wp)
    names = args.alvos.split(",")
    # o avaliador pontua sempre os 5 arquivos; a perda usa so os alvos pedidos
    av = carregar_av(names)
    x0 = av.x0()
    nbp = av.n_base_params()
    if len(xw) == len(x0):
        x0 = xw.copy()
    elif len(xw) == nbp:
        x0[:nbp] = xw
    else:
        raise SystemExit(f"--warm: dimensao {len(xw)} != {len(x0)} (completa) nem {nbp} (base); K, base, tau e grupos devem coincidir")
    alvos = {k: ALVOS[k] for k in names}
    sur = PBSurrogate(av, args.n_per_cluster, 0)
    out = OUT / f"real_fit_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log, state = [], {"best_x": x0.copy(), "best_f": np.inf}

    def full(x):
        r, _, _ = av.score(x, exact=False, n_threads=4)
        f = sum((r["preds"][n]["skills"][c] - alvos[n][c]) ** 2 for n in alvos for c in COMPS)
        return f, r

    def consider(x, f):
        if f < state["best_f"]:
            state["best_f"], state["best_x"] = float(f), np.asarray(x).copy()
            np.save(out / "melhor_x.npy", state["best_x"])

    def teto_por_arquivo(r):
        # tetos DE/direcao sao do gabarito (comuns a todos os arquivos)
        return ceilings_de(r)

    x = x0.copy()
    for rd in range(args.rounds):
        tr = time.time()
        f_ini, r_ini = full(x)
        consider(x, f_ini)
        teto = teto_por_arquivo(r_ini)
        x_ini = x.copy()

        def perda_a(z):
            sk = sur.de_dir_skills(sur.pb_truth(z), teto)
            p = sum((sk[n][c] - alvos[n]["de_score" if c == "de_score" else "de_direction"]) ** 2
                    for n in alvos for c in ("de_score", "de_direction"))
            p += args.lam * float(np.sum((z - x_ini) ** 2))
            return p, None

        ta = time.time()
        xa, fa, _ = fit.minimize(perda_a, x_ini, args.budget_a, sigma0=0.3, seed=args.seed + rd)
        ta = time.time() - ta
        f_a, r_a = full(xa)
        consider(xa, f_a)
        print(f"rodada {rd} A: perda_sub {fa:.1f} | completa x_ini {f_ini:.1f} -> xA {f_a:.1f} ({ta:.0f}s)", flush=True)
        tb = time.time()

        def on_gen(gen, n, bx, bf, bd, gmin, sigma):
            consider(bx, bf)
            print(f"rodada {rd} B gen {gen} n {n} melhor {bf:.1f} sigma {sigma:.3f} t {time.time()-t0:.0f}s", flush=True)

        xb, fb, _ = fit.minimize(av, xa, args.budget_b, sigma0=0.15, seed=args.seed + 100 + rd, on_generation=on_gen)
        tb = time.time() - tb
        f_b, r_b = full(xb)
        consider(xb, f_b)
        log.append({"rodada": rd, "perda_ini": f_ini, "perda_sub_A": fa, "perda_completa_xA": f_a, "perda_B_busca": fb,
                    "perda_completa_xB": f_b, "teto_de_dir": list(teto), "t_A_s": ta, "t_B_s": tb,
                    "t_rodada_s": time.time() - tr, "melhor_global": state["best_f"]})
        (out / "log.json").write_text(json.dumps(log, indent=1, default=float))
        print(f"rodada {rd}: B {fb:.1f} completa xB {f_b:.1f} melhor_global {state['best_f']:.1f}", flush=True)
        x = state["best_x"].copy()

    bx = state["best_x"]
    r, idx, cnt = av.score(bx, exact=True, n_threads=None)
    perda_exata = sum((r["preds"][n]["skills"][c] - alvos[n][c]) ** 2 for n in alvos for c in COMPS)

    def coef(v):
        return dict(zip(av.base, map(float, v[av.K:av.K + av.nb])))

    cg = av.coef_grupo(bx)
    res = {"config": vars(args) | {"K": K_CL, "n_truth": N_TRUTH, "base": av.base, "base_tipo": "real"},
           "perda_busca": state["best_f"], "perda_exata": perda_exata, "perdas_por_rodada": log,
           "tabela_exata": tabela(r, {**ALVOS}), "composicao": {s: int((av.fonte_real[idx] == s).sum()) for s in REAIS},
           "a": coef(bx), "tau": float(av.tau_de(bx[av.K + av.nb])), "G": av.G, "group_nb": av.gnb, "warm": args.warm,
           "coef_grupo": {str(g): dict(zip(av.base[:av.gnb], map(float, cg[g]))) for g in range(av.G)},
           "ancoras": r["anchors"]["usadas"], "info": r["info"], "pico_rss_mb": rss_mb(), "segundos": time.time() - t0,
           "tempos": [{"rodada": d["rodada"], "A": d["t_A_s"], "B": d["t_B_s"]} for d in log]}
    (out / "resultado.json").write_text(json.dumps(res, indent=1, default=float))
    np.save(out / "melhor_idx.npy", av.real_idx[idx])
    np.save(out / "melhor_x.npy", bx)
    print(json.dumps({k: res[k] for k in ("perda_busca", "perda_exata", "composicao", "tau")}, indent=1))
    for n, d in res["tabela_exata"].items():
        print(n, " ".join(f"{c}:{d[c]['alvo']}/{d[c]['obtido']:.1f}" for c in COMPS), f"total {d['total_obtido']:.2f}")


if __name__ == "__main__":
    main()
