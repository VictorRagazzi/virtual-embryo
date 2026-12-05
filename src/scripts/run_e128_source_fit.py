"""E128 (etapa 2b): ajuste do pseudo-gabarito só pelos pesos das 8 fontes do reservatório.

O piloto por cluster (K=64, início no perfil E10.5) ficou longe dos alvos (perda 1.852). O teste à mão mostrou que a
região viável fica entre "só células do bahia" (perda 1.228) e "mistura das 5 previsões" (perda 2.287). Aqui
z ∈ R^8 (uma logit por fonte), T = 1.276 células sorteadas por fonte com permutação fixa (números aleatórios
comuns, mesmo `TruthMapper` do piloto com rótulo = fonte). sep-CMA-ES, perda = soma dos quadrados dos erros de
skill nos alvos. `--alvos` permite deixar uma submissão de fora (validação leave-one-out).

    uv run --no-sync python -m src.scripts.run_e128_source_fit --budget 200 --seed 0 --tag all
    uv run --no-sync python -m src.scripts.run_e128_source_fit --alvos E080,E094 --tag loo_E110
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.approaches.pseudo_truth import fit
from src.scripts.run_e128_pseudo_truth_fit import ALVOS, COMPS, N_TRUTH, OUT, Avaliador, carregar_pool, tabela

FONTES = ["E85", "E95", "E105", "E080", "E110", "E094", "bahia", "daniel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma0", type=float, default=1.0)
    ap.add_argument("--alvos", default=",".join(ALVOS))
    ap.add_argument("--init", default="preds", help="preds (só previsões) ou uniform")
    ap.add_argument("--tag", default="all")
    args = ap.parse_args()

    M, fonte, cl = carregar_pool()
    lab = np.array([FONTES.index(f) for f in fonte])
    alvos = {k: ALVOS[k] for k in args.alvos.split(",")}
    av = Avaliador(M, fonte, cl, alvos=alvos)
    av.mapper = fit.TruthMapper(lab, N_TRUTH)
    z0 = np.zeros(len(FONTES))
    if args.init == "preds":
        z0[:3] = -3.0  # começa com pouco peso nas fontes reais
    out = OUT / f"source_fit_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def on_gen(gen, n, bx, bf, bd, gmin, sigma):
        w = fit.softmax(bx)
        log.append({"gen": gen, "n_eval": n, "melhor": bf, "min_geracao": gmin, "sigma": sigma,
                    "w": dict(zip(FONTES, map(float, w))), "erros": bd})
        print(f"gen {gen} n {n} melhor {bf:.1f} min_ger {gmin:.1f} sigma {sigma:.3f} w "
              + " ".join(f"{f}:{v:.2f}" for f, v in zip(FONTES, w)), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))

    t0 = time.time()
    bx, bf, hist = fit.minimize(av, z0, args.budget, sigma0=args.sigma0, seed=args.seed, on_generation=on_gen)
    r, idx, _ = av.score(bx, exact=True, n_threads=None)
    perda_exata = sum((r["preds"][n]["skills"][c] - alvos[n][c]) ** 2 for n in alvos for c in COMPS)
    comp = {f: int((fonte[idx] == f).sum()) for f in FONTES}
    res = {"config": vars(args) | {"fontes": FONTES, "n_truth": N_TRUTH, "z0": z0.tolist()},
           "melhor_z": bx.tolist(), "melhor_w": dict(zip(FONTES, map(float, fit.softmax(bx)))),
           "perda_busca": bf, "perda_exata": perda_exata, "composicao": comp,
           "tabela_exata": tabela(r, ALVOS), "ancoras": r["anchors"]["usadas"], "info": r["info"],
           "segundos": time.time() - t0}
    (out / "resultado.json").write_text(json.dumps(res, indent=1, default=float))
    np.save(out / "melhor_idx.npy", idx)
    print(json.dumps({k: res[k] for k in ("perda_busca", "perda_exata", "composicao")}, indent=1))
    for n, d in res["tabela_exata"].items():
        print(n, " ".join(f"{c}:{d[c]['alvo']}/{d[c]['obtido']:.1f}" for c in COMPS), f"total {d['total_obtido']:.2f}")


if __name__ == "__main__":
    main()
