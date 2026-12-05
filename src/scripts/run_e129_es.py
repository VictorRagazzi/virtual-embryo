"""E129 (fase 1): Evolution Strategies (ES) no Transformer do checkpoint seed 53, recompensa = nota T1 no hold-out.

Parâmetros perturbados: só o Transformer (81.633); encoder, decoder ridge e K-means fixos.
Coordenadas relativas: θ = θ0 + s ⊙ u, s = RMS de cada tensor em θ0 (piso 1e-3).
Iteração t (como em Qiu et al. 2025, com pares antitéticos e postos centrados):
    ε_p ~ N(0, I), p = 1..P; avalia u ± σ ε_p (N = 2P cópias), todas com a mesma seed de geração (seed_base + t);
    R = média das notas nos folds 1 e 2 do hold-out do E072; z = postos centrados reescalados para dp 1;
    u ← u + α · (1/N) Σ_i z_i ε_i, com α = alpha_mult · σ.
Relatório por iteração (centro u): recompensa na seed da iteração; fold 0 e LB com seed fixa 42 (só relatório).
Ao fim de cada σ: avaliação final do centro (e do original) com seeds 42/43/44 nos folds 1+2, fold 0 e LB.
A seleção (de σ e de iteração) usa só os folds 1+2; fold 0 e LB ficam reservados.

    systemd-run --user --scope -q -p MemoryMax=20G uv run --no-sync python -m src.scripts.run_e129_es \
        --arm A --sigmas 0.003 0.01 0.03 --iters 15 --output-dir outputs/population_transformer/E129/pilot_A
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from common import core_metrics as cm
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.approaches.pseudo_truth import fast_score as fs
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
from src.scripts.run_e129_es_cost import CKPT, Board
from src.scripts.score_local import N_E95, N_E105, _ler_linhas, _subamostra


def board_indices():
    """LB T1:val e os 3 folds do hold-out do E072 (mesma receita de holdout_score.py)."""
    sub = _subamostra(N_E105)
    lb = sub[cm.split_half(len(sub), 0)[0]]
    rest = np.setdiff1d(np.arange(N_E105), lb)
    folds = [np.sort(f[:3000]) for f in np.array_split(np.random.default_rng(0).permutation(rest), 4)[:3]]
    return {"lb": lb, "f0": folds[0], "f1": folds[1], "f2": folds[2]}


def centered_ranks(r):
    ranks = np.empty(len(r)); ranks[np.argsort(r)] = np.arange(len(r))
    z = ranks / (len(r) - 1) - 0.5
    return z / z.std()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["A", "B", "T"], required=True,
                   help="T = validação temporal: recompensa em E8.5→E9.5 (1 passo γ3), teste em E9.5→E10.5 (braço A)")
    p.add_argument("--sigmas", type=float, nargs="+", required=True)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--pairs", type=int, default=15)
    p.add_argument("--alpha-mult", type=float, default=0.5)
    p.add_argument("--method", choices=["es", "hill"], default="es",
                   help="hill = controle (1+λ): 2·pairs candidatos u+σε; move para o melhor se superar o centro na mesma seed")
    p.add_argument("--seed", type=int, default=42, help="seed do pipeline e da geração de relatório")
    p.add_argument("--gen-seed-base", type=int, default=1000, help="seed de geração da iteração t = base + t")
    p.add_argument("--noise-seed", type=int, default=7, help="seed do ruído ε")
    p.add_argument("--final-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = vars(args) | {"checkpoint": str(CKPT), "device": str(device), "reward": "mean(f1, f2)",
                        "arm_desc": {"A": "1 passo E9.5→E10.5 γ3, pool 5000",
                                     "B": "2 passos E8.5→E9.5→E10.5 γ2/2, pools 16667/5000",
                                     "T": "recompensa E8.5→E9.5 γ3 (pool 16667) em folds r1/r2 do E9.5, ref E8.5 10%, "
                                          "âncoras medidas; teste E9.5→E10.5 γ3 (f0/f1/f2/LB)"}[args.arm]}
    (args.output_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)

    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), CKPT, args.seed, device)
    if args.arm in ("A", "T"):
        pool = read_partition(Path("data/E95.h5ad"), (5000, 1, 1), args.seed + 1000)[0][0][0]
        sup = group_support_of(e95[0][0], lab95, 32)
    if args.arm in ("B", "T"):
        pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), args.seed + 1000)[0][0][0]
        sup85 = group_support_of(e85[0][0], lab85, 32)
    if args.arm == "B":
        pool, sup = pool85, sup85
    del e85, e95
    rc = fs.RefCache(_ler_linhas("data/E95.h5ad", _subamostra(N_E95)))
    boards = {k: Board(_ler_linhas("data/E105.h5ad", idx), rc) for k, idx in board_indices().items()}
    if args.arm == "T":
        import h5py
        with h5py.File("data/E85.h5ad", "r") as f: n85 = int(f["X"].attrs["shape"][0])
        rc85 = fs.RefCache(_ler_linhas("data/E85.h5ad", _subamostra(n85)))
        perm = np.array_split(np.random.default_rng(0).permutation(N_E95), 4)
        ceil_X = _ler_linhas("data/E95.h5ad", np.sort(perm[2][:1500]))
        for k, part in (("r1", perm[0]), ("r2", perm[1])):
            b = Board(_ler_linhas("data/E95.h5ad", np.sort(part[:3000])), rc85)
            floor = fs.round_like_server(b.ctx.metrics(rc85.as_pred()))
            ceil = fs.round_like_server(b.ctx.metrics(fs.PredCache.from_array(ceil_X)))
            b.anchors = {m: ((0.0 if m in ("de_score", "de_direction") else floor[m]), ceil[m]) for m in fs.PESOS}
            boards[k] = b
        del ceil_X
    log("pipeline, pool e quadros prontos")

    def step(src, s, n, gamma, seed):
        return rollout_step(model, encoder, normalize, clusterer, src, s, n, seed, gamma, 0.0, 32, device)[0]

    def generate(seed, reward_gen=False):
        if args.arm == "T" and reward_gen:
            return step(pool85, sup85, 1500, 3.0, seed)
        if args.arm in ("A", "T"):
            return step(pool, sup, 1500, 3.0, seed)
        mid = step(pool, sup, 5000, 2.0, seed)
        sup_mid = group_support_of(mid, clusterer.predict(encoder.transform(normalize(mid))), 32)
        return step(mid, sup_mid, 1500, 2.0, seed)

    params = list(model.parameters())
    theta0 = parameters_to_vector(params).detach().clone()
    scale = torch.cat([q.detach().pow(2).mean().sqrt().clamp_min(1e-3).expand(q.numel()) for q in params])
    D = theta0.numel()

    def evaluate(u, seed, keys):
        vector_to_parameters(theta0 + scale * u, params)
        out = {}
        rk = [k for k in keys if k in ("r1", "r2")]; tk = [k for k in keys if k not in ("r1", "r2")]
        if rk:
            X = generate(seed, reward_gen=True); out |= {k: boards[k].score(X) for k in rk}
        if tk:
            X = generate(seed); out |= {k: boards[k].score(X) for k in tk}
        return out

    RK = ["r1", "r2"] if args.arm == "T" else ["f1", "f2"]

    def reward(sc):
        return 0.5 * (sc[RK[0]]["total"] + sc[RK[1]]["total"])

    def final_eval(u):
        out = {}
        for s in args.final_seeds:
            sc = evaluate(u, s, sorted(set(RK + ["f1", "f2", "f0", "lb"])))
            out[s] = {"reward": reward(sc), **{k: sc[k]["total"] for k in ("f0", "f1", "f2", "lb")},
                      "skills_lb": sc["lb"]["skills"]}
        agg = {m: float(np.mean([v[m] for v in out.values()])) for m in ("reward", "f0", "f1", "f2", "lb")}
        return {"per_seed": out, "mean": agg}

    summary = {"D": D}
    zero = torch.zeros(D, device=device)
    summary["original_final"] = final_eval(zero); log(f"original {summary['original_final']['mean']}")
    for sigma in args.sigmas:
        name = f"{args.method}_sigma{sigma:g}"; odir = args.output_dir / name; odir.mkdir(exist_ok=True)
        gen = torch.Generator(device=device).manual_seed(args.noise_seed)
        u = zero.clone(); hist = []; alpha = args.alpha_mult * sigma
        for t in range(args.iters + 1):
            gseed = args.gen_seed_base + t
            np.save(odir / f"u_iter{t:03d}.npy", u.cpu().numpy())  # centro avaliado na iteração t
            c_seed = evaluate(u, gseed, RK)
            c_rep = evaluate(u, args.seed, ["f0", "lb"])
            rec = {"iter": t, "reward_center_iterseed": reward(c_seed), "f0_s42": c_rep["f0"]["total"],
                   "lb_s42": c_rep["lb"]["total"], "u_norm_rms": float(u.pow(2).mean().sqrt())}
            if t < args.iters:
                if args.method == "hill":
                    eps = torch.randn(2 * args.pairs, D, device=device, generator=gen)
                    R = np.array([reward(evaluate(u + sigma * e, gseed, RK)) for e in eps])
                    best = int(R.argmax()); moved = bool(R[best] > rec["reward_center_iterseed"])
                    if moved: u = u + sigma * eps[best]
                    rec |= {"pop_reward_mean": float(R.mean()), "pop_reward_max": float(R.max()),
                            "pop_reward_sd": float(R.std()), "moved": moved}
                    hist.append(rec); log(f"{name} {json.dumps({k: round(v, 3) for k, v in rec.items()})}")
                    (odir / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
                    continue
                eps = torch.randn(args.pairs, D, device=device, generator=gen)
                R = []
                for e in eps:
                    for sign in (1.0, -1.0):
                        R.append(reward(evaluate(u + sign * sigma * e, gseed, RK)))
                R = np.array(R); z = torch.tensor(centered_ranks(R), device=device, dtype=torch.float32)
                g = ((z[0::2] - z[1::2])[:, None] * eps).sum(0) / len(R)
                u = u + alpha * g
                rec |= {"pop_reward_mean": float(R.mean()), "pop_reward_max": float(R.max()),
                        "pop_reward_sd": float(R.std()), "gain_vs_center": float(R.mean() - rec["reward_center_iterseed"])}
            hist.append(rec); log(f"{name} {json.dumps({k: round(v, 3) for k, v in rec.items()})}")
            (odir / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
        fin = final_eval(u); summary[name] = {"final": fin, "history_last": hist[-1]}
        log(f"{name} final {fin['mean']} (original {summary['original_final']['mean']})")
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    vector_to_parameters(theta0, params)
    log("fim")


if __name__ == "__main__":
    main()
