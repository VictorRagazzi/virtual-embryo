"""E129 (fase 0): custo de uma avaliação para Evolution Strategies (ES) na previsão do E10.5.

Só inferência, sem perturbar pesos. Mede, com o checkpoint seed 53 (E069 ae_p48_h256_e200_s53):
  * tempo de montagem (encoder/K-means/checkpoint, leitura dos pools e dos gabaritos);
  * tempo de geração: braço A = 1 passo E9.5 real → E10.5 (γ3, receita do 64,94);
    braço B = 2 passos E8.5 real → E9.5 previsto → E10.5 previsto (γ 2/2, melhor do E076);
  * tempo de pontuação com o placar rápido do E128 (TruthCtx construído uma vez) no quadro LB T1:val e
    no fold 0 do hold-out do E072 (âncoras oficiais);
  * sanidade: placar rápido deve reproduzir 64,94 (A) e 59,25 (B) no LB;
  * determinismo (mesma seed duas vezes) e ruído de sorteio (seeds de geração 42, 43, 44);
  * nº de parâmetros perturbáveis (Transformer; decoder ridge do encoder).

    systemd-run --user --scope -q -p MemoryMax=20G \
      uv run --no-sync python -m src.scripts.run_e129_es_cost --output-dir outputs/population_transformer/E129/cost
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from common import core_metrics as cm

from src.approaches.pseudo_truth import fast_score as fs
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
from src.scripts.score_e105_local import ANCHORS
from src.scripts.score_local import N_E95, N_E105, _ler_linhas, _subamostra

CKPT = Path("outputs/population_transformer/E069/train/ae_p48_h256_e200_s53/small_checkpoint.pt")
OFFICIAL = {k: (f, c) for k, (f, c, _) in ANCHORS.items()}


def lb_and_holdout_truths():
    """Gabarito do LB T1:val (1.249 células) e fold 0 do hold-out do E072 (≤3.000 células fora do LB)."""
    sub = _subamostra(N_E105)
    lb = sub[cm.split_half(len(sub), 0)[0]]
    rest = np.setdiff1d(np.arange(N_E105), lb)
    fold0 = np.sort(np.array_split(np.random.default_rng(0).permutation(rest), 4)[0][:3000])
    return lb, fold0


class Board:
    """Gabarito fixo + âncoras oficiais; avalia previsões em memória."""

    def __init__(self, truth, ref: fs.RefCache):
        self.ctx = fs.TruthCtx(truth, ref, exact_de=True)
        self.anchors = OFFICIAL  # E129 braço T: substituído por âncoras medidas no quadro do E9.5

    def score(self, X):
        pc = fs.PredCache.from_array(X)
        br = fs.round_like_server(self.ctx.metrics(pc))
        sk = fs._skills(br, self.anchors)
        return {"total": float(sum(fs.PESOS[k] * sk[k] for k in fs.PESOS)), "skills": sk, "raw": br}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise-seeds", type=int, nargs="+", default=[43, 44])
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (args.output_dir / "config.json").write_text(json.dumps(vars(args) | {"checkpoint": str(CKPT), "device": str(device),
                                                                           "arm_A": "1 passo E9.5→E10.5 γ3, pool 5000",
                                                                           "arm_B": "2 passos E8.5→E9.5→E10.5 γ2/2, pools 16667/5000"},
                                                          indent=2, default=str) + "\n")
    rep = {"timings_s": {}}; T = rep["timings_s"]
    t0 = time.time()
    genes, e85, e95, lab85, lab95, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), CKPT, args.seed, device)
    T["build_pipeline"] = time.time() - t0
    rep["params"] = {"transformer": int(sum(q.numel() for q in model.parameters())),
                     "decoder_ridge": int(encoder.decoder_.size)}

    t0 = time.time()
    pool95 = read_partition(Path("data/E95.h5ad"), (5000, 1, 1), args.seed + 1000)[0][0][0]
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), args.seed + 1000)[0][0][0]
    sup95, sup85 = group_support_of(e95[0][0], lab95, 32), group_support_of(e85[0][0], lab85, 32)
    T["read_pools"] = time.time() - t0

    t0 = time.time()
    rc = fs.RefCache(_ler_linhas("data/E95.h5ad", _subamostra(N_E95)))
    lb_idx, f0_idx = lb_and_holdout_truths()
    boards = {"lb": Board(_ler_linhas("data/E105.h5ad", lb_idx), rc),
              "holdout_f0": Board(_ler_linhas("data/E105.h5ad", f0_idx), rc)}
    T["build_boards"] = time.time() - t0

    def step(src, sup, n, gamma, seed):
        return rollout_step(model, encoder, normalize, clusterer, src, sup, n, seed, gamma, 0.0, 32, device)[0]

    def arm_A(seed):
        return step(pool95, sup95, 1500, 3.0, seed)

    def arm_B(seed):
        mid = step(pool85, sup85, 5000, 2.0, seed)
        sup_mid = group_support_of(mid, clusterer.predict(encoder.transform(normalize(mid))), 32)
        return step(mid, sup_mid, 1500, 2.0, seed)

    # tempo do forward isolado do Transformer
    ids = torch.arange(32, device=device)[None]
    from src.scripts.run_e029_grouped_official import group_state
    feats = group_state(encoder.transform(normalize(pool95)), clusterer)[1]
    xt = torch.tensor(feats[None], device=device)
    with torch.no_grad():
        model(xt, ids)
        if device.type == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20): model(xt, ids)
        if device.type == "cuda": torch.cuda.synchronize()
    T["transformer_forward"] = (time.time() - t0) / 20

    rep["arms"] = {}
    for name, fn in (("A_1step_g3", arm_A), ("B_2step_g2g2", arm_B)):
        runs = {}
        for seed in [args.seed, args.seed] + args.noise_seeds:
            t0 = time.time(); X = fn(seed); tg = time.time() - t0
            res = {"gen_s": tg, "sha_like": float(np.asarray(X, np.float64).sum())}
            for bname, b in boards.items():
                t0 = time.time(); res[bname] = b.score(X); res[f"score_{bname}_s"] = time.time() - t0
            key = f"seed{seed}" if f"seed{seed}" not in runs else f"seed{seed}_repeat"
            runs[key] = res
            print(name, key, {k: (round(v, 2) if isinstance(v, float) else round(v["total"], 3)) for k, v in res.items()},
                  flush=True)
        r0, r1 = runs[f"seed{args.seed}"], runs[f"seed{args.seed}_repeat"]
        totals = {b: [runs[k][b]["total"] for k in runs if not k.endswith("_repeat")] for b in boards}
        rep["arms"][name] = {"runs": runs,
                             "deterministic": r0["sha_like"] == r1["sha_like"] and r0["lb"]["total"] == r1["lb"]["total"],
                             "noise_sd": {b: float(np.std(v, ddof=1)) for b, v in totals.items()},
                             "eval_s_mean": float(np.mean([r["gen_s"] + r["score_lb_s"] for r in runs.values()]))}
    rep["sanity"] = {"A_lb_expected": 64.94, "A_lb": rep["arms"]["A_1step_g3"]["runs"][f"seed{args.seed}"]["lb"]["total"],
                     "B_lb_expected": 59.25, "B_lb": rep["arms"]["B_2step_g2g2"]["runs"][f"seed{args.seed}"]["lb"]["total"]}
    (args.output_dir / "report.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print(json.dumps({"timings": T, "params": rep["params"], "sanity": rep["sanity"],
                      "per_arm": {k: {"det": v["deterministic"], "noise_sd": v["noise_sd"], "eval_s": v["eval_s_mean"]}
                                  for k, v in rep["arms"].items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
