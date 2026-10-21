"""E046: calibrate the local score (LB scale, noise decomposition, local-vs-LB rank agreement).

Stages: config (pre-registration), targets, generate, score, analyze. Resumable (existing outputs are skipped).
Local generation = E8.5 -> E9.5 (E031 pipeline, 512 cells); targets = R disjoint 512-cell E9.5 samples.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np

ROOT = Path("outputs/analysis/E046")
E035 = Path("outputs/population_transformer/E035/pca32_k32_seed42/train")
PT = Path("outputs/population_transformer")
COMMON = ["--latent-dim", "32", "--groups", "32", "--seed", "42", "--threads", "4", "--device", "auto"]
R_TARGETS, GEN_SEEDS, TARGET_SEED, SCORER_SEED = 8, [42, 101, 102], 46001, 0
WEIGHTS = {"des": 0.25, "dcs": 0.25, "mmd": 0.30, "css": 0.20}
# Official Task 1 anchors (virtualembryo.ai/challenge/evaluation?task=1&section=scoring, read 2026-10-19):
# skill = min(d_floor / (d_floor + d(m)), 1); higher-better d = ceil - m, lower-better d = m - ceil.
DES_CEIL, DCS_CEIL = 0.8464, 0.7901          # floors (copy_last) are 0 for both
MMD_CEIL_RATIO, CSS_CEIL_RATIO = 0.00406 / 0.08359, 0.000158 / 0.005219  # ceiling / floor of the official anchors
# name -> (checkpoint, LB total, (DE, direction, MMD, variogram) on the LB scale or None)
POINTS = {
    "s42": (E035 / "small_checkpoint.pt", 51.04, (45.5, 54.7, 56.2, 45.5)),
    "s43": (PT / "E040/train_modelseed43/small_checkpoint.pt", 54.38, (49.8, 58.2, 60.2, 46.6)),
    "s44": (PT / "E040/train_modelseed44/small_checkpoint.pt", 49.1, (44.5, 52.4, 53.9, 43.7)),
    "s45": (PT / "E040/train_modelseed45/small_checkpoint.pt", 51.0, (45.0, 54.9, 56.2, 46.0)),
    "s53": (PT / "E043/train_modelseed53/small_checkpoint.pt", 53.4, (46.3, 57.2, 59.2, 48.5)),
    "e44_s55_500": (PT / "E044/train_500/seed55/small_checkpoint.pt", 47.1, (42.3, 52.1, 49.4, 43.4)),
    "e44_s52_500": (PT / "E044/train_500/seed52/small_checkpoint.pt", 48.0, (44.1, 52.9, 50.0, 43.6)),
    "e44_s48": (PT / "E044/train/seed48/small_checkpoint.pt", 45.0, (38.6, 50.1, 47.0, 43.3)),
    **{f"e45_s{s}": (PT / f"E045/train_modelseed{s}/small_checkpoint.pt", None, None) for s in (42, 43, 44, 45, 53)},
}
COMPONENTS = ("des", "dcs", "mmd", "css", "total")


# ---------------------------------------------------------------- normalization (LB scale)
def skill(value, floor, ceiling, higher_better):
    """Official skill: 0.5 at the floor, 1 at the ceiling (capped)."""
    d_floor = (ceiling - floor) if higher_better else (floor - ceiling)
    d = (ceiling - value) if higher_better else (value - ceiling)
    return float(min(d_floor / (d_floor + d), 1.0))


def lb_scale(metrics, copy_last):
    """Map raw local metrics to the 0-100 LB scale with the copy_last of the SAME target at 50."""
    out = {"des": skill(metrics["de_score"], copy_last["de_score"], DES_CEIL, True),
           "dcs": skill(metrics["de_direction"], copy_last["de_direction"], DCS_CEIL, True),
           "mmd": skill(metrics["mmd_u"], copy_last["mmd_u"], MMD_CEIL_RATIO * copy_last["mmd_u"], False),
           "css": skill(metrics["variogram"], copy_last["variogram"], CSS_CEIL_RATIO * copy_last["variogram"], False)}
    out = {k: 100 * v for k, v in out.items()}
    out["total"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    return out


# ---------------------------------------------------------------- targets
def draw_target_rows(n_obs, n_targets, size=512, seed=TARGET_SEED, partition_seed=43, partition_total=1792):
    """Disjoint row sets from E9.5 cells outside the E029-E035 partition (train/val/test of seed 43)."""
    used = np.random.default_rng(partition_seed).choice(n_obs, partition_total, replace=False)
    pool = np.setdiff1d(np.arange(n_obs), used)
    rows = np.random.default_rng(seed).choice(pool, n_targets * size, replace=False)
    return used, [np.sort(rows[i * size:(i + 1) * size]) for i in range(n_targets)]


def stage_config():
    path = ROOT / "config.json"
    if path.exists():
        raise SystemExit("config.json already exists (pre-registration is immutable)")
    ROOT.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment": "E046", "pre_registered_before_scoring": True, "date": "2026-10-19",
        "hypotheses": {
            "H1": "local total on the LB scale (copy_last=50) has between-checkpoint ICC >= 0.5 (single target/generation)",
            "H2": "mean over R targets x G generation seeds reproduces the LB ranking: Spearman(local total, LB total) >= 0.7 (n=8)",
            "H3": "averaging replicas improves local-vs-LB Spearman over the single-target protocol (E040/E043/E045)"},
        "R_targets": R_TARGETS, "target0": "E035 target (read_partition seed 43 test split)",
        "new_targets": f"{R_TARGETS - 1} disjoint 512-cell E9.5 samples from cells outside the seed-43 1792-cell partition, "
                       f"rng seed {TARGET_SEED}, obs['celltype'] kept",
        "generation_seeds": GEN_SEEDS, "generation_seed_note": "--generation-seed changes only cell sampling/decoding; "
                                                           "data split, encoder, K-means stay at seed 42; 42 = current protocol",
        "scorer_seed": SCORER_SEED, "reference": "first 512 cells of E8.5 pool (E035 reference.h5ad), fixed",
        "points": {k: {"checkpoint": str(v[0]), "lb_total": v[1], "lb_components_DE_dir_MMD_var": v[2]} for k, v in POINTS.items()},
        "e044_caveat": "E044 checkpoints were trained on every E9.5 cell outside {old train/val, local test, 2000 val}; "
                       "new targets are in-sample for them. Sensitivity analysis without the 3 E044 points is reported.",
        "mapping": {
            "source": "official skill formula from virtualembryo.ai/challenge/evaluation?task=1&section=scoring "
                      "(skill = min(d_floor/(d_floor+d), 1), floor=copy_last -> 50, ceiling -> 100)",
            "weights": WEIGHTS,
            "DES": f"de_score, higher-better, floor 0 (copy_last), ceiling {DES_CEIL}",
            "DCS": f"de_direction, higher-better, floor 0, ceiling {DCS_CEIL}",
            "MMD": f"mmd_u, lower-better, floor = copy_last of the SAME target, ceiling = {MMD_CEIL_RATIO:.5f} x floor (official anchors 0.00406/0.08359)",
            "CSS": f"variogram, lower-better, floor = copy_last of the same target, ceiling = {CSS_CEIL_RATIO:.5f} x floor (official 0.000158/0.005219)",
            "assumption": "official floors/ceilings come from hidden validation anchors; locally the floor is the per-target copy_last "
                          "and the ceiling keeps the official ceiling/floor ratio (DE/direction use the official ceilings)"},
        "analysis": {
            "variance_model": "3-way crossed random effects (checkpoint x target x generation, one value per cell), EMS estimators, negatives clipped to 0",
            "icc_single": "var_ckpt / (var_ckpt + var_ckpt:target + var_ckpt:gen + var_resid) (consistency; target/gen main effects are shared by all checkpoints)",
            "reliability_mean": "same with interaction terms divided by R, G, R*G",
            "replicas": "smallest R (per G) such that typical checkpoint difference d (median absolute pairwise difference of checkpoint means) >= 1.96 x SE_diff",
            "spearman": "local mean vs LB per component and total on the 8 checkpoints with LB; bootstrap CI over checkpoints (B=5000, seed 0), permutation p (20000, seed 0)",
            "current_protocol": "target0 + generation seed 42 only"},
        "criterion": {"usable_for_ranking": "ICC_single(total) >= 0.5 AND Spearman(local mean total, LB total) >= 0.7",
                      "usable_only_with_replicas": "reliability_mean(total) >= 0.5 AND Spearman >= 0.7 but ICC_single < 0.5",
                      "otherwise": "NEGATIVE"},
        "limits": "local measures the fit to E8.5->E9.5, not extrapolation to E10.5 (step 3, not done here); LB uses n=8",
    }
    path.write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2))


def target_path(i):
    return E035 / "target.h5ad" if i == 0 else ROOT / "targets" / f"target_{i}.h5ad"


def dense(values):
    return np.asarray(values.toarray() if hasattr(values, "toarray") else values, dtype=np.float32)


def stage_targets():
    data = ad.read_h5ad("data/E95.h5ad", backed="r")
    used, rows = draw_target_rows(data.n_obs, R_TARGETS - 1)
    test0 = np.sort(used[1280:1792])
    t0 = ad.read_h5ad(target_path(0))
    assert np.array_equal(np.asarray(t0.X), dense(data.X[test0])), "target0 mismatch"
    labels = data.obs["celltype"].to_numpy(dtype=str)
    (ROOT / "targets").mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows, 1):
        if target_path(i).exists():
            continue
        x = dense(data.X[r])
        out = ad.AnnData(x, obs={"celltype": labels[r]}, var={"gene": data.var_names.to_numpy(dtype=str)})
        out.var_names = data.var_names
        out.write_h5ad(target_path(i), compression="gzip")
    all_rows = np.concatenate([test0, *rows])
    info = {"n_obs": int(data.n_obs), "disjoint": bool(len(np.unique(all_rows)) == len(all_rows)),
            "outside_partition": bool(not np.intersect1d(np.concatenate(rows), used).size),
            "rows": {str(i): r.tolist() for i, r in enumerate(rows, 1)}}
    (ROOT / "targets" / "rows.json").write_text(json.dumps(info) + "\n")
    print({k: v for k, v in info.items() if k != "rows"})


# ---------------------------------------------------------------- generate
def gen_path(point, seed):
    return ROOT / "gen" / point / f"g{seed}" / "small_zero_0.1.h5ad"


def run(arguments):
    command = [sys.executable, "-m", "src.scripts.run_e031_selective_activation", *map(str, arguments)]
    with (ROOT / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(command) + "\n")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stage_generate(workers=3):
    jobs = [(p, g) for p in POINTS for g in GEN_SEEDS if not gen_path(p, g).exists()]

    def one(job):
        p, g = job
        run(["--output-dir", gen_path(p, g).parent, "--small-checkpoint", POINTS[p][0], "--models", "small",
             "--zero-change-scales", 0.1, "--magnitude-gamma", 1.0, *COMMON, "--generation-seed", g])
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    print(f"generated {len(jobs)} files")


# ---------------------------------------------------------------- score
def stage_score(shard="0/1"):
    from veckit import score
    k, n = map(int, shard.split("/"))
    out = ROOT / f"scores_shard{k}of{n}.jsonl"
    done = {tuple(json.loads(line)["key"]) for f in ROOT.glob("scores_shard*.jsonl") for line in f.open()}
    reference = str(E035 / "reference.h5ad")
    for t in range(R_TARGETS):
        if t % n != k:
            continue
        jobs = [("copy_last", 0)] + [(p, g) for p in POINTS for g in GEN_SEEDS]
        for p, g in jobs:
            if (t, p, g) in done:
                continue
            path = reference if p == "copy_last" else str(gen_path(p, g))
            t0 = time.time()
            m = score(task="T1", input=path, target=str(target_path(t)), reference=reference, seed=SCORER_SEED)["metrics"]
            with out.open("a") as stream:
                stream.write(json.dumps({"key": [t, p, g], "metrics": m, "seconds": round(time.time() - t0, 1)}) + "\n")


# ---------------------------------------------------------------- analysis
def load_scores():
    rows = [json.loads(line) for f in sorted(ROOT.glob("scores_shard*.jsonl")) for line in f.open()]
    raw = {tuple(r["key"]): r["metrics"] for r in rows}
    floors = {t: raw[(t, "copy_last", 0)] for t in range(R_TARGETS)}
    points = list(POINTS)
    tensors = {c: np.zeros((len(points), R_TARGETS, len(GEN_SEEDS))) for c in COMPONENTS}
    for i, p in enumerate(points):
        for t in range(R_TARGETS):
            for j, g in enumerate(GEN_SEEDS):
                scaled = lb_scale(raw[(t, p, g)], floors[t])
                for c in COMPONENTS:
                    tensors[c][i, t, j] = scaled[c]
    return points, tensors, floors


def variance_components(y):
    """Method-of-moments for a crossed C x T x G random-effects design with one value per cell."""
    C, T, G = y.shape
    m = y.mean()
    mc, mt, mg = y.mean((1, 2)), y.mean((0, 2)), y.mean((0, 1))
    mct, mcg, mtg = y.mean(2), y.mean(1), y.mean(0)
    ms = {"c": T * G * ((mc - m) ** 2).sum() / (C - 1), "t": C * G * ((mt - m) ** 2).sum() / (T - 1),
          "g": C * T * ((mg - m) ** 2).sum() / (G - 1)}
    ms["ct"] = G * ((mct - mc[:, None] - mt[None] + m) ** 2).sum() / ((C - 1) * (T - 1))
    ms["cg"] = T * ((mcg - mc[:, None] - mg[None] + m) ** 2).sum() / ((C - 1) * (G - 1))
    ms["tg"] = C * ((mtg - mt[:, None] - mg[None] + m) ** 2).sum() / ((T - 1) * (G - 1))
    resid = y - mct[:, :, None] - mcg[:, None, :] - mtg[None] + mc[:, None, None] + mt[None, :, None] + mg[None, None] - m
    ms["e"] = (resid ** 2).sum() / ((C - 1) * (T - 1) * (G - 1))
    v = {"e": ms["e"], "ct": (ms["ct"] - ms["e"]) / G, "cg": (ms["cg"] - ms["e"]) / T}
    v["c"] = (ms["c"] - ms["e"] - G * v["ct"] - T * v["cg"]) / (T * G)
    v["tg"] = (ms["tg"] - ms["e"]) / C
    v["t"] = (ms["t"] - ms["e"] - G * v["ct"] - C * v["tg"]) / (C * G)
    v["g"] = (ms["g"] - ms["e"] - T * v["cg"] - C * v["tg"]) / (C * T)
    return {k: float(max(x, 0.0)) for k, x in v.items()}


def icc_reliability(v, R=1, G=1):
    noise = v["ct"] / R + v["cg"] / G + v["e"] / (R * G)
    return float(v["c"] / (v["c"] + noise)) if v["c"] + noise > 0 else float("nan")


def replicas_needed(v, typical_diff, G, z=1.96, max_r=500):
    for r in range(1, max_r + 1):
        se = np.sqrt(2 * (v["ct"] / r + v["cg"] / G + v["e"] / (r * G)))
        if typical_diff >= z * se:
            return r
    return None


def spearman_ci(x, y, B=5000, permutations=20000, seed=0):
    from scipy.stats import spearmanr
    x, y = np.asarray(x), np.asarray(y)
    rho = float(spearmanr(x, y)[0])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            boots.append(spearmanr(x[i], y[i])[0])
    perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(permutations)])
    return {"rho": rho, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_perm_two_sided": float((np.abs(perm) >= abs(rho) - 1e-12).mean())}


def analyze_subset(points, tensors, keep):
    idx = [points.index(p) for p in keep]
    result = {}
    for c in COMPONENTS:
        y = tensors[c][idx]
        v = variance_components(y)
        means = y.mean((1, 2))
        diffs = np.abs(means[:, None] - means[None])[np.triu_indices(len(means), 1)]
        typical = float(np.median(diffs))
        tot = v["c"] + v["t"] + v["g"] + v["ct"] + v["cg"] + v["tg"] + v["e"]
        result[c] = {"variance": v, "share_of_total": {k: x / tot for k, x in v.items()},
                     "icc_single": icc_reliability(v), "reliability_R8_G3": icc_reliability(v, R_TARGETS, len(GEN_SEEDS)),
                     "reliability_R8_G1": icc_reliability(v, R_TARGETS, 1), "reliability_R1_G3": icc_reliability(v, 1, len(GEN_SEEDS)),
                     "ckpt_mean_sd": float(means.std(ddof=1)), "typical_pairwise_diff": typical,
                     "replicas_R_for_G": {str(g): replicas_needed(v, typical, g) for g in (1, 3, 10)},
                     "replicas_R_for_G_diff_half_sd": {str(g): replicas_needed(v, typical / 2, g) for g in (1, 3, 10)}}
    return result


def stage_analyze():
    points, tensors, floors = load_scores()
    lb = [p for p in points if POINTS[p][1] is not None]
    lb_idx = [points.index(p) for p in lb]
    lb_total = np.array([POINTS[p][1] for p in lb])
    lb_comp = {c: np.array([POINTS[p][2][i] for p in lb]) for i, c in enumerate(("des", "dcs", "mmd", "css"))} | {"total": lb_total}
    protocols = {"current_single_target_g42": lambda t: t[:, 0, 0], "mean_over_G_target0": lambda t: t[:, 0, :].mean(1),
                 "mean_over_R_g42": lambda t: t[:, :, 0].mean(1), "mean_R_G": lambda t: t.mean((1, 2))}
    spearman = {name: {c: spearman_ci(fn(tensors[c][lb_idx]), lb_comp[c]) for c in COMPONENTS} for name, fn in protocols.items()}
    no_e44 = [p for p in points if not p.startswith("e44")]
    local_means = {p: {c: float(tensors[c][i].mean()) for c in COMPONENTS} for i, p in enumerate(points)}
    result = {"n_points": len(points), "n_lb": len(lb), "lb_points": lb,
              "copy_last_floors_per_target": {str(t): {k: floors[t][k] for k in ("de_score", "de_direction", "mmd_u", "variogram", "energy_distance")} for t in floors},
              "variance_all": analyze_subset(points, tensors, points), "variance_without_e44": analyze_subset(points, tensors, no_e44),
              "spearman_local_vs_lb": spearman, "local_means": local_means,
              "lb_totals": {p: POINTS[p][1] for p in lb},
              "sanity_copy_last_total": float(np.mean([lb_scale(floors[t], floors[t])["total"] for t in floors])),
              "mean_score_seconds": None}
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    c = "total"
    print("copy_last total (must be 50):", result["sanity_copy_last_total"])
    for name in ("variance_all", "variance_without_e44"):
        print(name)
        for k in COMPONENTS:
            r = result[name][k]
            print(f"  {k}: icc1={r['icc_single']:.3f} rel(R8,G3)={r['reliability_R8_G3']:.3f} ckpt_sd={r['ckpt_mean_sd']:.2f} "
                  f"typ_diff={r['typical_pairwise_diff']:.2f} R_needed(G=1,3)={r['replicas_R_for_G']['1']},{r['replicas_R_for_G']['3']}")
    for name, rows in spearman.items():
        print(name, {k: round(v["rho"], 2) for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["config", "targets", "generate", "score", "analyze"])
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    {"config": stage_config, "targets": stage_targets, "generate": stage_generate,
     "score": lambda: stage_score(args.shard), "analyze": stage_analyze}[args.stage]()
