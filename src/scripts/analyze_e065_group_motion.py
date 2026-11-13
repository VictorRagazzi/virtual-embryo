"""E065: group-level motion analysis E8.5 -> E9.5 -> E10.5 (no training, no generation).

Rebuilds the exact E054/E064 representation (seed 42), then measures per K-means group the observed
displacement d1 = c95 - c85 and d2 = c105 - c95 (ratio, cosine, gamma_obs, orthogonal fraction, bootstrap CI),
the gamma the E064 s43 checkpoint would need (gamma*_k = <d2,d_pred>/|d_pred|^2), novelty of E10.5 cells,
and a K-means refit on the three stages together.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
from src.scripts.diagnose_e054_group_gamma import global_gamma
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state


def centers_counts(latent, labels, groups):
    onehot = np.zeros((len(labels), groups)); onehot[np.arange(len(labels)), labels] = 1
    counts = onehot.sum(0)
    return (onehot.T @ latent) / np.maximum(counts, 1)[:, None], counts


def motion(c85, c95, c105):
    d1, d2 = c95 - c85, c105 - c95
    n1, n2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)
    dot = (d1 * d2).sum(1)
    gamma = dot / np.maximum(n1 ** 2, 1e-12)
    orth = np.linalg.norm(d2 - gamma[:, None] * d1, axis=1) / np.maximum(n2, 1e-12)
    return d1, d2, n1, n2, n2 / np.maximum(n1, 1e-12), dot / np.maximum(n1 * n2, 1e-12), gamma, orth


def main() -> None:
    t0 = time.time()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--checkpoint", type=Path, default=Path("outputs/population_transformer/E064/train/s43/small_checkpoint.pt"))
    p.add_argument("--e060", type=Path, default=Path("outputs/population_transformer/E060/group_gamma_lb2.json"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/analysis/e065_group_motion"))
    p.add_argument("--train-cells", type=int, default=1024)
    p.add_argument("--validation-cells", type=int, default=256)
    p.add_argument("--source-pool-cells", type=int, default=2048)
    p.add_argument("--test-cells", type=int, default=512)
    p.add_argument("--big-cells", type=int, default=5000)
    p.add_argument("--input-genes", type=int, default=512)
    p.add_argument("--landmarks", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.002)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--min-group-cells", type=int, default=20)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed, args.threads); rng = np.random.default_rng(args.seed); G = args.groups

    # Representation identical to E054.
    e85, _ = read_partition(args.e85, (args.train_cells, args.validation_cells, args.source_pool_cells), args.seed)
    e95, _ = read_partition(args.e95, (args.train_cells, args.validation_cells, args.test_cells), args.seed + 1)
    stacked = np.concatenate([e85[0][0], e95[0][0]])
    variance = stacked.var(0)
    selected = np.sort(np.argpartition(variance, -args.input_genes)[-args.input_genes:])
    mean = stacked[:, selected].mean(0); scale = stacked[:, selected].std(0) + 1e-4
    normalize = lambda v: ((v[:, selected] - mean) / scale).astype(np.float32)
    encoder = build_encoder("nystrom", args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed)
    encoder.fit_embedding(np.concatenate([normalize(e85[0][0]), normalize(e95[0][0])]))
    l85s, l95s = encoder.transform(normalize(e85[0][0])), encoder.transform(normalize(e95[0][0]))
    clusterer = MiniBatchKMeans(G, random_state=args.seed, n_init=5, batch_size=512).fit(np.concatenate([l85s, l95s]))
    del e85, e95, stacked

    # 1. Large samples.
    lat = {}
    for name, path, s in (("85", args.e85, 1042), ("95", args.e95, 1043), ("105", args.e105, 1044)):
        parts, _ = read_partition(path, (args.big_cells, 1, 1), s)
        lat[name] = encoder.transform(normalize(parts[0][0])).astype(np.float64); del parts
    lab = {k: clusterer.predict(v.astype(np.float32)) for k, v in lat.items()}

    # 2. Per-group motion.
    c, n = {}, {}
    for k in lat: c[k], n[k] = centers_counts(lat[k], lab[k], G)
    valid = (n["85"] >= args.min_group_cells) & (n["95"] >= args.min_group_cells) & (n["105"] >= args.min_group_cells)
    d1, d2, n1, n2, ratio, cosv, gobs, orth = motion(c["85"], c["95"], c["105"])
    boots = np.empty((args.bootstrap, 3, G))
    for b in range(args.bootstrap):
        cb = {}
        for k in lat:
            rows = rng.integers(0, len(lat[k]), len(lat[k])); cb[k], _ = centers_counts(lat[k][rows], lab[k][rows], G)
        _, _, _, _, r, cs, g, _ = motion(cb["85"], cb["95"], cb["105"])
        boots[b] = [r, cs, g]
    ci = np.percentile(boots, [2.5, 97.5], axis=0)  # (2, 3, G)

    # 3. Model.
    state, feats, _ = group_state(lat["95"].astype(np.float32), clusterer)
    model = GroupTransitionTransformer(args.latent_dim, G, ARCHITECTURES["small"]["model_dim"],
                                       ARCHITECTURES["small"]["heads"], ARCHITECTURES["small"]["layers"], 0.05)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["state_dict"]); model.eval()
    with torch.no_grad():
        raw = model(torch.tensor(feats[None]), torch.arange(G)[None])
        pred = raw["latent_mean"][0].numpy().astype(np.float64)
        pred_prop = raw["proportion"][0].numpy().astype(np.float64)
    c_in = state["latent_mean"].astype(np.float64)
    # Proportion side of gamma (scale_prediction scales log-proportion change too).
    lsrc = np.log(np.maximum(state["proportion"].astype(np.float64), 1e-8))
    dlog_pred = np.log(np.maximum(pred_prop, 1e-8)) - lsrc
    dlog_true = np.log(np.maximum(n["105"] / n["105"].sum(), 1e-8)) - lsrc
    gamma_prop = dlog_true / np.where(np.abs(dlog_pred) > 1e-6, dlog_pred, np.nan)
    dp = pred - c_in
    npred = np.linalg.norm(dp, axis=1)
    gstar = (d2 * dp).sum(1) / np.maximum(npred ** 2, 1e-12)
    cos_pred = (d2 * dp).sum(1) / np.maximum(npred * n2, 1e-12)
    norm_ratio = npred / np.maximum(n2, 1e-12)
    prop = {k: n[k] / n[k].sum() for k in n}
    w = np.where(valid, prop["105"], 0.0); w = w / w.sum()
    gstar_global = global_gamma(dp[valid], d2[valid], w[valid])
    e060 = json.loads(args.e060.read_text()); g060 = np.array(e060["group_gamma"])
    rho = spearmanr(gstar[valid], g060[valid])

    # 4. Novelty.
    dist = {k: clusterer.transform(lat[k].astype(np.float32)).min(1) for k in lat}
    thr_global = np.percentile(dist["95"], 99)
    nov_global = float((dist["105"] > thr_global).mean())
    nov_global_95 = float((dist["95"] > thr_global).mean())
    nov_group, nov_group_gthr = np.full(G, np.nan), np.full(G, np.nan)
    for g in range(G):
        a, b2 = dist["95"][lab["95"] == g], dist["105"][lab["105"] == g]
        if len(b2): nov_group_gthr[g] = (b2 > thr_global).mean()
        if len(a) >= args.min_group_cells and len(b2): nov_group[g] = (b2 > np.percentile(a, 99)).mean()

    df = pd.DataFrame({"group": np.arange(G), "valid": valid,
                       **{f"n_{k}": n[k].astype(int) for k in n}, **{f"prop_{k}": prop[k] for k in prop},
                       "norm_d1": n1, "norm_d2": n2, "ratio": ratio, "ratio_lo": ci[0, 0], "ratio_hi": ci[1, 0],
                       "cos_d1_d2": cosv, "cos_lo": ci[0, 1], "cos_hi": ci[1, 1],
                       "gamma_obs": gobs, "gamma_obs_lo": ci[0, 2], "gamma_obs_hi": ci[1, 2], "orth_frac": orth,
                       "norm_dpred": npred, "gamma_needed": gstar, "cos_dpred_d2": cos_pred, "norm_dpred_over_d2": norm_ratio,
                       "prop_pred": pred_prop, "dlog_prop_pred": dlog_pred, "dlog_prop_true": dlog_true,
                       "gamma_prop": gamma_prop,
                       "gamma_e060": g060, "r_k_e060": e060["r_k"],
                       "novelty_frac_105_groupthr": nov_group, "novelty_frac_105_globalthr": nov_group_gthr})
    df.to_csv(out / "groups.csv", index=False)

    # 5. Refit.
    allz = np.concatenate([lat[k] for k in ("85", "95", "105")]).astype(np.float32)
    refit = MiniBatchKMeans(G, random_state=args.seed, n_init=5, batch_size=512).fit(allz)
    rl = refit.predict(allz); stage = np.repeat([0, 1, 2], args.big_cells)
    props = np.stack([np.bincount(rl[stage == s], minlength=G) / args.big_cells for s in range(3)])
    pd.DataFrame(props, index=["E8.5", "E9.5", "E10.5"]).to_csv(out / "proportions_refit.csv")

    def wmedian(x, ww, m):
        x, ww = x[m], ww[m]; o = np.argsort(x); cs = np.cumsum(ww[o]) / ww.sum(); return float(x[o][np.searchsorted(cs, 0.5)])
    summary = {
        "valid_groups": int(valid.sum()), "invalid_groups": np.flatnonzero(~valid).tolist(),
        "median_ratio_w105": wmedian(ratio, prop["105"], valid), "median_cos_w105": wmedian(cosv, prop["105"], valid),
        "median_gamma_obs_w105": wmedian(gobs, prop["105"], valid), "median_gamma_needed_w105": wmedian(gstar, prop["105"], valid),
        "median_orth_frac_w105": wmedian(orth, prop["105"], valid),
        "gamma_needed_global": gstar_global,
        "spearman_gamma_needed_vs_e060": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "novelty_frac_105_global_p99_of_95": nov_global, "novelty_frac_95_self": nov_global_95, "novelty_threshold": float(thr_global),
        "refit_max_prop_change_105_vs_95": float(np.abs(props[2] - props[1]).max()),
        "refit_clusters_absent_in_85_present_in_105": int(((props[0] < 0.001) & (props[2] >= 0.01)).sum()),
        "refit_clusters_present_in_85_absent_in_105": int(((props[0] >= 0.01) & (props[2] < 0.001)).sum()),
        "checkpoint_epoch": int(saved["epoch"]), "runtime_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    cfg = {**vars(args), "seeds": {"main": args.seed, "e85_big": 1042, "e95_big": 1043, "e105_big": 1044, "partition_e85": args.seed, "partition_e95": args.seed + 1},
           "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n")

    # Figures.
    size = 30 + 4000 * prop["105"]
    vi = np.flatnonzero(valid)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.errorbar(gstar[vi], gobs[vi], yerr=[gobs[vi] - ci[0, 2][vi], ci[1, 2][vi] - gobs[vi]], fmt="none", ecolor="gray", alpha=.5)
    ax.scatter(gstar[vi], gobs[vi], s=size[vi], alpha=.7)
    for g in vi: ax.annotate(str(g), (gstar[g], gobs[g]), fontsize=7)
    for v in (1, 2): ax.axhline(v, ls="--", c="k", lw=.7); ax.axvline(v, ls="--", c="k", lw=.7)
    ax.plot([0, 3], [0, 3], c="r", lw=.7, label="y = x")
    ax.set_xlabel("γ necessário do modelo (γ*_k)"); ax.set_ylabel("γ observado (passo 2 / passo 1), IC95%")
    ax.set_title("γ observado vs. γ necessário por grupo (tamanho ∝ proporção em E10.5)"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "gamma_obs_vs_needed.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(g060[vi], gstar[vi], s=size[vi], alpha=.7)
    for g in vi: ax.annotate(str(g), (g060[g], gstar[g]), fontsize=7)
    ax.set_xlabel("γ do E060 (por grupo)"); ax.set_ylabel("γ necessário γ*_k")
    ax.set_title(f"γ necessário vs. γ E060 (Spearman = {rho.statistic:.2f})"); fig.tight_layout()
    fig.savefig(out / "gamma_needed_vs_e060.png", dpi=150); plt.close(fig)

    order = vi[np.argsort(-prop["105"][vi])]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    x = np.arange(len(order)); lab_x = [str(g) for g in order]
    for ax, arr, k, name in ((axes[0], ratio, 0, "razão ‖d2‖/‖d1‖"), (axes[1], cosv, 1, "cos(d1, d2)")):
        ax.bar(x, arr[order], yerr=[arr[order] - ci[0, k][order], ci[1, k][order] - arr[order]], capsize=2)
        ax.set_ylabel(name); ax.axhline(1 if k == 0 else 0, c="k", lw=.7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(lab_x, fontsize=7); axes[1].set_xlabel("grupo (ordenado por proporção em E10.5)")
    axes[0].set_title("Razão de passos e cosseno entre passos por grupo"); fig.tight_layout()
    fig.savefig(out / "ratio_cos_bars.png", dpi=150); plt.close(fig)

    pca = PCA(2).fit(np.concatenate([c["85"][vi], c["95"][vi], c["105"][vi]]))
    P = {k: pca.transform(c[k]) for k in c}; Pp = pca.transform(c["95"] + dp)
    fig, ax = plt.subplots(figsize=(8, 7))
    for g in vi:
        ax.annotate("", xy=P["95"][g], xytext=P["85"][g], arrowprops=dict(arrowstyle="->", color="tab:blue", alpha=.6))
        ax.annotate("", xy=P["105"][g], xytext=P["95"][g], arrowprops=dict(arrowstyle="->", color="tab:red", alpha=.6))
        ax.annotate("", xy=Pp[g], xytext=P["95"][g], arrowprops=dict(arrowstyle="->", color="k", ls="--", alpha=.5))
        ax.text(*P["85"][g], str(g), fontsize=6)
    ax.plot([], [], c="tab:blue", label="E8.5→E9.5"); ax.plot([], [], c="tab:red", label="E9.5→E10.5"); ax.plot([], [], "k--", label="predição do modelo (E9.5→)")
    ax.scatter(*np.concatenate([P[k][vi] for k in P]).T, s=4, c="gray")
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.0f}%)"); ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.0f}%)")
    ax.set_title("Trajetórias dos centros dos grupos (PCA dos centros)"); ax.legend(); fig.tight_layout()
    fig.savefig(out / "trajectories_pca.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    im = ax.imshow(props, aspect="auto", cmap="viridis")
    ax.set_yticks(range(3)); ax.set_yticklabels(["E8.5", "E9.5", "E10.5"]); ax.set_xticks(range(G)); ax.set_xticklabels(range(G), fontsize=7)
    ax.set_xlabel("cluster (K-means refeito nos 3 estágios)"); ax.set_title("Proporção de células por estágio e cluster")
    fig.colorbar(im, label="proporção"); fig.tight_layout(); fig.savefig(out / "proportions_refit.png", dpi=150); plt.close(fig)

    print(json.dumps(summary, indent=2))
    print("\nResumo (medianas ponderadas por proporção em E10.5, grupos válidos):")
    print(f"  razão ‖d2‖/‖d1‖      {summary['median_ratio_w105']:.3f}")
    print(f"  cos(d1,d2)           {summary['median_cos_w105']:.3f}")
    print(f"  γ_obs                {summary['median_gamma_obs_w105']:.3f}")
    print(f"  γ* mediano / global  {summary['median_gamma_needed_w105']:.3f} / {gstar_global:.3f}")
    print(f"  Spearman γ* vs E060  {rho.statistic:.3f} (p={rho.pvalue:.3g})")
    print(f"  novidade E10.5 (>p99 E9.5) {nov_global:.3f}  (E9.5 própria {nov_global_95:.3f})")


if __name__ == "__main__":
    main()
