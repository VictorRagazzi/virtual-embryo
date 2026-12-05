"""E119 — Task 2 coração: teto (oráculo) da mudança espacial em E9.5 -> E10.5.

Só inferência. A expressão fica fixa (células reais do E117 `sbal_a1`, validação); só a posição muda. O movimento
"verdadeiro" de cada grupo (centróide e desvio no referencial canônico de cada estágio) é medido no E10.5 real,
com grupos de PCA + K-means ajustados em E9.5 + E10.5 (oráculo: vê o alvo de propósito). Realizações:

- `inherit`: posição real herdada × s (referência);
- `rigid_full` / `rigid_center`: translação por grupo (fórmula do E118, com/sem fator de dispersão);
- `warp_s{λ}`: deformação suave thin-plate (RBF) ajustada nos pares centróide-fonte -> centróide-alvo, ponderada
  pelo tamanho do grupo, aplicada a todas as células (preserva vizinhanças);
- `warp_half`: metade do deslocamento do warp de menor suavização.

Critério (declarado antes de rodar): algum warp ≥ `inherit` + 1,0 no total (média de 3 seeds) → vale construir o
modelo espacial separado; senão, a ideia fica arquivada para a Task 2.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import veckit
from scipy.interpolate import RBFInterpolator
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA

from src.scripts.run_e113_t2_heart_v0 import _load_t2_stage, score_replicate_skills, summarize_arm_replicates
from src.scripts.run_e114_t2_heart_temporal import OFFICIAL_VAL_EXTRAP_CEILING, OFFICIAL_VAL_EXTRAP_FLOOR
from src.scripts.run_e118_t2_heart_spatial import (
    apply_canonical_frame,
    apply_spatial_group_transform,
    canonical_frame,
)

REPLICATE_SEEDS = (42, 43, 44)
S_FIT = 1.0469672194044297


def group_spatial_stats(z: np.ndarray, labels: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Centróide, desvio por eixo e contagem de cada grupo em coordenadas canônicas."""
    center = np.zeros((k, 3)); disp = np.zeros((k, 3)); count = np.bincount(labels, minlength=k)
    for g in np.flatnonzero(count):
        pts = z[labels == g]; center[g] = pts.mean(0); disp[g] = pts.std(0)
    return {"spatial_center": center, "spatial_dispersion": disp, "count": count}


def smooth_warp(z: np.ndarray, src_c: np.ndarray, dst_c: np.ndarray, weight: np.ndarray, smoothing: float,
                fraction: float = 1.0) -> np.ndarray:
    """Deformação thin-plate: ajusta d(c) = dst − src nos centróides e aplica z + fraction·d(z).

    A suavização é dividida pelo peso relativo do grupo (grupos grandes são seguidos mais de perto)."""
    disp = dst_c - src_c
    w = weight / weight.max()
    rbf = RBFInterpolator(src_c, disp, kernel="thin_plate_spline", smoothing=smoothing / np.maximum(w, 1e-3),
                          degree=1)
    return z + fraction * rbf(z)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e95", type=Path, default=Path("data/T2/E9.5.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/T2/E10.5.h5ad"))
    p.add_argument("--e114-dir", type=Path, default=Path("outputs/t2/E114"))
    p.add_argument("--e117-pred-dir", type=Path, default=Path("outputs/t2/E117/val/predictions"))
    p.add_argument("--e117-arm", default="sbal_a1")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/t2/E119"))
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--pcs", type=int, default=30)
    p.add_argument("--fit-cells", type=int, default=40000)
    p.add_argument("--smoothings", type=float, nargs="+", default=[0.01, 0.1])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.output_dir; (out / "predictions").mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)

    x95, xyz95, _, genes95 = _load_t2_stage(args.e95)
    x105, xyz105, _, genes105 = _load_t2_stage(args.e105)
    assert list(genes95) == list(genes105), "genes diferentes entre E9.5 e E10.5"
    rng = np.random.default_rng(args.seed)
    fit_idx95 = rng.choice(len(x95), min(args.fit_cells // 2, len(x95)), replace=False)
    fit_idx105 = rng.choice(len(x105), min(args.fit_cells // 2, len(x105)), replace=False)
    fit = np.vstack([x95[fit_idx95], x105[fit_idx105]]).astype(np.float32)
    mu, sd = fit.mean(0), fit.std(0) + 1e-6
    pca = PCA(args.pcs, random_state=args.seed).fit((fit - mu) / sd)
    emb = lambda X: pca.transform((np.asarray(X, np.float32) - mu) / sd)
    km = MiniBatchKMeans(args.groups, random_state=args.seed, n_init=3).fit(emb(fit))
    lab95, lab105 = km.predict(emb(x95)), km.predict(emb(x105))
    mu95, R95, rms95 = canonical_frame(xyz95); mu105, R105, rms105 = canonical_frame(xyz105)
    z95 = apply_canonical_frame(xyz95, mu95, R95, rms95); z105 = apply_canonical_frame(xyz105, mu105, R105, rms105)
    src = group_spatial_stats(z95, lab95, args.groups); dst = group_spatial_stats(z105, lab105, args.groups)
    both = (src["count"] > 0) & (dst["count"] > 0)
    # grupos ausentes em um dos estágios: "não mover"
    for key in ("spatial_center", "spatial_dispersion"):
        dst[key][~both] = src[key][~both]
    shift = np.linalg.norm(dst["spatial_center"] - src["spatial_center"], axis=1)
    log(f"grupos em ambos: {int(both.sum())}/{args.groups}; deslocamento médio do centróide (canônico) "
        f"{shift[both].mean():.3f}; rms95 {rms95:.1f} rms105 {rms105:.1f}")

    # Mapear as células do E117 de volta ao E9.5: o arquivo guarda (xyz − centróide do pool) × s.
    arm_specs = ["inherit", "rigid_full", "rigid_center"] + [f"warp_s{s:g}" for s in args.smoothings] + ["warp_half"]
    raw_by_arm: dict[str, list[dict]] = {a: [] for a in arm_specs}
    diag: dict[str, dict] = {}
    for seed in REPLICATE_SEEDS:
        a = ad.read_h5ad(args.e117_pred_dir / f"{args.e117_arm}_seed{seed}.h5ad")
        X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
        scale = float(a.uns.get("scale", S_FIT))
        z = (np.asarray(a.obsm["spatial_3D"], np.float64) / scale) @ R95 / rms95
        g = km.predict(emb(X))
        positions = {
            "inherit": z * rms95 * scale,
            "rigid_full": apply_spatial_group_transform(z, g, src, dst, rms95, scale, use_dispersion=True),
            "rigid_center": apply_spatial_group_transform(z, g, src, dst, rms95, scale, use_dispersion=False),
        }
        w = src["count"][both].astype(float)
        for s in args.smoothings:
            positions[f"warp_s{s:g}"] = smooth_warp(z, src["spatial_center"][both], dst["spatial_center"][both], w, s
                                                    ) * rms95 * scale
        positions["warp_half"] = smooth_warp(z, src["spatial_center"][both], dst["spatial_center"][both], w,
                                             min(args.smoothings), fraction=0.5) * rms95 * scale
        for arm, xyz in positions.items():
            o = ad.AnnData(X.astype(np.float32)); o.var_names = a.var_names; o.obs_names = a.obs_names
            o.obs["celltype"] = a.obs["celltype"].values
            o.obsm["spatial_3D"] = np.asarray(xyz, np.float32)
            assert np.isfinite(o.obsm["spatial_3D"]).all()
            path = out / "predictions" / f"{arm}_seed{seed}.h5ad"; o.write_h5ad(path)
            m = veckit.score("T2", input=path, target=args.e114_dir / "target.h5ad",
                             reference=args.e114_dir / "reference.h5ad", setting="heart", seed=0)["metrics"]
            raw_by_arm[arm].append(m)
            sk = score_replicate_skills(m, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING)
            disp_norm = float(np.linalg.norm(np.asarray(xyz) / (rms95 * scale) - z, axis=1).mean())
            diag.setdefault(arm, {}).setdefault("mean_cell_displacement_canonical", []).append(disp_norm)
            log(f"seed {seed} {arm:13s} total {sk['total']:.2f} "
                + " ".join(f"{k}={v:.1f}" for k, v in sk["blocks"].items()) + f" | desloc {disp_norm:.3f}")

    summaries = {}
    for arm, reps in raw_by_arm.items():
        entries = [{"raw": m, **score_replicate_skills(m, OFFICIAL_VAL_EXTRAP_FLOOR, OFFICIAL_VAL_EXTRAP_CEILING)}
                   for m in reps]
        summaries[arm] = summarize_arm_replicates(entries)
    base = summaries["inherit"]["total_mean"]
    warps = {a: summaries[a]["total_mean"] for a in arm_specs if a.startswith("warp")}
    best_warp = max(warps, key=warps.get)
    criterion = {"rule": "melhor warp ≥ inherit + 1,0", "inherit": base, "best_warp": best_warp,
                 "best_warp_total": warps[best_warp], "delta": warps[best_warp] - base,
                 "passed": bool(warps[best_warp] >= base + 1.0)}
    res = {"experiment": "E119", "config": {k: str(v) for k, v in vars(args).items()},
           "groups_in_both": int(both.sum()), "mean_center_shift_canonical": float(shift[both].mean()),
           "arms": summaries, "diag": diag, "criterion": criterion, "seconds": round(time.time() - t0, 1)}
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    log("resumo:")
    for arm in arm_specs:
        s = summaries[arm]
        log(f"{arm:13s} {s['total_mean']:.2f} ± {s['total_sd']:.2f} "
            + " ".join(f"{k}={v['mean']:.2f}" for k, v in s["blocks"].items()))
    log(f"critério: {criterion}")


if __name__ == "__main__":
    main()
