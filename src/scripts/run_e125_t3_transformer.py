"""E125 (Task 3): cadeia da Task 1 (PCA30 + K-means + Transformer condicionado + decodificador) no quadro Gata4.

Desenho em docs/E125_T3_TRANSFORMER.md. A rep2 (gata4_2) so serve de gabarito para a nota e para a
tabela diagnostica de composicao; nao entra em nenhuma escolha (encoder, K-means, treino, gamma).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.approaches.population_transformer.nonlinear_pca import ConditionedGroupTransitionTransformer
from src.scripts.run_e028_official_only import ARCHITECTURES, seed_all
from src.scripts.run_e029_grouped_official import group_state, state_loss
from src.scripts.run_e120_t3_floor_decomp import (
    ANCHORS_GATA4, FILES, cluster_stats, load, log, metrics_panel, sha256_file, total_score)
from src.scripts.run_e123_t3_common_delta import cluster_lineage
from src.scripts.run_e124_t3_baselines import (
    MESO, RAW, assemble, b2_composition, fit_gain, largest_remainder_counts, mean_sd, predict_gain)

USED = ("wt875", "gata4_1", "gata4_2", "wt95", "mab")
TRAIN_FILES = ("wt875", "gata4_1", "wt95", "mab")
LATENT, GROUPS = 30, 32
# padroes de treino herdados de fit_multi / run_e075_rollout_e125 (CLI defaults)
LR, WD, DROPOUT, PATIENCE, EPOCHS = 1e-3, 1e-4, 0.05, 25, 250
GAMMAS = (0.25, 0.5, 1.0)
LAM_GAIN = 1300.0
BASELINES = {"B2x": 69.66, "B3c": 71.85, "B3": 74.83}


# ------------------------------------------------------------------ utilidades
def latent_to_gene_shift(dz, pca, scaler) -> np.ndarray:
    """Delta latente (PCA sobre dados padronizados) -> delta em genes: dz @ components * scale."""
    return np.asarray(dz, dtype=np.float64) @ pca.components_ * scaler.scale_


def build_pairs(z_src, z_tgt, clusterer, n_pairs, bag, base_seed, cond, disjoint=False):
    """Lista de (features_src (K, 2D+2), state_tgt dict, cond). disjoint=True: z_src e z_tgt sao o mesmo
    arquivo e as bags de fonte e alvo nao compartilham celulas."""
    out = []
    for i in range(n_pairs):
        rng = np.random.default_rng([base_seed, i])
        if disjoint:
            n = len(z_src)
            perm = rng.permutation(n)
            if n >= 2 * bag:
                si, ti = perm[:bag], perm[bag:2 * bag]
            else:
                h = n // 2
                si = rng.choice(perm[:h], bag, replace=True)
                ti = rng.choice(perm[h:2 * h], bag, replace=True)
        else:
            si = rng.choice(len(z_src), bag, replace=len(z_src) < bag)
            ti = rng.choice(len(z_tgt), bag, replace=len(z_tgt) < bag)
        _, feat, _ = group_state(z_src[si], clusterer)
        st, _, _ = group_state(z_tgt[ti], clusterer)
        out.append((feat, st, cond))
    return out


def fit_conditioned(pairs_train, pairs_val, model_seed, args, device, ckpt_path, patience=None):
    """Espelha fit_multi (run_e075): AdamW, full-batch sobre pares, early stopping na validacao."""
    seed_all(model_seed, 4)
    arch = ARCHITECTURES["small"]
    model = ConditionedGroupTransitionTransformer(LATENT, GROUPS, arch["model_dim"], arch["heads"],
                                                  arch["layers"], DROPOUT, 3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    ids = torch.arange(GROUPS, device=device)[None]

    def pack(pairs):
        x = torch.tensor(np.stack([p[0] for p in pairs]), device=device)
        c = torch.tensor([p[2] for p in pairs], dtype=torch.long, device=device)
        t = [{k: torch.tensor(v, device=device) for k, v in p[1].items()} for p in pairs]
        return x, c, t

    def losses(model, x, c, t):
        out = model(x, ids, c)
        return [state_loss({k: v[i:i + 1] for k, v in out.items()}, t[i], t[i]["proportion"] > 0)
                for i in range(len(t))]

    xt, ct, tt = pack(pairs_train)
    xv, cv, tv = pack(pairs_val)
    pat = PATIENCE if patience is None else patience
    best, bad, best_ep, best_vl, hist = float("inf"), 0, 0, None, []
    for ep in range(args.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        loss = torch.stack(losses(model, xt, ct, tt)).mean(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = [float(v) for v in losses(model, xv, cv, tv)]
        val = float(np.mean(vl))
        hist.append((float(loss.detach()), val))
        if val < best - 1e-8:
            best, bad, best_ep, best_vl = val, 0, ep, vl
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "validation_loss": val}, ckpt_path)
        else:
            bad += 1
            if bad >= pat:
                break
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"])
    model.eval()
    return model, {"best_epoch": best_ep, "val_loss": best, "val_losses": best_vl, "epochs_run": len(hist),
                   "last_train_loss": hist[-1][0]}


def predict_state(model, feat, cond, device):
    ids = torch.arange(GROUPS, device=device)[None]
    with torch.no_grad():
        out = model(torch.tensor(feat[None], device=device), ids, torch.tensor([cond], device=device))
    return {k: v[0].cpu().numpy().astype(np.float64) for k, v in out.items()}


def select_gamma(model, val_pairs_c1, device, gammas=GAMMAS):
    """gamma* = argmin perda latente (peso = proporcao alvo, grupos observados) nos pares de validacao cond1."""
    scores = {g: [] for g in gammas}
    for feat, tgt, cond in val_pairs_c1:
        out = predict_state(model, feat, cond, device)
        zs = feat[:, 1:1 + LATENT].astype(np.float64)
        zt = tgt["latent_mean"].astype(np.float64)
        w = tgt["proportion"].astype(np.float64)
        obs = w > 0
        for g in gammas:
            c = zs + g * (out["latent_mean"] - zs)
            scores[g].append(float((w[obs] * ((c[obs] - zt[obs]) ** 2).sum(1)).sum() / w[obs].sum()))
    mean = {g: float(np.mean(v)) for g, v in scores.items()}
    return min(mean, key=mean.get), mean


def decode(p, XW, lW, X1, l1, shift_rows, n, draw_seed, min_cells=20):
    """Contagens por maior resto sobre p restrita a grupos com >=min_cells em WT ou rep1.
    Grupos com >=min_cells WT: celulas WT (+ shift); demais: celulas rep1, sem shift."""
    K = len(p)
    nW = np.bincount(lW, minlength=K)
    n1 = np.bincount(l1, minlength=K)
    source_w = nW >= min_cells
    ok = source_w | (n1 >= min_cells)
    pr = np.where(ok, np.asarray(p, dtype=np.float64), 0.0)
    pr = pr / pr.sum()
    shift = None if shift_rows is None else [shift_rows[k] if source_w[k] else None for k in range(K)]
    return assemble(XW, lW, X1, l1, pr, source_w, shift, n, draw_seed)


def lineage_mass(p, lin):
    return {L: float(np.asarray(p)[lin == L].sum()) for L in ("meso_card", "meso_outro", "nao_meso", "excl")}


# ------------------------------------------------------------------------ main
def main() -> None:
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=7000)
    ap.add_argument("--model-seeds", type=int, nargs="+", default=[53, 54, 55])
    ap.add_argument("--draw-seed", type=int, default=42)
    ap.add_argument("--bag", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--max-fit", type=int, default=20000)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    counts = {"c1": (64, 8), "c2": (64, 8), "c0": (32, 4)}
    if args.quick:
        args.model_seeds, args.bag, args.epochs, args.n, args.max_fit = args.model_seeds[:1], 512, 20, 1500, 5000
        counts = {"c1": (8, 2), "c2": (8, 2), "c0": (8, 2)}
        out = Path(args.out_dir or "outputs/t3/E125_quick")
    else:
        out = Path(args.out_dir or "outputs/t3/E125")
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    root, K, mc_ = Path.cwd(), GROUPS, args.min_cells
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    res = {"config": {**vars(args), "device": device, "pairs": counts, "lr": LR, "weight_decay": WD,
                      "dropout": DROPOUT, "patience": PATIENCE, "arch": ARCHITECTURES["small"],
                      "latent": LATENT, "gammas": GAMMAS, "lam_gain": LAM_GAIN,
                      "files": {k: FILES[k] for k in USED}, "anchors": ANCHORS_GATA4},
           "sha256": {k: sha256_file(root / FILES[k]) for k in USED}}
    log(f"sha256 ok; device={device}")

    Xs, cts, genes0 = {}, {}, None
    for key in USED:
        Xs[key], cts[key], g = load(root, key)
        genes0 = genes0 or g
        assert g == genes0 and len(g) == 500, f"genes diferem em {key}"
        log(f"carregado {key} {Xs[key].shape}")
    XW, X1, X2 = Xs["wt875"], Xs["gata4_1"], Xs["gata4_2"]

    # encoder + K-means: so arquivos de treino (sem rep2)
    rng = np.random.default_rng(args.seed)
    sub = np.vstack([Xs[k][rng.choice(len(Xs[k]), min(args.max_fit, len(Xs[k])), replace=False)]
                     for k in TRAIN_FILES])
    scaler = StandardScaler().fit(sub)
    pca = PCA(LATENT, random_state=args.seed).fit(scaler.transform(sub))
    km = MiniBatchKMeans(K, random_state=args.seed, n_init=3, batch_size=4096).fit(
        pca.transform(scaler.transform(sub)))
    del sub
    log("encoder + kmeans ok (sem rep2)")

    def encode(X):
        return np.concatenate([pca.transform(scaler.transform(X[i:i + 20000]))
                               for i in range(0, len(X), 20000)]).astype(np.float32)

    Z = {k: encode(Xs[k]) for k in TRAIN_FILES}
    lW, l1 = km.predict(Z["wt875"]), km.predict(Z["gata4_1"])
    l2 = km.predict(encode(X2))  # so diagnostico de composicao
    nW, muW = cluster_stats(XW, lW, K)
    n1, mu1 = cluster_stats(X1, l1, K)
    lin, maj, frac = cluster_lineage(cts["wt875"], lW, K)
    pW, p1 = nW / nW.sum(), n1 / n1.sum()
    p2 = np.bincount(l2, minlength=K) / len(l2)
    source_w = nW >= mc_
    shared_real = source_w & (n1 >= mc_)
    ko_only = (~source_w) & (n1 >= mc_)
    d = np.where(shared_real[:, None], mu1 - muW, 0.0)
    fit_mask = shared_real & np.isin(lin, ("nao_meso", "excl"))
    a, b, _ = fit_gain(d, muW, n1, fit_mask, LAM_GAIN)
    dhat = predict_gain(a, b, muW)
    is_meso = np.isin(lin, MESO)
    log(f"source_w={int(source_w.sum())} ko_only={int(ko_only.sum())} fit_clusters={int(fit_mask.sum())}")

    # pares
    sets = {"c1": (Z["wt875"], Z["gata4_1"], 1, False), "c2": (Z["wt95"], Z["mab"], 2, False)}
    tr, va = [], []
    tr += build_pairs(Z["wt875"], Z["gata4_1"], km, counts["c1"][0], args.bag, 1000, 1)
    va_c1 = build_pairs(Z["wt875"], Z["gata4_1"], km, counts["c1"][1], args.bag, 2000, 1)
    tr_c2 = build_pairs(Z["wt95"], Z["mab"], km, counts["c2"][0], args.bag, 3000, 2)
    va_c2 = build_pairs(Z["wt95"], Z["mab"], km, counts["c2"][1], args.bag, 4000, 2)
    tr_c0 = (build_pairs(Z["wt875"], Z["wt875"], km, counts["c0"][0], args.bag, 5000, 0, True)
             + build_pairs(Z["wt95"], Z["wt95"], km, counts["c0"][0], args.bag, 6000, 0, True))
    va_c0 = (build_pairs(Z["wt875"], Z["wt875"], km, counts["c0"][1], args.bag, 7000, 0, True)
             + build_pairs(Z["wt95"], Z["wt95"], km, counts["c0"][1], args.bag, 8000, 0, True))
    pairs = {"full": (tr + tr_c2 + tr_c0, va_c1 + va_c2 + va_c0),
             "noMab": (tr + tr_c0, va_c1 + va_c0)}
    log(f"pares: full train={len(pairs['full'][0])} val={len(pairs['full'][1])}; "
        f"noMab train={len(pairs['noMab'][0])} val={len(pairs['noMab'][1])}")

    # estado WT completo (entrada da previsao)
    st_wt, feat_wt, _ = group_state(Z["wt875"], km)
    zWT = st_wt["latent_mean"].astype(np.float64)
    shared_mask_of = lambda ph: source_w & ((ph > 0) | (n1 >= mc_))  # noqa: E731

    arm_names = ["T_comp", "T_full_g025", "T_full_g05", "T_full_g1", "T_mask", "T_comp_noMab", "T_mask_noMab"]
    res["arms"] = {a_: {} for a_ in arm_names}
    res["models"], res["pred_composition"] = {}, {}
    for ms in args.model_seeds:
        gammas_star = {}
        for variant in ("full", "noMab"):
            ptr, pva = pairs[variant]
            model, info = fit_conditioned(ptr, pva, ms, args, device, out / "checkpoints" / f"{variant}_{ms}.pt")
            gstar, gscores = select_gamma(model, [p for p in pva if p[2] == 1], device)
            gammas_star[variant] = gstar
            o = predict_state(model, feat_wt, 1, device)
            ph = o["proportion"]
            dz = o["latent_mean"] - zWT
            dgene = latent_to_gene_shift(dz, pca, scaler)
            log(f"seed {ms} {variant}: best_epoch={info['best_epoch']} val={info['val_loss']:.5f} gamma*={gstar}")
            res["models"][f"{variant}_{ms}"] = {**info, "gamma_star": gstar, "gamma_val_loss": gscores}
            res["pred_composition"][f"{variant}_{ms}"] = {"p_hat": lineage_mass(ph, lin)}

            shared_mask = shared_mask_of(ph)
            ko_only_mask = (~source_w) & (n1 >= mc_)
            comp_mask = b2_composition(ph, pW, shared_mask, ko_only_mask, lin)
            nonmeso_shift = [gstar * dgene[k] if (source_w[k] and not is_meso[k]) else
                             (dhat[k] if (source_w[k] and is_meso[k]) else None) for k in range(K)]
            preds = {}
            sfx = "" if variant == "full" else "_noMab"
            preds["T_comp" + sfx] = decode(ph, XW, lW, X1, l1, None, args.n, args.draw_seed, mc_)
            preds["T_mask" + sfx] = decode(comp_mask, XW, lW, X1, l1, nonmeso_shift, args.n, args.draw_seed, mc_)
            if variant == "full":
                for g, nm in zip(GAMMAS, ("T_full_g025", "T_full_g05", "T_full_g1")):
                    sh = [g * dgene[k] if source_w[k] else None for k in range(K)]
                    preds[nm] = decode(ph, XW, lW, X1, l1, sh, args.n, args.draw_seed, mc_)
            for arm, P in preds.items():
                assert P.dtype == np.float32 and P.shape == (args.n, 500) and (P >= 0).all() and np.isfinite(P).all()
                m = metrics_panel(P, X2, XW, seed=args.seed)
                tot, sk = total_score(m, ANCHORS_GATA4)
                res["arms"][arm][str(ms)] = {"metrics": m, "total": tot, "skills": sk,
                                             "gamma_star": gstar if "mask" in arm else None}
                log(f"{arm} model_seed={ms} total={tot:.2f}")
            del preds, model
            gc.collect()
        res["models"][f"gamma_star_{ms}"] = gammas_star
    res["elapsed_s"] = time.time() - t0

    # --------------------------------------------------------------- resumo
    res["summary"] = {}
    md = ["# E125: T3 Transformer condicionado\n",
          f"seed={args.seed} n={args.n} model_seeds={args.model_seeds} draw_seed={args.draw_seed} "
          f"bag={args.bag} epochs={args.epochs} quick={args.quick}\n",
          "Referencias E124: " + ", ".join(f"{k}={v}" for k, v in BASELINES.items()) + "\n",
          "| braco | total (media ± dp) | de_score | de_direction | severity_slope | mmd_u | variogram |",
          "|---|---|---|---|---|---|---|"]
    for arm in arm_names:
        runs = list(res["arms"][arm].values())
        tm, ts = mean_sd([r["total"] for r in runs])
        raw = {k: mean_sd([r["metrics"][k] for r in runs]) for k in RAW}
        skl = {k: mean_sd([r["skills"][k] for r in runs]) for k in runs[0]["skills"]}
        res["summary"][arm] = {"total": [tm, ts], "raw": raw, "skills": skl}
        md.append(f"| {arm} | {tm:.2f} ± {ts:.2f} | " + " | ".join(
            f"{raw[k][0]:.4f} ± {raw[k][1]:.4f}" if k in ("de_score", "de_direction", "severity_slope")
            else f"{raw[k][0]:.6f} ± {raw[k][1]:.6f}" for k in RAW) + " |")
    md += ["\n## Skills (media ± dp)\n", "| braco | de_score | de_direction | pss | mmd | variogram |",
           "|---|---|---|---|---|---|"]
    for arm in arm_names:
        s = res["summary"][arm]["skills"]
        md.append(f"| {arm} | " + " | ".join(f"{s[k][0]:.3f} ± {s[k][1]:.3f}" for k in
                                             ("de_score", "de_direction", "pss", "mmd", "variogram")) + " |")

    S = res["summary"]
    tm_, ts_ = S["T_mask"]["total"]
    tc_, tcs_ = S["T_comp"]["total"]
    tmn_, tmns_ = S["T_mask_noMab"]["total"]
    diff = tm_ - tmn_
    sdmax = max(ts_, tmns_)
    crit = {
        "T_mask >= B2x+1 (70.66)": [tm_, bool(tm_ >= 70.66)],
        "T_comp >= B3c-1 (70.85)": [tc_, bool(tc_ >= 70.85)],
        "Mab ajuda: T_mask - T_mask_noMab > 1 dp": [diff, bool(diff > sdmax) if sdmax > 0 else bool(diff > 0)],
        "estabilidade: dp T_mask e T_comp <= 1.5": [[ts_, tcs_], bool(ts_ <= 1.5 and tcs_ <= 1.5)],
    }
    res["criteria"] = crit
    md += ["\n## Criterios do desenho\n"] + [f"- {k}: valor={v[0]} -> {'ATENDIDO' if v[1] else 'NAO atendido'}"
                                            for k, v in crit.items()]
    md.append(f"\n(Mab: diff={diff:.2f}, dp de referencia={sdmax:.2f}, max dos dps de T_mask e T_mask_noMab.)")

    md += ["\n## Modelos\n", "| modelo | best_epoch | epocas | val_loss | gamma* | val latente por gamma |",
           "|---|---|---|---|---|---|"]
    for k, v in res["models"].items():
        if "val_loss" in v:
            md.append(f"| {k} | {v['best_epoch']} | {v['epochs_run']} | {v['val_loss']:.5f} | {v['gamma_star']} | "
                      + ", ".join(f"{g}: {x:.4f}" for g, x in v["gamma_val_loss"].items()) + " |")
    md += ["\n## Composicao por linhagem (rep2 = DIAGNOSTICO; nao entra em nenhuma escolha)\n",
           "| linhagem | WT | rep1 | p_hat full (media) | p_hat noMab (media) | rep2 (diag.) |",
           "|---|---|---|---|---|---|"]
    pc = res["pred_composition"]
    for L in ("meso_card", "meso_outro", "nao_meso", "excl"):
        fm = np.mean([v["p_hat"][L] for k, v in pc.items() if k.startswith("full_")])
        nm = np.mean([v["p_hat"][L] for k, v in pc.items() if k.startswith("noMab_")])
        md.append(f"| {L} | {pW[lin == L].sum():.3f} | {p1[lin == L].sum():.3f} | {fm:.3f} | {nm:.3f} | "
                  f"{p2[lin == L].sum():.3f} |")
    md += ["\nDefinicoes: shared_mask = nW>=20 & (p_hat>0 ou n1>=20) (p_hat do softmax e sempre >0, entao "
           "= nW>=20); ko_only_mask = nW<20 & n1>=20.", f"\nTempo: {res['elapsed_s']:.0f}s"]
    res["clusters"] = [{"k": k, "lineage": str(lin[k]), "majority": maj[k], "nW": int(nW[k]), "n1": int(n1[k]),
                        "p2_diagnostic": float(p2[k])} for k in range(K)]
    text = "\n".join(md)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "summary.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
