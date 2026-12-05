"""E126 (Task 3): validacao interna (val) e arquivos candidatos de producao (prod).

Desenho em docs/E126_T3_TUNING_PRODUCTION.md. No modo val a rep2 (gata4_2) so serve de gabarito.
No modo prod o treino usa rep1 + rep2 e a nota do veckit e apenas checagem de carregamento (in-sample).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from src.m0_contract import validate_task2_output
from src.scripts.run_e028_official_only import ARCHITECTURES
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e120_t3_floor_decomp import (
    ANCHORS_GATA4, FILES, cluster_stats, load, log, metrics_panel, sha256_file, total_score)
from src.scripts.run_e123_t3_common_delta import cluster_lineage
from src.scripts.run_e124_t3_baselines import (
    MESO, RAW, b2_composition, fit_gain, largest_remainder_counts, mean_sd, predict_gain)
from src.scripts.run_e125_t3_transformer import (
    GROUPS, LAM_GAIN, LATENT, build_pairs, decode, fit_conditioned, latent_to_gene_shift, lineage_mass,
    GAMMAS as GAMMAS_E125, PATIENCE as PATIENCE_E125, EPOCHS as EPOCHS_E125, predict_state, select_gamma)
from src.scripts.run_e124_t3_baselines import assemble  # noqa: F401  (usado por decode)

GAMMAS_E126 = (1.0, 1.25, 1.5)
LINEAGES = ("meso_card", "meso_outro", "nao_meso", "excl")
PANEL = "data/T3/panels/T3__bcatenin.genes.txt"
TARGET = "data/T3/E8.75_gata4_ko_2.h5ad"
WT_FILE = "data/T2/E8.75.h5ad"
CRIT_THRESHOLD = 74.12
FOLDS = {("down", "direct"): 0.5, ("down", "inferred"): 0.75, ("up", "direct"): 2.0, ("up", "inferred"): 1.33}


# ------------------------------------------------------------- funcoes puras
def assemble_noreplace(XW, lW, X1, l1, p, source_w, shift, n, draw_seed):
    """Como E124 `assemble`, mas sorteio SEM reposicao dentro do grupo quando ele tem >= cnt celulas
    (senao, com reposicao). Retorna (X (n,G) float32, idx (n,) indices na fonte, src (n,) 'wt'/'ko')."""
    rng = np.random.default_rng(draw_seed)
    counts = largest_remainder_counts(p, n)
    parts, idxs, srcs = [], [], []
    for k, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        src, lab, name = (XW, lW, "wt") if source_w[k] else (X1, l1, "ko")
        pool = np.where(lab == k)[0]
        pick = pool[rng.choice(len(pool), int(cnt), replace=len(pool) < cnt)]
        x = src[pick].astype(np.float32)
        if shift is not None and shift[k] is not None:
            x = x + np.asarray(shift[k], dtype=np.float32)
        parts.append(x)
        idxs.append(pick)
        srcs.append(np.full(len(pick), name))
    X = np.maximum(np.vstack(parts), 0).astype(np.float32)
    idx, src = np.concatenate(idxs), np.concatenate(srcs)
    assert len(X) == n == len(idx) == len(src)
    return X, idx, src


def ensemble_state(ps, zs):
    """Media dos vetores de proporcao (renormalizada) e das medias latentes sobre as seeds."""
    p = np.mean(np.stack([np.asarray(x, dtype=np.float64) for x in ps]), axis=0)
    p = p / p.sum()
    z = np.mean(np.stack([np.asarray(x, dtype=np.float64) for x in zs]), axis=0)
    return p, z


def renormalize_cp10k(X, target=10000.0):
    """E = expm1(X); escala cada celula com soma > 0 para somar `target`; retorna log1p(E) float32.
    Celulas com soma 0 ficam inalteradas."""
    X = np.asarray(X, dtype=np.float32)
    E = np.expm1(X.astype(np.float64))
    s = E.sum(1)
    ok = s > 0
    E[ok] *= (target / s[ok])[:, None]
    out = np.log1p(E).astype(np.float32)
    out[~ok] = X[~ok]
    return out


def cp10k_median(X):
    """Mediana de sum(expm1(X)) por celula."""
    return float(np.median(np.expm1(np.asarray(X, dtype=np.float64)).sum(1)))


def prior_fold(g, spec):
    """Fold do gene: `fold` explicito (>0) ou tabela FOLDS por (dir, evidence)."""
    if spec.get("fold") is not None:
        f = float(spec["fold"])
        if not f > 0:
            raise ValueError(f"fold deve ser > 0 para {g}: {f}")
        return f
    key = (spec["dir"], spec["evidence"])
    if key not in FOLDS:
        raise ValueError(f"dir/evidence invalidos para {g}: {key}")
    return FOLDS[key]


def sanity_table(X, XW, panel, prior):
    """Delta de pseudobulk (media log de X menos media log de XW) por gene do prior, com flag de sinal."""
    gidx = {g: i for i, g in enumerate(panel)}
    mx, mw = np.asarray(X, dtype=np.float64).mean(0), np.asarray(XW, dtype=np.float64).mean(0)
    rows = {}
    for g, spec in prior["genes"].items():
        if g not in gidx:
            continue
        d = float(mx[gidx[g]] - mw[gidx[g]])
        expected = -1 if spec["dir"] == "down" else 1
        rows[g] = {"delta": d, "dir": spec["dir"], "disagrees": bool(np.sign(d) != expected)}
    return rows


def apply_prior_multipliers(X, cell_mask, genes, prior):
    """x <- log1p(expm1(x) * f_g) nos genes do prior para as celulas em cell_mask; depois renormaliza cada
    celula alterada para manter sum(expm1(x)) original (celulas com soma 0 sao puladas). Retorna copia."""
    X = np.array(X, dtype=np.float32, copy=True)
    cell_mask = np.asarray(cell_mask, bool)
    gidx = {g: i for i, g in enumerate(genes)}
    cols, fs = [], []
    for g, spec in prior["genes"].items():
        if g not in gidx:
            log(f"AVISO: gene do prior fora do painel, ignorado: {g}")
            continue
        cols.append(gidx[g])
        fs.append(prior_fold(g, spec))
    if not cols or not cell_mask.any():
        return X
    rows = np.where(cell_mask)[0]
    E = np.expm1(X[rows].astype(np.float64))
    orig = E.sum(1)
    E[:, cols] *= np.asarray(fs)[None, :]
    new = E.sum(1)
    ok = (orig > 0) & (new > 0)
    E[ok] *= (orig[ok] / new[ok])[:, None]
    out = np.log1p(E).astype(np.float32)
    out[~ok] = X[rows][~ok]
    X[rows] = out
    return X


# ---------------------------------------------------------------- utilidades
def read_coords(path) -> np.ndarray:
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    c = np.asarray(a.obsm["spatial_3D"], dtype=np.float32)
    a.file.close()
    return c


def lineage_comp(labels, lin):
    lab = lin[labels]
    return {L: float((lab == L).mean()) for L in LINEAGES}


def lin_p(p, lin):
    return {L: float(np.asarray(p)[lin == L].sum()) for L in LINEAGES}


def decode_nr(p, XW, lW, X1, l1, shift_rows, n, draw_seed, min_cells):
    """Equivalente a E125 `decode`, com `assemble_noreplace`. Retorna (X, idx, src, source_w)."""
    K = len(p)
    nW, n1 = np.bincount(lW, minlength=K), np.bincount(l1, minlength=K)
    source_w = nW >= min_cells
    ok = source_w | (n1 >= min_cells)
    pr = np.where(ok, np.asarray(p, dtype=np.float64), 0.0)
    pr = pr / pr.sum()
    shift = None if shift_rows is None else [shift_rows[k] if source_w[k] else None for k in range(K)]
    X, idx, src = assemble_noreplace(XW, lW, X1, l1, pr, source_w, shift, n, draw_seed)
    return X, idx, src


def group_of(idx, src, lW, l1):
    return np.where(src == "wt", lW[np.minimum(idx, len(lW) - 1)], l1[np.minimum(idx, len(l1) - 1)])


def is_e125(args) -> bool:
    return getattr(args, "recipe", "e126") == "e125"


def e125_pairs(ZW, Z1, Zwt95, Zmab, km, counts, args, Z2=None):
    """Pares de treino/validacao como E125 (cond1 wt875->rep1, cond2 wt95->mab, cond0 wt875 e wt95).
    Em prod (Z2 dado) acrescenta cond1 wt875->rep2 com base seeds 9000 (treino) e 9500 (validacao)."""
    bag = args.bag
    tr = build_pairs(ZW, Z1, km, counts["c1"][0], bag, 1000, 1)
    va_c1 = build_pairs(ZW, Z1, km, counts["c1"][1], bag, 2000, 1)
    if Z2 is not None:
        tr += build_pairs(ZW, Z2, km, counts["c1"][0], bag, 9000, 1)
        va_c1 += build_pairs(ZW, Z2, km, counts["c1"][1], bag, 9500, 1)
    tr_c2 = build_pairs(Zwt95, Zmab, km, counts["c2"][0], bag, 3000, 2)
    va_c2 = build_pairs(Zwt95, Zmab, km, counts["c2"][1], bag, 4000, 2)
    tr_c0 = (build_pairs(ZW, ZW, km, counts["c0"][0], bag, 5000, 0, True)
             + build_pairs(Zwt95, Zwt95, km, counts["c0"][0], bag, 6000, 0, True))
    va_c0 = (build_pairs(ZW, ZW, km, counts["c0"][1], bag, 7000, 0, True)
             + build_pairs(Zwt95, Zwt95, km, counts["c0"][1], bag, 8000, 0, True))
    return tr + tr_c2 + tr_c0, va_c1 + va_c2 + va_c0


def fit_seeds(pairs_tr, pairs_va, model_seeds, args, device, ckpt_dir, feat_wt, zWT, tag):
    """Treina um modelo por seed. Retorna lista de dicts com info, gamma*, p_hat e z_hat."""
    fa = Namespace(epochs=args.max_epochs)
    gammas = GAMMAS_E125 if is_e125(args) else GAMMAS_E126
    out = []
    va_c1 = [p for p in pairs_va if p[2] == 1]
    for ms in model_seeds:
        model, info = fit_conditioned(pairs_tr, pairs_va, ms, fa, device,
                                      ckpt_dir / f"{tag}_{ms}.pt", patience=args.patience)
        gstar, gscores = select_gamma(model, va_c1, device, gammas)
        o = predict_state(model, feat_wt, 1, device)
        log(f"seed {ms}: best_epoch={info['best_epoch']} epochs={info['epochs_run']} "
            f"val={info['val_loss']:.5f} gamma*={gstar}")
        out.append({"seed": ms, "info": info, "gamma_star": gstar, "gamma_scores": gscores,
                    "p": o["proportion"], "z": o["latent_mean"]})
        del model
        gc.collect()
    return out


def encoder_setup(Xfit, args):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(args.seed)
    sub = np.vstack([X[rng.choice(len(X), min(args.max_fit, len(X)), replace=False)] for X in Xfit])
    scaler = StandardScaler().fit(sub)
    pca = PCA(LATENT, random_state=args.seed).fit(scaler.transform(sub))
    km = MiniBatchKMeans(GROUPS, random_state=args.seed, n_init=3, batch_size=4096).fit(
        pca.transform(scaler.transform(sub)))

    def encode(X):
        return np.concatenate([pca.transform(scaler.transform(X[i:i + 20000]))
                               for i in range(0, len(X), 20000)]).astype(np.float32)
    return scaler, pca, km, encode


def mask_arms_inputs(p, zWT, pca, scaler, ctx):
    """Composicao com mascara (b2) e deslocamentos T_mask a partir de (p, z) para um gamma dado."""
    K = GROUPS
    shared_mask = ctx["source_w"]  # p_hat do softmax e sempre > 0 -> shared_mask_of = source_w
    ko_only_mask = (~ctx["source_w"]) & (ctx["nK"] >= ctx["mc"])
    comp = b2_composition(p, ctx["pW"], shared_mask, ko_only_mask, ctx["lin"])
    return comp, K


def tmask_shift(gamma, z, zWT, pca, scaler, ctx):
    dgene = latent_to_gene_shift(z - zWT, pca, scaler)
    is_meso, source_w, dhat = ctx["is_meso"], ctx["source_w"], ctx["dhat"]
    return [gamma * dgene[k] if (source_w[k] and not is_meso[k]) else
            (dhat[k] if (source_w[k] and is_meso[k]) else None) for k in range(GROUPS)]


def make_ctx(XW, lW, XK, lK, lin, mc, lam_gain):
    nW, muW = cluster_stats(XW, lW, GROUPS)
    nK, muK = cluster_stats(XK, lK, GROUPS)
    source_w = nW >= mc
    shared_real = source_w & (nK >= mc)
    d = np.where(shared_real[:, None], muK - muW, 0.0)
    fit_mask = shared_real & np.isin(lin, ("nao_meso", "excl"))
    a, b, _ = fit_gain(d, muW, nK, fit_mask, lam_gain)
    return {"nW": nW, "nK": nK, "muW": muW, "pW": nW / nW.sum(), "pK": nK / nK.sum(), "source_w": source_w,
            "lin": lin, "is_meso": np.isin(lin, MESO), "dhat": predict_gain(a, b, muW), "mc": mc,
            "fit_clusters": int(fit_mask.sum()), "ko_only": int(((~source_w) & (nK >= mc)).sum())}


def out_dirs(args, mode):
    base = Path(args.out_dir) if args.out_dir else Path("outputs/t3/E126_quick" if args.quick else "outputs/t3/E126")
    name = f"{mode}_e125" if is_e125(args) else mode
    if getattr(args, "tag", ""):
        name += "_" + args.tag
    out = base / name
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    return out


def apply_quick(args):
    if is_e125(args):  # treino como E125: 250 epocas, paciencia 25
        args.max_epochs, args.patience = EPOCHS_E125, PATIENCE_E125
    if args.quick:
        args.model_seeds, args.bag, args.max_epochs, args.n, args.max_fit = args.model_seeds[:1], 512, 20, 1500, 5000
        counts = {"c1": (8, 2), "c0": (8, 2)}
        return {**counts, "c2": (8, 2)} if is_e125(args) else counts
    counts = {"c1": (64, 8), "c0": (32, 4)}
    return {**counts, "c2": (64, 8)} if is_e125(args) else counts


# ----------------------------------------------------------------------- val
def run_val(args):
    counts = apply_quick(args)
    out = out_dirs(args, "val")
    root, mc = Path.cwd(), args.min_cells
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    e125 = is_e125(args)
    used = ("wt875", "gata4_1", "gata4_2") + (("wt95", "mab") if e125 else ())
    res = {"config": {**vars(args), "device": device, "pairs": counts,
                      "gammas": GAMMAS_E125 if e125 else GAMMAS_E126,
                      "lam_gain": LAM_GAIN, "files": {k: FILES[k] for k in used}, "anchors": ANCHORS_GATA4},
           "sha256": {k: sha256_file(root / FILES[k]) for k in used}}
    Xs, cts = {}, {}
    for k in used:
        Xs[k], cts[k], _ = load(root, k)
        log(f"carregado {k} {Xs[k].shape}")
    XW, X1, X2 = Xs["wt875"], Xs["gata4_1"], Xs["gata4_2"]
    scaler, pca, km, encode = encoder_setup([XW, X1, Xs["wt95"], Xs["mab"]] if e125 else [XW, X1], args)
    log("encoder + kmeans ok (" + ("wt875 + gata4_1 + wt95 + mab" if e125 else "wt875 + gata4_1") + "; sem rep2)")
    ZW, Z1 = encode(XW), encode(X1)
    lW, l1, l2 = km.predict(ZW), km.predict(Z1), km.predict(encode(X2))
    lin, _, _ = cluster_lineage(cts["wt875"], lW, GROUPS)
    ctx = make_ctx(XW, lW, X1, l1, lin, mc, LAM_GAIN)
    p2 = np.bincount(l2, minlength=GROUPS) / len(l2)
    log(f"source_w={int(ctx['source_w'].sum())} ko_only={ctx['ko_only']} fit_clusters={ctx['fit_clusters']}")

    if e125:
        tr, va = e125_pairs(ZW, Z1, encode(Xs["wt95"]), encode(Xs["mab"]), km, counts, args)
    else:
        tr = build_pairs(ZW, Z1, km, counts["c1"][0], args.bag, 1000, 1)
        va = build_pairs(ZW, Z1, km, counts["c1"][1], args.bag, 2000, 1)
        tr += build_pairs(ZW, ZW, km, counts["c0"][0], args.bag, 5000, 0, True)
        va += build_pairs(ZW, ZW, km, counts["c0"][1], args.bag, 7000, 0, True)
    st_wt, feat_wt, _ = group_state(ZW, km)
    zWT = st_wt["latent_mean"].astype(np.float64)
    fits = fit_seeds(tr, va, args.model_seeds, args, device, out / "checkpoints", feat_wt, zWT, "val")
    res["models"] = {str(f["seed"]): {**f["info"], "gamma_star": f["gamma_star"], "gamma_val_loss": f["gamma_scores"]}
                     for f in fits}
    gamma_ens = float(np.mean([f["gamma_star"] for f in fits]))
    p_ens, z_ens = ensemble_state([f["p"] for f in fits], [f["z"] for f in fits])
    res["gamma_ensemble"] = gamma_ens
    log(f"gamma ensemble = {gamma_ens:.4f}")

    def build(p, z, gamma, replace, shifts=True):
        comp, _ = mask_arms_inputs(p, zWT, pca, scaler, ctx)
        sh = tmask_shift(gamma, z, zWT, pca, scaler, ctx) if shifts else None
        if replace:
            return decode(comp, XW, lW, X1, l1, sh, args.n, args.draw_seed, mc), comp
        return decode_nr(comp, XW, lW, X1, l1, sh, args.n, args.draw_seed, mc)[0], comp

    arms, comps = {}, {}
    arms["T_mask_ens"], comps["T_mask_ens"] = build(p_ens, z_ens, gamma_ens, False)
    arms["T_mask_ens_renorm"] = renormalize_cp10k(arms["T_mask_ens"])
    arms["T_mask_ens_rep"], _ = build(p_ens, z_ens, gamma_ens, True)
    for f in fits:
        arms[f"T_mask_s{f['seed']}"], _ = build(f["p"], f["z"], f["gamma_star"], False)
    arms["T_cmask_ens"], comps["T_cmask_ens"] = build(p_ens, z_ens, gamma_ens, False, shifts=False)
    res["arms"] = {}
    for arm, P in arms.items():
        assert P.dtype == np.float32 and P.shape == (args.n, 500) and (P >= 0).all() and np.isfinite(P).all()
        m = metrics_panel(P, X2, XW, seed=args.seed)
        tot, sk = total_score(m, ANCHORS_GATA4)
        res["arms"][arm] = {"metrics": m, "total": tot, "skills": sk, "cp10k_med": cp10k_median(P)}
        log(f"{arm} total={tot:.2f} cp10k_med={res['arms'][arm]['cp10k_med']:.1f}")
    res["elapsed_s"] = time.time() - t0
    tm = res["arms"]["T_mask_ens"]["total"]
    tr_ = res["arms"]["T_mask_ens_renorm"]["total"]
    res["criteria"] = {f"T_mask_ens >= {CRIT_THRESHOLD}": [tm, bool(tm >= CRIT_THRESHOLD)],
                       "T_mask_ens_renorm >= T_mask_ens - 0.5": [tr_, bool(tr_ >= tm - 0.5)]}
    res["composition"] = {"WT": lin_p(ctx["pW"], lin), "rep1": lin_p(ctx["pK"], lin),
                          "p_hat_ens": lineage_mass(p_ens, lin), "rep2_diag": lin_p(p2, lin),
                          "T_cmask_ens_p": lin_p(comps["T_cmask_ens"], lin)}

    md = ["# E126 val: T3 ensemble + sem reposicao\n",
          f"seed={args.seed} n={args.n} model_seeds={args.model_seeds} draw_seed={args.draw_seed} "
          f"bag={args.bag} max_epochs={args.max_epochs} patience={args.patience} quick={args.quick} "
          f"recipe={args.recipe}\n",
          "Referencias: E125 T_mask 75.12; E124 B2x 69.66; B3c 71.85\n",
          "| braco | total | de_score | de_direction | severity_slope | mmd_u | variogram | cp10k_med |",
          "|---|---|---|---|---|---|---|---|"]
    for arm, r in res["arms"].items():
        md.append(f"| {arm} | {r['total']:.2f} | " + " | ".join(f"{r['metrics'][k]:.5f}" for k in RAW)
                  + f" | {r['cp10k_med']:.1f} |")
    md += ["\n## Modelos\n", "| seed | best_epoch | epocas | val_loss | gamma* | val latente por gamma |", "|---|---|---|---|---|---|"]
    for s, v in res["models"].items():
        md.append(f"| {s} | {v['best_epoch']} | {v['epochs_run']} | {v['val_loss']:.5f} | {v['gamma_star']} | "
                  + ", ".join(f"{g}: {x:.4f}" for g, x in v["gamma_val_loss"].items()) + " |")
    md.append(f"\ngamma do ensemble (media dos gamma*): {gamma_ens:.4f}")
    md += ["\n## Criterio\n"] + [f"- {k}: valor={v[0]:.2f} -> {'ATENDIDO' if v[1] else 'NAO atendido'}"
                                  for k, v in res["criteria"].items()]
    md += ["\n## Composicao por linhagem\n", "| fonte | " + " | ".join(LINEAGES) + " |", "|---|---|---|---|---|"]
    for k, v in res["composition"].items():
        md.append(f"| {k} | " + " | ".join(f"{v[L]:.3f}" for L in LINEAGES) + " |")
    md.append(f"\nTempo: {res['elapsed_s']:.0f}s")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)


# ---------------------------------------------------------------------- prod
def save_candidate(path, X, coords, genes, uns):
    import anndata as ad
    adata = ad.AnnData(X=np.asarray(X, dtype=np.float32), var={"gene": list(genes)})
    adata.var_names = list(genes)
    adata.obs_names = [f"cell_{i}" for i in range(len(X))]
    adata.obsm["spatial_3D"] = np.asarray(coords, dtype=np.float32)
    adata.uns["E126"] = uns
    contract = validate_task2_output(adata, genes, min_cells=1000, max_cells=7449)
    assert adata.var_names.is_unique and adata.obs_names.is_unique
    assert list(adata.var_names) == list(genes), "ordem de genes difere do painel"
    assert np.isfinite(adata.X).all() and (adata.X >= 0).all() and adata.X.dtype == np.float32
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression="gzip")
    return contract


def run_prod(args):
    import veckit
    counts = apply_quick(args)
    out = out_dirs(args, "prod")
    root, mc = Path.cwd(), args.min_cells
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    panel = [g.strip() for g in (root / PANEL).read_text().splitlines() if g.strip()]
    e125 = is_e125(args)
    used = ("wt875", "gata4_1", "gata4_2") + (("wt95", "mab") if e125 else ())
    res = {"config": {**vars(args), "device": device, "pairs": counts, "lam_gain": LAM_GAIN,
                      "files": {k: FILES[k] for k in used}},
           "sha256": {k: sha256_file(root / FILES[k]) for k in used}}
    Xs, cts, genes0 = {}, {}, None
    for k in used:
        Xs[k], cts[k], g = load(root, k)
        genes0 = genes0 or g
        assert g == genes0
        log(f"carregado {k} {Xs[k].shape}")
    assert genes0 == panel, "ordem de genes dos dados difere do painel T3"
    XW, X1, X2 = Xs["wt875"], Xs["gata4_1"], Xs["gata4_2"]
    cW = read_coords(root / FILES["wt875"])
    cK = np.vstack([read_coords(root / FILES["gata4_1"]), read_coords(root / FILES["gata4_2"])])
    XK = np.vstack([X1, X2])
    assert len(cW) == len(XW) and len(cK) == len(XK)

    scaler, pca, km, encode = encoder_setup([XW, X1, X2, Xs["wt95"], Xs["mab"]] if e125 else [XW, X1, X2], args)
    log("encoder + kmeans ok (" + ("wt875 + rep1 + rep2 + wt95 + mab" if e125 else "wt875 + rep1 + rep2") + ")")
    ZW, Z1, Z2 = encode(XW), encode(X1), encode(X2)
    lW, l1, l2 = km.predict(ZW), km.predict(Z1), km.predict(Z2)
    lK = np.concatenate([l1, l2])
    lin, _, _ = cluster_lineage(cts["wt875"], lW, GROUPS)
    ctx = make_ctx(XW, lW, XK, lK, lin, mc, LAM_GAIN)
    log(f"source_w={int(ctx['source_w'].sum())} ko_only={ctx['ko_only']} fit_clusters={ctx['fit_clusters']}")

    if e125:
        tr, va = e125_pairs(ZW, Z1, encode(Xs["wt95"]), encode(Xs["mab"]), km, counts, args, Z2=Z2)
    else:
        tr = (build_pairs(ZW, Z1, km, counts["c1"][0], args.bag, 1000, 1)
              + build_pairs(ZW, Z2, km, counts["c1"][0], args.bag, 1100, 1)
              + build_pairs(ZW, ZW, km, counts["c0"][0], args.bag, 5000, 0, True))
        va = (build_pairs(ZW, Z1, km, counts["c1"][1], args.bag, 2000, 1)
              + build_pairs(ZW, Z2, km, counts["c1"][1], args.bag, 2100, 1)
              + build_pairs(ZW, ZW, km, counts["c0"][1], args.bag, 7000, 0, True))
    st_wt, feat_wt, _ = group_state(ZW, km)
    zWT = st_wt["latent_mean"].astype(np.float64)
    fits = fit_seeds(tr, va, args.model_seeds, args, device, out / "checkpoints", feat_wt, zWT, "prod")
    res["models"] = {str(f["seed"]): {**f["info"], "gamma_star": f["gamma_star"], "gamma_val_loss": f["gamma_scores"]}
                     for f in fits}
    p_ens, z_ens = ensemble_state([f["p"] for f in fits], [f["z"] for f in fits])
    comp, _ = mask_arms_inputs(p_ens, zWT, pca, scaler, ctx)
    res["gamma_used"] = args.gamma
    log(f"gamma usado = {args.gamma}")

    cands = {}
    sh = tmask_shift(args.gamma, z_ens, zWT, pca, scaler, ctx)
    cands["A"] = decode_nr(comp, XW, lW, XK, lK, sh, args.n, args.draw_seed, mc)
    if args.renorm_a:
        cands["A"] = (renormalize_cp10k(cands["A"][0]), cands["A"][1], cands["A"][2])
    plin = tuple(x.strip() for x in args.prior_lineages.split(",") if x.strip())
    bad = [x for x in plin if x not in LINEAGES]
    if bad:
        raise ValueError(f"linhagens invalidas em --prior-lineages: {bad}")
    res["prior_lineages"] = list(plin)
    # B: composicao com mascara, sem desvios, + prior
    prior = None
    if args.prior and Path(args.prior).exists():
        prior = json.loads(Path(args.prior).read_text())
    else:
        log(f"candidata B ignorada: prior ausente ({args.prior}); A e produzida normalmente")
    if prior is not None:
        XB, idxB, srcB = decode_nr(comp, XW, lW, XK, lK, None, args.n, args.draw_seed, mc)
        gB = group_of(idxB, srcB, lW, lK)
        XB = apply_prior_multipliers(XB, np.isin(lin[gB], plin), panel, prior)
        if args.renorm_b:
            XB = renormalize_cp10k(XB)
        cands["B"] = (XB, idxB, srcB)

    manifest = {"panel_sha256": sha256_file(root / PANEL), "files": {}}
    res["candidates"] = {}
    for name, (X, idx, src) in cands.items():
        g = group_of(idx, src, lW, lK)
        coords = np.where((src == "wt")[:, None], cW[np.minimum(idx, len(cW) - 1)],
                          cK[np.minimum(idx, len(cK) - 1)]).astype(np.float32)
        uns = {"experiment": "E126", "candidate": name, "n": int(args.n), "gamma": float(args.gamma),
               "model_seeds": ",".join(map(str, args.model_seeds)), "draw_seed": int(args.draw_seed),
               "seed": int(args.seed), "prior": str(args.prior) if name == "B" else "none",
               "prior_lineages": ",".join(plin) if name == "B" else "none",
               "renorm": bool(args.renorm_a if name == "A" else args.renorm_b),
               "recipe": "ensemble T_mask, sem reposicao" if name == "A" else "composicao mascarada + prior"}
        if e125:
            uns["recipe_flag"] = "e125"
        path = out / f"t3_bcatenin_{name}.h5ad"
        contract = save_candidate(path, X, coords, panel, uns)
        log(f"candidata {name} salva em {path}: {contract['shape']}")
        sc = veckit.score(task="T3", input=str(path), target=str(root / TARGET), wt=str(root / WT_FILE))
        manifest["files"][path.name] = sha256_file(path)
        res["candidates"][name] = {
            "contract": contract, "veckit_in_sample_sanity_only": json.loads(json.dumps(sc, default=float)),
            "composition_cells": lineage_comp(g, lin),
            "n_wt_cells": int((src == "wt").sum()), "n_ko_cells": int((src == "ko").sum()),
            "cp10k_med": cp10k_median(X)}
        if prior is not None:
            res["candidates"][name]["sanidade"] = sanity_table(X, XW, panel, prior)
        log(f"veckit.score (in-sample, so checagem) {name}: carregou")
    res["composition_ref"] = {"WT": lin_p(ctx["pW"], lin), "Gata4_pooled": lin_p(ctx["pK"], lin),
                              "p_hat_ens": lineage_mass(p_ens, lin)}
    res["manifest"] = manifest
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    res["elapsed_s"] = time.time() - t0
    md = ["# E126 prod: candidatas T3\n",
          f"seed={args.seed} n={args.n} gamma={args.gamma} model_seeds={args.model_seeds} draw_seed={args.draw_seed} "
          f"bag={args.bag} max_epochs={args.max_epochs} patience={args.patience} quick={args.quick} "
          f"recipe={args.recipe}\n",
          "| modelo | best_epoch | epocas | val_loss | gamma* |", "|---|---|---|---|---|"]
    for s, v in res["models"].items():
        md.append(f"| {s} | {v['best_epoch']} | {v['epochs_run']} | {v['val_loss']:.5f} | {v['gamma_star']} |")
    md += ["\n## Composicao por linhagem\n", "| fonte | " + " | ".join(LINEAGES) + " |", "|---|---|---|---|---|"]
    rows = dict(res["composition_ref"])
    rows.update({f"cand_{k}": v["composition_cells"] for k, v in res["candidates"].items()})
    for k, v in rows.items():
        md.append(f"| {k} | " + " | ".join(f"{v[L]:.3f}" for L in LINEAGES) + " |")
    if prior is not None:
        md += [f"\n## Sanidade B (prior_lineages={','.join(plin)})\n",
               "Delta de pseudobulk (media log) candidata - media de todas as celulas wt875.\n",
               "| gene | dir prior | delta A | delta B | A discorda | B discorda |", "|---|---|---|---|---|---|"]
        sa, sb = (res["candidates"][k].get("sanidade", {}) for k in ("A", "B"))
        for g in sb:
            md.append(f"| {g} | {sb[g]['dir']} | {sa[g]['delta']:.4f} | {sb[g]['delta']:.4f} | "
                      f"{'SIM' if sa[g]['disagrees'] else 'nao'} | {'SIM' if sb[g]['disagrees'] else 'nao'} |")
        md.append(f"\ncp10k_med: " + ", ".join(f"{k}={v['cp10k_med']:.1f}" for k, v in res["candidates"].items()))
    md += ["\n## Checagem veckit (in-sample, SO carregamento; nao e nota valida)\n"]
    for k, v in res["candidates"].items():
        md.append(f"- {k}: {json.dumps(v['veckit_in_sample_sanity_only'])[:400]}")
    md += ["\n## SHA-256\n"] + [f"- {k}: {v}" for k, v in manifest["files"].items()]
    md.append(f"\nTempo: {res['elapsed_s']:.0f}s")
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for m in ("val", "prod"):
        sp = sub.add_parser(m)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--model-seeds", type=int, nargs="+", default=[53, 54, 55])
        sp.add_argument("--n", type=int, default=7400)
        sp.add_argument("--draw-seed", type=int, default=42)
        sp.add_argument("--bag", type=int, default=2048)
        sp.add_argument("--max-epochs", type=int, default=1000)
        sp.add_argument("--patience", type=int, default=50)
        sp.add_argument("--min-cells", type=int, default=20)
        sp.add_argument("--max-fit", type=int, default=20000)
        sp.add_argument("--out-dir", default=None)
        sp.add_argument("--quick", action="store_true")
        sp.add_argument("--tag", default="", help="sufixo do diretorio de saida")
        sp.add_argument("--recipe", choices=("e126", "e125"), default="e126",
                        help="e126 (padrao) ou e125: treino/encoder/pares/gammas como E125, decodificacao E126")
        if m == "prod":
            sp.add_argument("--gamma", type=float, required=True)
            sp.add_argument("--prior", default=None)
            sp.add_argument("--renorm-a", action="store_true", help="renormaliza A para CP10k antes de salvar")
            sp.add_argument("--renorm-b", action="store_true", help="renormaliza B para CP10k apos o prior")
            sp.add_argument("--prior-lineages", default="meso_card,meso_outro",
                            help="linhagens (virgula) que recebem os multiplicadores do prior em B")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    (run_val if args.mode == "val" else run_prod)(args)


if __name__ == "__main__":
    main()
