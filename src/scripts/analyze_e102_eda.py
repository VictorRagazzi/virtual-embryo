"""E102: análise exploratória (só leitura) de tipos celulares, conjuntos de genes-marcadores e grupos K-means.

Partes:
  1. composição por grupo biológico (mapa editável `e102_celltype_groups.csv`) nos estágios reais E8.5–E10.5
     (rótulos oficiais) e nas previsões (rótulo fino pelo kNN do E094), com todas as células e renormalizado sem
     tecido ao redor;
  2. conjuntos de genes (`e102_gene_sets.csv`): expressão média e fração de células que expressam, por grupo
     biológico × população; métricas de vazamento (massa fora dos grupos donos; aumento E10.5 real → previsto fora
     dos donos) e tabela de "lugares estranhos";
  3. grupos K-means (32) do pipeline do E075 sobre o pool E10.5 real (fonte do rollout de produção): pureza/entropia
     em grupos biológicos e teste da hipótese "grupos mistos com sangue propagam a hemoglobina para outros tipos"
     com a mudança decodificada por célula no passo 1 (e no passo 2, com rótulos do kNN) da receita E101
     (γ 1,5/1,5, gate all fator 0,2, fator dentro do sangue 0,3; seed 42). A saída de cada passo refeito é comparada
     bit a bit com o arquivo do E101.

Nenhum arquivo existente é alterado. Medida por célula: cp10k do conjunto = soma de expm1(X) nos genes do conjunto
(os dados são log1p de cp10k); "expressão" = média de log1p(cp10k do conjunto); "expressa" = algum gene do conjunto > 0.

    uv run --no-sync python -m src.scripts.analyze_e102_eda                 # partes 1, 2 e 3
    uv run --no-sync python -m src.scripts.analyze_e102_eda --parts 1 2     # sem reconstruir o pipeline
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PT = Path("outputs/population_transformer")
REAL = {"E8.5": "data/E85.h5ad", "E9.5": "data/E95.h5ad", "E10.5": "data/E105.h5ad"}
PRED = {
    "E11.5 prev (E101)": PT / "E101/gen10k_f0.2_in0.3/e11_5_pred_10000.h5ad",
    "E12.5 pool E101 (antes do sorteio)": PT / "E101/gen10k_f0.2_in0.3/e12_5_rollout_small_zero_0_10000.h5ad",
    "E12.5 1a sub (E080, 68,93)": PT / "E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad",
    "E12.5 cand E101b": PT / "E101/arms/f0.2_in0.3_sangue15_bc0.1/e12_5_f0.2_in0.3_sangue15_bc0.1_1500.h5ad",
    "E12.5 E094 (ref. antiga)": PT / "E094/e12_5_mid15_knnfull_cut03_1500.h5ad",
}
GROUP_ORDER = ("cardiomiocitos", "progenitores_cardiacos", "endocardio_valvar", "endotelio_vascular",
               "epicardio_pericardio", "crista_neural", "mesoderme_nao_cardiaco", "sangue_eritroide", "macrofagos",
               "endoderme", "ectoderme_neural")
MIN_CELLS = 20  # células mínimas por (grupo, população) para reportar médias


# ----------------------------------------------------------------------------- funções puras (testadas)
def load_group_map(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if df["celltype"].duplicated().any():
        raise ValueError("celltype duplicado no mapa de grupos")
    df["ao_redor"] = df["ao_redor"].astype(int).astype(bool)
    return df.set_index("celltype")


def map_labels(labels, gmap: pd.DataFrame):
    """rótulo fino -> (grupo, ao_redor); rótulo fora do mapa -> erro."""
    labels = np.asarray(labels, dtype=str)
    missing = sorted(set(labels) - set(gmap.index))
    if missing:
        raise ValueError(f"rótulos fora do mapa de grupos: {missing}")
    return gmap.loc[labels, "grupo"].to_numpy(str), gmap.loc[labels, "ao_redor"].to_numpy(bool)


def resolve_gene_sets(path, genes) -> dict:
    """{nome: {"idx", "genes", "ausentes", "donos"}}; entradas que começam com ^ são regex."""
    pos = {g: i for i, g in enumerate(genes)}
    out = {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        idx, found, missing = [], [], []
        for tok in row["genes"].split():
            if tok.startswith("^"):
                hits = [i for i, g in enumerate(genes) if re.match(tok, g)]
                idx += hits; found += [genes[i] for i in hits]
                if not hits: missing.append(tok)
            elif tok in pos:
                idx.append(pos[tok]); found.append(tok)
            else:
                missing.append(tok)
        out[row["conjunto"]] = {"idx": np.array(sorted(set(idx)), dtype=np.int64), "genes": found,
                                "ausentes": missing, "donos": tuple(row["donos"].split())}
    return out


def set_cp10k(X, sets: dict, chunk: int = 1000):
    """Por célula: cp10k do conjunto (soma de expm1), algum gene > 0, e total da célula. X em log1p(cp10k)."""
    n = X.shape[0]; names = list(sets)
    val = np.zeros((n, len(names))); det = np.zeros((n, len(names)), bool); tot = np.zeros(n); ngenes = np.zeros(n)
    for s in range(0, n, chunk):
        x = np.asarray(X[s:s + chunk], dtype=np.float64)
        u = np.expm1(x); tot[s:s + chunk] = u.sum(1); ngenes[s:s + chunk] = (x > 0).sum(1)
        for j, k in enumerate(names):
            ii = sets[k]["idx"]
            val[s:s + chunk, j] = u[:, ii].sum(1); det[s:s + chunk, j] = (x[:, ii] > 0).any(1)
    return val, det, tot, ngenes


def composition(groups, order=GROUP_ORDER, keep=None) -> pd.Series:
    """% por grupo; `keep` (máscara) restringe as células antes de renormalizar."""
    g = pd.Series(np.asarray(groups, dtype=str))
    if keep is not None: g = g[np.asarray(keep, bool)]
    return (g.value_counts(normalize=True).reindex(list(order)).fillna(0.0) * 100)


def leak_mass(values, groups, owners) -> float:
    """Fração da massa (soma de cp10k do conjunto) que cai em células fora dos grupos donos."""
    values = np.asarray(values, float); out = ~np.isin(np.asarray(groups, str), list(owners))
    tot = values.sum()
    return float(values[out].sum() / tot) if tot > 0 else float("nan")


def leak_ratio(values, groups, owners) -> float:
    """Média do conjunto fora dos donos / média dentro (independe da composição)."""
    values = np.asarray(values, float); out = ~np.isin(np.asarray(groups, str), list(owners))
    if out.all() or (~out).all(): return float("nan")
    inside = values[~out].mean()
    return float(values[out].mean() / inside) if inside > 0 else float("nan")


def increase_leak(ref_mean: dict, pred_mean: dict, pred_weight: dict, owners) -> float:
    """Fração do aumento positivo (Σ_g w_g·max(Δ_g,0), Δ = média prevista − média de referência por grupo) que cai
    fora dos donos; só grupos presentes nas duas populações."""
    common = [g for g in pred_mean if g in ref_mean]
    inc = {g: pred_weight[g] * max(pred_mean[g] - ref_mean[g], 0.0) for g in common}
    tot = sum(inc.values())
    return float(sum(v for g, v in inc.items() if g not in owners) / tot) if tot > 0 else float("nan")


def purity_entropy(counts) -> tuple[np.ndarray, np.ndarray]:
    """Linhas = grupos K-means, colunas = grupos biológicos: pureza (fração do maior) e entropia (bits)."""
    c = np.asarray(counts, float); n = c.sum(1, keepdims=True)
    p = np.divide(c, n, out=np.zeros_like(c), where=n > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log2(p), 0.0).sum(1)
    return p.max(1), h


def weighted_corr(x, y, w) -> float:
    x, y, w = (np.asarray(v, float) for v in (x, y, w)); w = w / w.sum()
    mx, my = (w * x).sum(), (w * y).sum()
    cov = (w * (x - mx) * (y - my)).sum()
    return float(cov / np.sqrt((w * (x - mx) ** 2).sum() * (w * (y - my) ** 2).sum()))


# ----------------------------------------------------------------------------- leitura
def read_real(path, n, seed):
    from src.scripts.score_local import _genes_h5, _ler_linhas
    n_obs, genes = _genes_h5(path)
    idx = np.sort(np.random.default_rng(seed).choice(n_obs, min(n, n_obs), replace=False))
    lab = ad.read_h5ad(path, backed="r").obs["celltype"].to_numpy(str)[idx]
    return _ler_linhas(path, idx), lab, genes


def read_pred(path, n, seed):
    a = ad.read_h5ad(path, backed="r")
    idx = np.arange(a.n_obs) if a.n_obs <= n else np.sort(np.random.default_rng(seed).choice(a.n_obs, n, replace=False))
    X = a.X[idx] if len(idx) < a.n_obs else a.X[:]
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    gid = a.obs["group_id"].to_numpy(str)[idx] if "group_id" in a.obs else None
    genes = a.var_names.to_numpy(str); a.file.close()
    return X.astype(np.float32), gid, genes


# ----------------------------------------------------------------------------- partes 1 e 2
def parts12(args, gmap, sets, genes, out, log):
    clf = joblib.load(PT / "E094/knn_full.joblib"); classifier = clf["classifier"]
    assert list(clf["genes_oficiais"]) == list(genes)
    names = list(sets); cells = []
    pops = [(k, "real", v) for k, v in REAL.items()] + [(k, "pred", v) for k, v in PRED.items()]
    for pop, kind, path in pops:
        if kind == "real":
            X, lab, g = read_real(path, args.n_real, args.seed)
        else:
            if not Path(path).exists(): log(f"AUSENTE {path}"); continue
            X, _, g = read_pred(path, args.n_pred, args.seed)
            lab = np.asarray(classifier.predict(X), str)
        assert list(g) == list(genes), f"ordem de genes diferente em {path}"
        grp, sur = map_labels(lab, gmap)
        val, det, tot, ng = set_cp10k(X, sets)
        df = pd.DataFrame(val, columns=[f"cp10k_{k}" for k in names])
        df[[f"det_{k}" for k in names]] = det
        df.insert(0, "pop", pop); df.insert(1, "celltype", lab); df.insert(2, "grupo", grp); df.insert(3, "ao_redor", sur)
        df["total"] = tot; df["genes_cel"] = ng
        cells.append(df); log(f"{pop}: {X.shape} lido e medido"); del X
    cells = pd.concat(cells, ignore_index=True)
    cells.to_csv(out / "celulas.csv.gz", index=False)
    pop_order = list(dict.fromkeys(cells["pop"]))
    res = {"populacoes": pop_order}

    # ---- parte 1: composição
    comp_all = pd.DataFrame({p: composition(cells.loc[cells["pop"] == p, "grupo"]) for p in pop_order})
    comp_core = pd.DataFrame({p: composition(cells.loc[cells["pop"] == p, "grupo"], keep=~cells.loc[cells["pop"] == p, "ao_redor"])
                              for p in pop_order}).drop(index=[g for g in GROUP_ORDER if g in set(gmap.loc[gmap["ao_redor"], "grupo"])])
    comp_all.round(2).to_csv(out / "composicao_todas.csv"); comp_core.round(2).to_csv(out / "composicao_sem_ao_redor.csv")
    fine = cells.groupby("pop")["celltype"].value_counts(normalize=True).unstack(0).reindex(columns=pop_order).fillna(0) * 100
    fine.round(2).to_csv(out / "composicao_celltype.csv")
    res["pct_ao_redor"] = {p: float(100 * cells.loc[cells["pop"] == p, "ao_redor"].mean()) for p in pop_order}

    # ---- parte 2: conjuntos por grupo × população
    cells_l = cells.copy()
    for k in names: cells_l[f"log_{k}"] = np.log1p(cells_l[f"cp10k_{k}"])
    gb = cells_l.groupby(["pop", "grupo"])
    nmat = gb.size().unstack(0).reindex(index=list(GROUP_ORDER), columns=pop_order)
    nmat.to_csv(out / "n_por_grupo.csv")
    expr, frac, cpm = {}, {}, {}
    for k in names:
        e = gb[f"log_{k}"].mean().unstack(0).reindex(index=list(GROUP_ORDER), columns=pop_order)
        f = gb[f"det_{k}"].mean().unstack(0).reindex(index=list(GROUP_ORDER), columns=pop_order)
        c = gb[f"cp10k_{k}"].mean().unstack(0).reindex(index=list(GROUP_ORDER), columns=pop_order)
        mask = ~(nmat >= MIN_CELLS)
        expr[k], frac[k], cpm[k] = e.mask(mask), f.mask(mask), c.mask(mask)
    pd.concat({k: v for k, v in expr.items()}).round(4).to_csv(out / "conjuntos_expr_log1p.csv")
    pd.concat({k: v for k, v in frac.items()}).round(4).to_csv(out / "conjuntos_frac_expressa.csv")
    pd.concat({k: v for k, v in cpm.items()}).round(4).to_csv(out / "conjuntos_cp10k_medio.csv")

    # especificidade nos reais (para conferir os donos): média de cp10k por grupo nos três estágios reais
    real_cells = cells_l[cells_l["pop"].isin(list(REAL))]
    spec = real_cells.groupby("grupo")[[f"cp10k_{k}" for k in names]].mean().reindex(list(GROUP_ORDER))
    spec.columns = names; spec.round(3).to_csv(out / "especificidade_reais_cp10k.csv")
    res["dono_e_o_maior_nos_reais"] = {k: (spec[k].idxmax() in sets[k]["donos"]) if sets[k]["donos"] else None for k in names}

    # vazamento
    leak = {}
    ref = "E10.5"
    for k in names:
        own = sets[k]["donos"]
        if not own: continue
        row = {}
        for p in pop_order:
            m = cells["pop"] == p
            v, g = cells.loc[m, f"cp10k_{k}"].to_numpy(), cells.loc[m, "grupo"].to_numpy()
            row[p] = {"massa_fora": leak_mass(v, g, own), "razao_fora_dentro": leak_ratio(v, g, own)}
            if p != ref and ref in pop_order and p not in REAL:
                pm = cpm[k][p].dropna().to_dict(); rm = cpm[k][ref].dropna().to_dict()
                w = (nmat[p] / nmat[p].sum()).fillna(0).to_dict()
                row[p]["aumento_fora_vs_E10.5"] = increase_leak(rm, pm, w, own)
        leak[k] = row
    res["vazamento"] = leak
    rows = []
    for k, row in leak.items():
        for p, d in row.items(): rows.append({"conjunto": k, "pop": p, **d})
    pd.DataFrame(rows).round(4).to_csv(out / "vazamento.csv", index=False)

    # lugares estranhos: grupo não dono com aumento grande vs E10.5 real
    odd = []
    for k in names:
        own = sets[k]["donos"]
        if not own: continue
        for p in pop_order:
            if p in REAL: continue
            for g in GROUP_ORDER:
                if g in own: continue
                a, b = cpm[k].loc[g, ref], cpm[k].loc[g, p]
                if np.isnan(a) or np.isnan(b): continue
                dono_ref = np.nanmax([cpm[k].loc[o, ref] for o in own if o in cpm[k].index])
                odd.append({"conjunto": k, "pop": p, "grupo": g, "cp10k_E10.5": a, "cp10k_prev": b,
                            "razao": (b + .5) / (a + .5), "cp10k_dono_E10.5": dono_ref,
                            "prev_sobre_dono": b / dono_ref if dono_ref > 0 else np.nan,
                            "n_prev": int(nmat.loc[g, p])})
    odd = pd.DataFrame(odd).sort_values("razao", ascending=False)
    odd.round(3).to_csv(out / "lugares_estranhos.csv", index=False)
    res["lugares_estranhos_top"] = odd[(odd["razao"] >= 2) & (odd["cp10k_prev"] >= 5)].head(30).round(3).to_dict("records")

    # genes por célula e globina ≥5% (referências do E086/E099)
    res["por_pop"] = {}
    for p in pop_order:
        m = cells["pop"] == p
        share = cells.loc[m, "cp10k_globinas"] / cells.loc[m, "total"]
        res["por_pop"][p] = {"n": int(m.sum()), "genes_cel_mediana": float(cells.loc[m, "genes_cel"].median()),
                             "globina_ge5pct": float(100 * (share >= .05).mean()),
                             "sangue_rotulo_pct": float(100 * (cells.loc[m, "grupo"] == "sangue_eritroide").mean()),
                             "globina_ge5pct_fora_do_sangue": float(100 * ((share >= .05) & (cells.loc[m, "grupo"] != "sangue_eritroide")).mean())}
    plots12(comp_all, comp_core, expr, frac, leak, nmat, sets, pop_order, out)
    return res


def plots12(comp_all, comp_core, expr, frac, leak, nmat, sets, pop_order, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    short = [p.replace(" (", "\n(") for p in pop_order]
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={"width_ratios": [11, 8]})
    for ax, df, title in ((axes[0], comp_all, "todas as células"), (axes[1], comp_core, "sem tecido ao redor (renormalizado)")):
        im = ax.imshow(df.to_numpy(float), cmap="Blues", aspect="auto", vmin=0)
        ax.set_xticks(range(len(pop_order)), short, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(df)), df.index, fontsize=9); ax.set_title(f"% de células por grupo — {title}", fontsize=11)
        for i in range(df.shape[0]):
            for j in range(df.shape[1]):
                v = df.iat[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                                          color="white" if v > df.to_numpy().max() * .6 else "#222")
        ax.axvline(2.5, color="#555", lw=1, ls="--")
        fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout(); fig.savefig(out / "fig_composicao.png", dpi=130); plt.close(fig)

    for tag, data, lab in (("expr", expr, "média de log1p(cp10k do conjunto)"), ("frac", frac, "fração de células que expressam")):
        names = list(data); nc = 3; nr = int(np.ceil(len(names) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(6.2 * nc, 4.3 * nr))
        for ax, k in zip(axes.ravel(), names):
            df = data[k]; im = ax.imshow(df.to_numpy(float), cmap="viridis", aspect="auto")
            ax.set_title(f"{k} (donos: {', '.join(sets[k]['donos']) or '—'})", fontsize=8)
            ax.set_xticks(range(len(pop_order)), [p.split(" (")[0] for p in pop_order], rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(df)), df.index, fontsize=7); ax.axvline(2.5, color="w", lw=1, ls="--")
            for o in sets[k]["donos"]:
                if o in df.index: ax.get_yticklabels()[list(df.index).index(o)].set_fontweight("bold")
            fig.colorbar(im, ax=ax, shrink=.8)
        for ax in axes.ravel()[len(names):]: ax.axis("off")
        fig.suptitle(f"E102 — {lab} por grupo biológico × população (vazio: <{MIN_CELLS} células; donos em negrito)", fontsize=11, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(out / f"fig_conjuntos_{tag}.png", dpi=110); plt.close(fig)

    ks = list(leak)
    for metric, lab in (("massa_fora", "fração da massa do conjunto fora dos grupos donos"),
                        ("razao_fora_dentro", "média fora dos donos / média nos donos")):
        m = pd.DataFrame({k: {p: leak[k][p][metric] for p in pop_order} for k in ks}).T
        fig, ax = plt.subplots(figsize=(11, 6))
        im = ax.imshow(m.to_numpy(float), cmap="Oranges", aspect="auto")
        ax.set_xticks(range(len(pop_order)), short, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(len(ks)), ks)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]): ax.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
        ax.axvline(2.5, color="#555", lw=1, ls="--"); ax.set_title(f"Vazamento — {lab}"); fig.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(out / f"fig_vazamento_{metric}.png", dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- parte 3
def part3(args, gmap, sets, genes, out, log):
    import torch
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.neighbors import NearestNeighbors
    from src.approaches.population_transformer.anchored import weighted_population_without_replacement
    from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
    from src.scripts.run_e029_grouped_official import group_state
    from src.scripts.run_e031_selective_activation import scale_prediction
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step

    SEED, GROUPS = 42, 32; gen = PT / "E101/gen10k_f0.2_in0.3"; cfg = json.loads((gen / "config.json").read_text())
    g1, g2 = cfg["step_gammas"]; assert cfg["prop_gammas"] is None and cfg["beta"] == 0 and cfg["erythroid_gamma"] == "none"
    seed_all(SEED, 4); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # --- reconstrução idêntica ao run_e075_rollout_e125 (como no E083)
    e85, _ = read_partition(Path("data/E85.h5ad"), (1024, 256, 2048), SEED)
    e95, _ = read_partition(Path("data/E95.h5ad"), (1024, 256, 512), SEED + 1)
    e105, _ = read_partition(Path("data/E105.h5ad"), (1024, 256, 1), SEED + 2)
    stages = [e85, e95, e105]
    stacked = np.concatenate([s[0][0] for s in stages]); variance = stacked.var(0)
    sel = np.sort(np.argpartition(variance, -512)[-512:])
    mean = stacked[:, sel].mean(0); scale = stacked[:, sel].std(0) + 1e-4; del stacked
    normalize = lambda x: ((x[:, sel] - mean) / scale).astype(np.float32)
    encoder = build_encoder("autoencoder", 256, 48, .002, .01, SEED, hidden=256, epochs=200, layers=1, noise=0.0,
                            lr=1e-3, dropout=0.0)
    encoder.fit_embedding(np.concatenate([normalize(s[0][0]) for s in stages]))
    latent = [[encoder.transform(normalize(part[0])) for part in s[:2]] for s in stages]
    encoder.fit_decoder([latent[i][0] for i in range(3)], [stages[i][0][0] for i in range(3)])
    clusterer = MiniBatchKMeans(GROUPS, random_state=SEED, n_init=5, batch_size=512).fit(
        np.concatenate([latent[i][0] for i in range(3)]))
    lab105_train = group_state(latent[2][0], clusterer)[2]
    arch = ARCHITECTURES["small"]
    model = GroupTransitionTransformer(48, GROUPS, arch["model_dim"], arch["heads"], arch["layers"], .05).to(device)
    model.load_state_dict(torch.load(PT / "E077/e075_small_checkpoint_used.pt", map_location=device, weights_only=False)["state_dict"])
    model.eval(); ids = torch.arange(GROUPS, device=device)[None]
    log("pipeline reconstruído")
    (pool105, poollab), = read_partition(Path("data/E105.h5ad"), (16667, 1, 1), SEED + 1000)[0][:1]
    sup105 = group_support_of(e105[0][0], lab105_train, GROUPS)
    gate = make_gate(genes, pool105, GATE_SETS[cfg["lineage_gate"]], cfg["lineage_gate_factor"], cfg["blood_inside_factor"])
    names = list(sets); cols = np.unique(np.concatenate([sets[k]["idx"] for k in names]))
    colpos = {k: np.searchsorted(cols, sets[k]["idx"]) for k in names}
    clf = joblib.load(PT / "E094/knn_full.joblib")["classifier"]

    def dec_cols(lat):  # = encoder.inverse_transform(lat)[:, cols]
        design = np.column_stack([lat, np.ones(len(lat), dtype=np.float32)])
        return np.maximum(design @ encoder.decoder_[:, cols], 0)

    def instrument(source, src_bio, support, n_out, gamma, ref_file, step_name):
        out_mat, out_groups, _ = rollout_step(model, encoder, normalize, clusterer, source, support, n_out, SEED, gamma, 0.0,
                                              GROUPS, device, change_gate=gate)
        ref = ad.read_h5ad(ref_file, backed="r"); ref_X = np.asarray(ref.X[:]); ref.file.close()
        identical = bool(np.array_equal(ref_X, out_mat)); del ref_X
        src_latent = encoder.transform(normalize(source))
        state, features, labels = group_state(src_latent, clusterer)
        with torch.no_grad(): raw = model(torch.tensor(features[None], device=device), ids)
        raw = {k: v[0].cpu().numpy().astype(np.float32) for k, v in raw.items()}
        pred = scale_prediction(raw, state, gamma)
        supported = pred["proportion"].copy(); supported[np.bincount(labels, minlength=GROUPS) == 0] = 0; supported /= supported.sum()
        chosen = weighted_population_without_replacement(supported, labels, n_out, SEED)
        grp = labels[chosen]
        sc = pred["latent_dispersion"][grp] / np.maximum(state["latent_dispersion"][grp], 1e-4)
        new = (pred["latent_mean"][grp] + (src_latent[chosen] - state["latent_mean"][grp]) * np.clip(sc, 0, 3)).astype(np.float32)
        near = NearestNeighbors(n_neighbors=1).fit(src_latent).kneighbors(new, return_distance=False).ravel()
        raw_change = dec_cols(new) - dec_cols(src_latent[near])
        full = np.zeros((len(near), len(genes)), np.float32); full[:, cols] = raw_change
        anchor = source[near]
        gated = gate(anchor, full)[:, cols]; del full
        center_change = dec_cols(pred["latent_mean"]) - dec_cols(state["latent_mean"])  # (32, cols): parte comum ao grupo
        a_val, _, a_tot, _ = set_cp10k(anchor, sets); o_val, _, o_tot, _ = set_cp10k(out_mat, sets); del anchor
        bio = src_bio[near]
        # tabela por grupo K-means (composição da origem)
        counts = pd.crosstab(pd.Series(labels, name="kmeans"), pd.Series(src_bio, name="grupo")).reindex(
            index=range(GROUPS), columns=list(GROUP_ORDER)).fillna(0)
        pur, ent = purity_entropy(counts.to_numpy())
        tab = pd.DataFrame({"n_origem": counts.sum(1).astype(int), "pureza": pur, "entropia_bits": ent,
                            "grupo_dominante": counts.idxmax(1).where(counts.sum(1) > 0, ""),
                            "frac_sangue": counts["sangue_eritroide"] / counts.sum(1).replace(0, np.nan),
                            "prop_origem": state["proportion"], "prop_prevista": pred["proportion"],
                            "n_saida": np.bincount(grp, minlength=GROUPS)})
        frac_counts = counts.div(counts.sum(1).replace(0, np.nan), axis=0)
        is_blood = bio == "sangue_eritroide"
        per_cell = pd.DataFrame({"kmeans": grp, "grupo_ancora": bio, "ancora_e_sangue": is_blood})
        for k in names:
            cp = colpos[k]
            per_cell[f"dec_{k}"] = raw_change[:, cp].mean(1)      # mudança decodificada média (log), sem gate
            per_cell[f"gate_{k}"] = gated[:, cp].mean(1)          # com o gate da receita
            per_cell[f"real_{k}"] = np.log1p(o_val[:, names.index(k)]) - np.log1p(a_val[:, names.index(k)])  # saída − âncora
            tab[f"centro_{k}"] = center_change[:, cp].mean(1)
        per_cell["glob_share_saida"] = o_val[:, names.index("globinas")] / o_tot
        per_cell["glob_share_ancora"] = a_val[:, names.index("globinas")] / a_tot
        nb = per_cell[~per_cell["ancora_e_sangue"]]; bl = per_cell[per_cell["ancora_e_sangue"]]
        for k in names:
            tab[f"dec_{k}_nao_sangue"] = nb.groupby("kmeans")[f"dec_{k}"].mean().reindex(range(GROUPS))
            tab[f"dec_{k}_sangue"] = bl.groupby("kmeans")[f"dec_{k}"].mean().reindex(range(GROUPS))
            tab[f"real_{k}_nao_sangue"] = nb.groupby("kmeans")[f"real_{k}"].mean().reindex(range(GROUPS))
        tab["n_saida_nao_sangue"] = nb.groupby("kmeans").size().reindex(range(GROUPS)).fillna(0).astype(int)
        tab["sujas_pct_nao_sangue"] = 100 * nb.groupby("kmeans")["glob_share_saida"].apply(lambda s: (s >= .05).mean()).reindex(range(GROUPS))
        tab = pd.concat([tab, frac_counts.add_prefix("comp_")], axis=1)
        tab.round(4).to_csv(out / f"kmeans_{step_name}.csv", index_label="kmeans")
        # teste da hipótese
        t = tab[tab["n_saida_nao_sangue"] >= 10]
        fs = t["frac_sangue"].to_numpy(); w = t["n_saida_nao_sangue"].to_numpy()
        bins = {"<5%": fs < .05, "5–20%": (fs >= .05) & (fs < .2), "≥20%": fs >= .2}
        hyp = {"n_grupos_testados": int(len(t))}
        for k in ("globinas", "mesenquima_colageno", "epitelio_queratina", "sarcomero", "ribossomais"):
            y = t[f"dec_{k}_nao_sangue"].to_numpy(); yc = t[f"centro_{k}"].to_numpy()
            hyp[k] = {"corr_ponderada_fracsangue_x_dec_nao_sangue": weighted_corr(fs, y, w),
                      "spearman_fracsangue_x_dec_nao_sangue": float(pd.Series(fs).corr(pd.Series(y), method="spearman")),
                      "corr_ponderada_fracsangue_x_centro": weighted_corr(fs, yc, t["n_saida"].to_numpy()),
                      "dec_nao_sangue_media_por_faixa": {b: (float(np.average(y[m], weights=w[m])) if m.any() else None) for b, m in bins.items()},
                      "celulas_nao_sangue_por_faixa": {b: int(w[m].sum()) for b, m in bins.items()}}
        g = per_cell["dec_globinas"].clip(lower=0)
        nbm = ~per_cell["ancora_e_sangue"]; fsc = tab["frac_sangue"].reindex(per_cell["kmeans"]).to_numpy()
        hyp["massa_aumento_globina_nao_sangue_em_grupos_fracsangue_ge20"] = float(g[nbm & (fsc >= .2)].sum() / g[nbm].sum())
        hyp["frac_celulas_nao_sangue_em_grupos_fracsangue_ge20"] = float((nbm & (fsc >= .2)).sum() / nbm.sum())
        hyp["sujas_pct_nao_sangue_por_faixa"] = {b: float(100 * (per_cell.loc[nbm & m, "glob_share_saida"] >= .05).mean()) if (nbm & m).any() else None
                                                 for b, m in {"<5%": fsc < .05, "5–20%": (fsc >= .05) & (fsc < .2), "≥20%": fsc >= .2}.items()}
        hyp["dec_globinas_nao_sangue_media"] = float(per_cell.loc[nbm, "dec_globinas"].mean())
        hyp["dec_globinas_sangue_media"] = float(per_cell.loc[~nbm, "dec_globinas"].mean()) if (~nbm).any() else None
        hyp["gate_globinas_nao_sangue_media"] = float(per_cell.loc[nbm, "gate_globinas"].mean())
        hyp["saida_menos_ancora_globinas_nao_sangue_media"] = float(per_cell.loc[nbm, "real_globinas"].mean())
        # quanto da mudança por célula é a parte comum do grupo (centro)?
        cc = tab["centro_globinas"].reindex(per_cell["kmeans"]).to_numpy()
        hyp["r2_dec_globinas_por_centro_do_grupo"] = float(np.corrcoef(cc, per_cell["dec_globinas"])[0, 1] ** 2)
        overall = {"pureza_media_ponderada": float(np.average(pur[counts.sum(1) > 0], weights=counts.sum(1)[counts.sum(1) > 0])),
                   "grupos_com_sangue_ge20_e_pureza_lt_0.8": tab.index[(tab["frac_sangue"] >= .2) & (tab["pureza"] < .8)].tolist(),
                   "grupos_dominados_por_sangue": tab.index[tab["grupo_dominante"] == "sangue_eritroide"].tolist(),
                   "frac_sangue_da_origem_em_grupos_mistos": float(counts["sangue_eritroide"][(tab["pureza"] < .8)].sum() / counts["sangue_eritroide"].sum())}
        per_cell.round(4).to_csv(out / f"kmeans_celulas_{step_name}.csv.gz", index=False)
        log(f"{step_name}: idêntico ao arquivo = {identical}")
        return out_mat, {"identico_ao_arquivo": identical, "gamma": gamma, "hipotese": hyp, "geral": overall}, tab

    src_bio = map_labels(poollab, gmap)[0]
    e115, r1, tab1 = instrument(pool105, src_bio, sup105, cfg["e115_cells"], g1, gen / "e11_5_pred_10000.h5ad", "passo1_E10.5real")
    del pool105
    lab115 = clusterer.predict(encoder.transform(normalize(e115)))
    bio115 = map_labels(np.asarray(clf.predict(e115), str), gmap)[0]
    _, r2, tab2 = instrument(e115, bio115, group_support_of(e115, lab115, GROUPS), cfg["n_cells"], g2,
                             gen / "e12_5_rollout_small_zero_0_10000.h5ad", "passo2_E11.5prev_knn")
    res = {"receita": {k: cfg[k] for k in ("step_gammas", "lineage_gate", "lineage_gate_factor", "blood_inside_factor", "seed", "model_seed")},
           "gate_limiares": gate.info["thresholds"], "passo1": r1, "passo2": r2}
    plots3(tab1, tab2, out)
    return res


def plots3(tab1, tab2, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comp = tab1[[f"comp_{g}" for g in GROUP_ORDER]].fillna(0); comp.columns = list(GROUP_ORDER)
    order = tab1.sort_values(["grupo_dominante", "pureza"]).index
    fig, ax = plt.subplots(figsize=(10, 11))
    im = ax.imshow(comp.loc[order].to_numpy(float), cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(order)), [f"k{k} (n={tab1.loc[k, 'n_origem']}, H={tab1.loc[k, 'entropia_bits']:.2f})" for k in order], fontsize=7)
    ax.set_xticks(range(len(GROUP_ORDER)), GROUP_ORDER, rotation=45, ha="right", fontsize=8)
    for i, k in enumerate(order):
        for j, g in enumerate(GROUP_ORDER):
            v = comp.loc[k, g]
            if v >= .05: ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if v > .6 else "#222")
    ax.set_title("Grupos K-means (E10.5 real, pool de 16.667 células) × grupo biológico (fração do grupo K-means)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=.5); fig.tight_layout(); fig.savefig(out / "fig_kmeans_composicao.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, tab, title in ((axes[0], tab1, "passo 1: E10.5 real → E11.5 (rótulos oficiais)"),
                           (axes[1], tab2, "passo 2: E11.5 prev → E12.5 (rótulos kNN)")):
        t = tab[tab["n_saida_nao_sangue"] >= 10]
        ax.scatter(100 * t["frac_sangue"], t["dec_globinas_nao_sangue"], s=8 + t["n_saida_nao_sangue"] / 8, color="#2a6fb0",
                   edgecolor="white", linewidth=1, label="não sangue (âncora)")
        ax.scatter(100 * t["frac_sangue"], t["centro_globinas"], s=14, marker="x", color="#c0392b", label="centro do grupo")
        for k, r in t.iterrows():
            if r["frac_sangue"] >= .1 or r["dec_globinas_nao_sangue"] > .5: ax.annotate(f"k{k}", (100 * r["frac_sangue"], r["dec_globinas_nao_sangue"]), fontsize=7)
        ax.axhline(0, color="#999", lw=.8); ax.set_xlabel("% de sangue no grupo K-means (origem)"); ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("mudança decodificada média nas globinas (log, sem gate)"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_kmeans_hipotese_globina.png", dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--n-real", type=int, default=4000); p.add_argument("--n-pred", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--groups-csv", type=Path, default=HERE / "e102_celltype_groups.csv")
    p.add_argument("--sets-csv", type=Path, default=HERE / "e102_gene_sets.csv")
    p.add_argument("--output-dir", type=Path, default=PT / "E102")
    args = p.parse_args(); out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    from src.scripts.score_local import _genes_h5
    genes = _genes_h5(REAL["E10.5"])[1]
    gmap = load_group_map(args.groups_csv); sets = resolve_gene_sets(args.sets_csv, genes)
    cfg = vars(args) | {"real": REAL, "pred": {k: str(v) for k, v in PRED.items()}, "min_cells": MIN_CELLS,
                        "conjuntos": {k: {"n": len(v["idx"]), "genes": v["genes"][:20], "ausentes": v["ausentes"], "donos": v["donos"]}
                                      for k, v in sets.items()}}
    (out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=str) + "\n")
    res = {}
    if {1, 2} & set(args.parts): res["partes_1_2"] = parts12(args, gmap, sets, genes, out, log)
    if 3 in args.parts: res["parte_3"] = part3(args, gmap, sets, genes, out, log)
    name = "results.json" if set(args.parts) == {1, 2, 3} else f"results_partes{''.join(map(str, sorted(args.parts)))}.json"
    (out / name).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
