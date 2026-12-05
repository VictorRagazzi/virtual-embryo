"""E104: γ do 2º passo e perfil do sangue na candidata E101b.

Motivo (E103): (1) amplitude exagerada no 2º passo (sarcômero nos cardiomiócitos 230 cp10k no E10.5 real -> 590 na
candidata; 1ª submissão com γ_center 1: 281); (2) sangue previsto contra a biologia (Mki67 15,9 -> 67; globinas adultas
Hbb-bs 4,4 -> 1,0, Hbb-bt 28 -> 17; Hbb-y 870 -> 2.667).

Receita = E101 in0.3 (gate all fator 0,2, fator dentro do sangue 0,3, modelo seed 53, seed 42, pool 10k) mudando só γ:
  A1  --step-gammas 1.5 1            (passo 1 igual ao E101; passo 2 com γ 1)
  A2  --step-gammas 1 1 --prop-gammas 1.5 1.5   (γ_center 1 nos dois passos; proporções como antes)
Sorteio idêntico ao da E101b (kNN do E094 -> classes; ao redor 0,15; sangue 15% por bisseção; 1.500 células, seed 42;
corte 0,3, mas 0,1 nas células classificadas como sangue). Variantes B: troca SÓ das linhas classificadas como sangue por
  B_real  células de sangue do E10.5 real (rótulo oficial -> classe blood), sem reposição, seed 42;
  B_e11   células classificadas como sangue (kNN) no E11.5 previsto do mesmo pool, seed 42.
Critérios declarados antes (ver CRITERIOS): sarcômero x cardiomiócitos em [230, 350] cp10k; Hbb-bs e Hbb-bt no sangue >=
E10.5 real; Mki67 no sangue <= 2x E10.5 real; ensaio local = só custo (vs 59,39 da E101b).

Subcomandos (uv run --no-sync python -m src.scripts.run_e104_gamma2_blood <sub>):
  gen      gera os pools A1 e A2 (run_e075_rollout_e125, ~2 min cada) e confere A1/E11.5 vs E101
  arms     sorteios A1/A2, variantes B, validação, SHA-256
  metrics  métricas por braço + reais + 1a submissão + E101b; escreve results.json e comparison.md
  proxy    ensaio E8.5->E9.5->E10.5 do E099 com --gammas G1 G2 (fator dentro do sangue 0,3; corte de sangue 0,1)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("outputs/population_transformer/E104")
PT = Path("outputs/population_transformer")
E101_DIR = PT / "E101/gen10k_f0.2_in0.3"
E101B = PT / "E101/arms/f0.2_in0.3_sangue15_bc0.1/e12_5_f0.2_in0.3_sangue15_bc0.1_1500.h5ad"
SUB1 = PT / "E080/prod_g1_g1_p15_none/e12_5_rollout_small_zero_0_1500.h5ad"
CKPT = PT / "E077/e075_small_checkpoint_used.pt"
RECIPES = {"A1": {"step_gammas": (1.5, 1.0), "prop_gammas": None},
           "A2": {"step_gammas": (1.0, 1.0), "prop_gammas": (1.5, 1.5)}}
SEED = 42; BLOOD_TARGET = 0.15; BLOOD_CUT_104 = 0.1; N_OUT = 1500
ARMS = ["A1", "A2", "A1_Breal", "A1_Be11", "A2_Breal", "A2_Be11", "E101b_Breal", "E101b_Be11"]
CRITERIOS = {"sarcomero_x_cardiomiocitos_cp10k": [230.0, 350.0],
             "Hbb-bs_e_Hbb-bt_no_sangue": ">= valor do E10.5 real (cada gene)",
             "Mki67_no_sangue": "<= 2 x E10.5 real",
             "ensaio_local": "só custo: diferença vs 59,39 (E101b)"}
PROXY_REF = 59.39


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def swap_blood_rows(M, mask, repl):
    """Cópia de M (n x genes) em que as linhas com mask=True são substituídas, na ordem, por `repl`.
    Mantém n, ordem dos genes e todas as linhas fora do sangue; não altera as entradas."""
    M = np.asarray(M); mask = np.asarray(mask, bool); repl = np.asarray(repl)
    if M.shape[1] != repl.shape[1]: raise ValueError("número de genes diferente")
    if int(mask.sum()) != len(repl): raise ValueError(f"{int(mask.sum())} linhas de sangue, mas {len(repl)} substitutas")
    out = M.astype(np.float32, copy=True); out[mask] = repl
    return out


def make_adata(M, obs, var_names, name, fonte=None):
    import anndata as ad
    a = ad.AnnData(np.asarray(M, np.float32), obs=obs.copy()); a.var_names = var_names
    a.obs_names = [f"E12.5_{name}_{i}" for i in range(a.n_obs)]
    if fonte is not None: a.obs["fonte"] = np.asarray(fonte, dtype=str)
    return a


# ----------------------------------------------------------------------------- gen
def cmd_gen(args):
    t0 = time.time(); res = {}
    for tag, r in RECIPES.items():
        d = OUT / f"gen10k_{tag}"
        if (d / "e12_5_rollout_small_zero_0_10000.h5ad").exists() and not args.force:
            print(tag, "já existe"); continue
        cmd = [sys.executable, "-m", "src.scripts.run_e075_rollout_e125", "--output-dir", str(d), "--load-checkpoint", str(CKPT),
               "--step-gammas", *map(str, r["step_gammas"]), "--lineage-gate", "all", "--lineage-gate-factor", "0.2",
               "--blood-inside-factor", "0.3", "--n-cells", "10000", "--final-source-pool-cells", "10000",
               "--e115-cells", "10000", "--composition-diag", "--device", args.device]
        if r["prop_gammas"]: cmd += ["--prop-gammas", *map(str, r["prop_gammas"])]
        print(" ".join(cmd), flush=True); t1 = time.time()
        subprocess.run(cmd, check=True); res[tag] = {"cmd": " ".join(cmd), "tempo_s": round(time.time() - t1, 1)}
    # conferência de configuração contra o E101 in0.3 (só podem diferir output_dir, step_gammas, prop_gammas)
    ref = json.loads((E101_DIR / "config.json").read_text()); chk = {}
    for tag in RECIPES:
        c = json.loads((OUT / f"gen10k_{tag}/config.json").read_text())
        chk[tag] = {k: [ref.get(k), c.get(k)] for k in sorted(set(ref) | set(c)) if ref.get(k) != c.get(k)}
    res["config_diferencas_vs_E101"] = chk; print(json.dumps(chk, indent=1))
    # A1: E11.5 (e E10.5 in-sample) idêntico ao E101?
    import anndata as ad
    a1 = OUT / "gen10k_A1"; chk = {}
    for nome in ("e11_5_pred_10000.h5ad", "e10_5_insample_small_zero_0_10000.h5ad"):
        A = np.asarray(ad.read_h5ad(a1 / nome).X, dtype=np.float32); B = np.asarray(ad.read_h5ad(E101_DIR / nome).X, dtype=np.float32)
        chk[nome] = {"bit_a_bit": bool(np.array_equal(A, B)), "max_abs_dif": float(np.abs(A - B).max())}; del A, B
    p = OUT / "gen10k_A1/e12_5_rollout_small_zero_0_10000.h5ad"
    res["A1_vs_E101"] = chk; res["tempo_total_s"] = round(time.time() - t0, 1)
    print(json.dumps(chk, indent=1))
    (OUT / "gen_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- arms
def sample_real_blood(n, seed=SEED):
    """n linhas de sangue (rótulo oficial -> classe blood) do E10.5 real, sem reposição; lê só essas linhas."""
    import anndata as ad
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.score_local import _ler_linhas
    lab = ad.read_h5ad("data/E105.h5ad", backed="r").obs["celltype"].to_numpy(str)
    pool = np.flatnonzero(to_class(lab) == "blood")
    rows = np.sort(np.random.default_rng(seed).choice(pool, n, replace=False))
    return _ler_linhas("data/E105.h5ad", rows), rows, len(pool)


def cmd_arms(args):
    import anndata as ad
    import joblib
    import src.scripts.run_e099_blood_weight as e099
    from src.m0_contract import validate_task1_output
    from src.scripts.e078_fixes import globin_index
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e099_blood_weight import KNN, SURR_W, solve_blood_weight, stats
    from src.scripts.run_e100_blood_gamma1 import blood_profile
    e099.BLOOD_CUT = BLOOD_CUT_104
    clf = joblib.load(KNN)["classifier"]; res = {}; base = {"surrounding": SURR_W, "ambiguous": 1.0, "cardiac": 1.0}
    (OUT / "arms").mkdir(parents=True, exist_ok=True)

    def write(name, M, obs, var_names, genes, fonte, cls_pre, extra):
        a = make_adata(M, obs, var_names, name, fonte)
        validate_task1_output(a, genes, min_cells=638, max_cells=5118)
        p = OUT / f"arms/{name}/e12_5_{name}_{N_OUT}.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
        gidx = globin_index(np.array(genes))
        res[name] = {"arquivo": str(p), "sha256": sha256(p), "n_obs": a.n_obs, "validado": True} | extra | \
            stats(M, cls_pre, gidx) | {"sangue": blood_profile(M, cls_pre == "blood", gidx)}
        print(name, json.dumps(res[name], ensure_ascii=False), flush=True)

    def process(tag, pool_dir):
        src = ad.read_h5ad(pool_dir / "e12_5_rollout_small_zero_0_10000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
        genes = [str(g) for g in src.var_names]
        cls = to_class(clf.predict(X)); w, r = solve_blood_weight(cls, base, BLOOD_TARGET)
        M = e099.apply_cut(X[r], cls[r]); cr = cls[r]; bl = cr == "blood"; nb = int(bl.sum())
        return src, genes, X, cls, w, r, M, cr, bl, nb

    # reprodução da E101b com a mesma função (controle do sorteio)
    src, genes, X, cls, w, r, M, cr, bl, nb = process("E101", E101_DIR)
    ref = ad.read_h5ad(E101B); res["controle_E101b"] = {
        "bit_a_bit": bool(np.array_equal(np.asarray(ref.X, np.float32), M)), "mesmas_linhas_obs": bool((ref.obs.index.str.split("_").str[-1].astype(int) == np.arange(len(r))).all()),
        "peso_sangue": round(w["blood"], 3), "n_sangue": nb}
    print("controle E101b:", res["controle_E101b"], flush=True); del X, M, ref

    for tag, rec in RECIPES.items():
        d = OUT / f"gen10k_{tag}"
        src, genes, X, cls, w, r, M, cr, bl, nb = process(tag, d)
        obs = src.obs.iloc[r]
        write(tag, M, obs, src.var_names, genes, np.where(bl, "pred", "pred"), cr,
              {"peso_sangue": round(w["blood"], 3), "n_sangue": nb, "linhas_pool": r.tolist()[:5] + ["..."]})
        # B_real: sangue do E10.5 real
        Rr, rows, n_pool = sample_real_blood(nb)
        Mr = e099.apply_cut(Rr, np.array(["blood"] * nb))
        write(f"{tag}_Breal", swap_blood_rows(M, bl, Mr), obs, src.var_names, genes, np.where(bl, "E10.5_real", "pred"), cr,
              {"peso_sangue": round(w["blood"], 3), "n_sangue": nb, "linhas_real_E105": rows.tolist()[:5] + ["..."], "n_sangue_E105_disponivel": n_pool})
        # B_e11: sangue (kNN) do E11.5 previsto do mesmo pool
        e11 = np.asarray(ad.read_h5ad(d / "e11_5_pred_10000.h5ad").X, dtype=np.float32)
        pool11 = np.flatnonzero(to_class(clf.predict(e11)) == "blood")
        rows11 = np.sort(np.random.default_rng(SEED).choice(pool11, nb, replace=False))
        M11 = e099.apply_cut(e11[rows11], np.array(["blood"] * nb)); del e11
        write(f"{tag}_Be11", swap_blood_rows(M, bl, M11), obs, src.var_names, genes, np.where(bl, "E11.5_pred", "pred"), cr,
              {"peso_sangue": round(w["blood"], 3), "n_sangue": nb, "linhas_E11_5": rows11.tolist()[:5] + ["..."], "n_sangue_E11_5_disponivel": int(len(pool11))})
        del X, M
    (OUT / "arms_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- metrics
SETS_HEADLINE = [("sarcomero", "cardiomiocitos"), ("epicardio", "epicardio_pericardio"),
                 ("mesenquima_colageno", "epicardio_pericardio"), ("mesenquima_colageno", "endocardio_valvar"),
                 ("mesenquima_colageno", "progenitores_cardiacos"), ("ciclo_celular", "sangue_eritroide"),
                 ("globinas", "fora_sangue"), ("ribossomais", "todas"), ("ribossomais", "sangue_eritroide")]
GENES_HEAD = [("Myl7", "cardiomiocitos"), ("Myl4", "cardiomiocitos"), ("Ttn", "cardiomiocitos"), ("Actc1", "cardiomiocitos"),
              ("Tnnt2", "cardiomiocitos"), ("Myl2", "cardiomiocitos"), ("Wt1", "epicardio_pericardio"),
              ("Tbx18", "epicardio_pericardio"), ("Upk3b", "epicardio_pericardio"), ("Tbx20", "endocardio_valvar"),
              ("Mki67", "sangue_eritroide"), ("Top2a", "sangue_eritroide"), ("Hbb-y", "sangue_eritroide"),
              ("Hbb-bs", "sangue_eritroide"), ("Hbb-bt", "sangue_eritroide"), ("Hba-a1", "sangue_eritroide"),
              ("Hba-x", "sangue_eritroide")]


def pop_files():
    d = {"E10.5_real": ("real", "data/E105.h5ad", None), "E101b": ("pred", E101B, None), "sub1_E080": ("pred", SUB1, None)}
    for a in ARMS: d[a] = ("pred", OUT / f"arms/{a}/e12_5_{a}_{N_OUT}.h5ad", None)
    return d


def evaluate_criteria(m, real):
    """Critérios declarados antes; m e real = dicionários de métricas-chave (cp10k)."""
    sarc = m.get("sarcomero_cardiomiocitos"); out = {}
    out["c1_sarcomero_230_350"] = None if sarc is None or np.isnan(sarc) else bool(230 <= sarc <= 350)
    bs, bt = m.get("Hbb-bs_sangue"), m.get("Hbb-bt_sangue")
    out["c2_globinas_adultas_ge_real"] = None if bs is None or bt is None or np.isnan(bs) or np.isnan(bt) else \
        bool(bs >= real["Hbb-bs_sangue"] and bt >= real["Hbb-bt_sangue"])
    mk = m.get("Mki67_sangue")
    out["c3_Mki67_le_2x_real"] = None if mk is None or np.isnan(mk) else bool(mk <= 2 * real["Mki67_sangue"])
    return out


def cmd_metrics(args):
    import joblib
    import src.scripts.analyze_e103_suspects as e103
    from src.scripts.analyze_e102_eda import GROUP_ORDER, MIN_CELLS, load_group_map, read_pred, read_real, resolve_gene_sets
    from src.scripts.e078_fixes import globin_index
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e099_blood_weight import stats
    from src.scripts.run_e100_blood_gamma1 import blood_profile
    out = OUT; t0 = time.time(); lf = open(out / "metrics.log", "a")
    def log(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"; print(line, flush=True); lf.write(line + "\n"); lf.flush()
    eargs = argparse.Namespace(seed=0, n_real=4000, n_pred=5000, recompute=args.recompute)
    HERE = Path(e103.__file__).resolve().parent
    gmap = load_group_map(HERE / "e102_celltype_groups.csv")
    obj = joblib.load(PT / "E094/knn_full.joblib"); clf = obj["classifier"]; genes = np.asarray(obj["genes_oficiais"], str)
    sets = resolve_gene_sets(HERE / "e102_gene_sets.csv", genes); pos = {g: i for i, g in enumerate(genes)}
    ctx = {"out": out, "gmap": gmap, "clf": clf, "genes": genes, "sets": sets, "pos": pos}
    ctx["ref"] = e103.Ref(eargs, log); gidx = globin_index(genes)
    ref_med = float(np.median(np.asarray(0)))  # substituído abaixo
    specs = pop_files(); S_ = {}; res = {"pops": {}}
    for name, spec in specs.items():
        S_[name] = e103.summarize(name, spec, ctx, eargs, log)
    real = S_["E10.5_real"]; hold = ctx["ref"].hold
    ref_med = float(np.median(real["nn_dist"][hold]))
    ref_grp = {g: float(np.median(real["nn_dist"][hold][real["grupo"][hold] == g])) for g in GROUP_ORDER
               if (real["grupo"][hold] == g).sum() >= 30}
    panel = e103.pd.read_csv(e103.PANEL_CSV)
    for name, spec in specs.items():
        s = S_[name]; kind, path, _ = spec
        X = read_real(path, 4000, 0)[0] if kind == "real" else read_pred(path, 5000, 0)[0]
        cls = to_class(s["fine"]); r = {"n": int(s["n"]), "arquivo": str(path)}
        r["stats"] = stats(X, cls, gidx); r["sangue"] = blood_profile(X, cls == "blood", gidx); del X
        r["conjuntos"] = {}
        for sname, sd in sets.items():
            for g in list(GROUP_ORDER) + ["todas", "fora_sangue"]:
                v, n = e103.set_value(s, g, sd["idx"])
                if not np.isnan(v): r["conjuntos"][f"{sname}|{g}"] = {"cp10k": round(float(v), 2), "n_cel": int(n)}
        r["painel"] = {}
        for _, row in panel.iterrows():
            if row["gene"] not in pos: continue
            m, n = e103.pb(s, row["grupo_de_interesse"], "mean", min_cells=1); f, _ = e103.pb(s, row["grupo_de_interesse"], "frac", min_cells=1)
            r["painel"][f"{row['gene']}|{row['grupo_de_interesse']}"] = {"cp10k": None if m is None else round(float(m[pos[row['gene']]]), 2),
                                                                           "frac_expr": None if f is None else round(float(f[pos[row['gene']]]), 3), "n_cel": int(n)}
        # no E10.5 real só as 1.000 retidas contam (as demais estão na referência do PCA/vizinho: distância 0 por construção)
        nn = s["nn_dist"][hold] if kind == "real" else s["nn_dist"]; grp = s["grupo"][hold] if kind == "real" else s["grupo"]
        r["nn"] = {"mediana": round(float(np.median(nn)), 4), "razao_vs_retidas": round(float(np.median(nn)) / ref_med, 3),
                   "por_grupo": {g: {"n": int((grp == g).sum()), "mediana": round(float(np.median(nn[grp == g])), 4),
                                     "razao_vs_retidas": round(float(np.median(nn[grp == g])) / ref_grp[g], 3) if g in ref_grp else None}
                                 for g in GROUP_ORDER if (grp == g).sum() >= 30}}
        comp = e103.pd.Series(s["grupo"]).value_counts(normalize=True)
        r["composicao_grupos_pct"] = {g: round(100 * float(comp.get(g, 0.0)), 1) for g in GROUP_ORDER}
        res["pops"][name] = r
    res["nn_referencia"] = {"mediana_retidas": round(ref_med, 4), "por_grupo": {g: round(v, 4) for g, v in ref_grp.items()},
                            "var_explicada_pca": ctx["ref"].var_explained}
    # métricas-chave e critérios
    key = {}
    for name, r in res["pops"].items():
        P = r["painel"]; C = r["conjuntos"]; g = lambda k: (P.get(k) or {}).get("cp10k") if P.get(k) else np.nan
        c = lambda k: (C.get(k) or {}).get("cp10k", np.nan)
        key[name] = {"sarcomero_cardiomiocitos": c("sarcomero|cardiomiocitos"), "epicardio_epicardio": c("epicardio|epicardio_pericardio"),
                     "colageno_epicardio": c("mesenquima_colageno|epicardio_pericardio"), "colageno_endocardio": c("mesenquima_colageno|endocardio_valvar"),
                     "colageno_progenitores": c("mesenquima_colageno|progenitores_cardiacos"), "ciclo_sangue": c("ciclo_celular|sangue_eritroide"),
                     "globinas_fora_sangue": c("globinas|fora_sangue"), "ribossomais_todas": c("ribossomais|todas"),
                     "ribossomais_sangue": c("ribossomais|sangue_eritroide")}
        for gene, grp in GENES_HEAD:
            key[name][f"{gene}_{'sangue' if grp == 'sangue_eritroide' else grp.split('_')[0]}"] = g(f"{gene}|{grp}") if g(f"{gene}|{grp}") is not None else np.nan
    for name in res["pops"]:
        res["pops"][name]["chave"] = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in key[name].items()}
        res["pops"][name]["criterios"] = evaluate_criteria(key[name], key["E10.5_real"])
    res["criterios_declarados"] = CRITERIOS
    # ensaio local
    for tag, gam in (("g1.5_1", "proxy_g1.5_1"), ("g1_1", "proxy_g1_1"), ("g1.5_1.5", "proxy_g1.5_1.5")):
        f = OUT / gam / "proxy_results.json"
        if f.exists():
            a = json.loads(f.read_text())["arms"]["f0.2_sangue15"]
            res.setdefault("proxy", {})[tag] = {"total": a["total_media"], "dp": a["total_dp"], "de_score": a["de_score_media"], "de_direction": a["de_direction_media"],
                                               "mmd_u": a["mmd_u_media"], "variograma": a["variogram_media"], "dif_vs_59.39": round(a["total_media"] - PROXY_REF, 2)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else float(o) if isinstance(o, (np.floating, np.integer)) else str(o)) + "\n")
    (OUT / "comparison.md").write_text(comparison_md(res)); log("fim; comparison.md escrito")


def comparison_md(res) -> str:
    f = lambda v, d=1: "n/d" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    pops = list(res["pops"])
    proxy_of = {"A1": "g1.5_1", "A2": "g1_1", "E101b": "g1.5_1.5"}
    L = ["# E104 - comparação (cp10k de pseudobulk por grupo; rótulos dos previstos pelo kNN do E094)\n",
         "Critérios: c1 sarcômero x cardiomiócitos em [230, 350]; c2 Hbb-bs e Hbb-bt no sangue >= E10.5 real; c3 Mki67 no sangue <= 2x real; ensaio = só custo.\n",
         "## Tabela principal\n",
         "| população | sangue % | hemo>=5% | sujas | genes/cél | dom p90 | sangue hemo med | sangue genes med | sarc x cardio | epic x epic | colág x epic | colág x endoc | colág x prog | ciclo x sangue | glob fora | ribo todas | Mki67 sangue | Hbb-bs | Hbb-bt | Hbb-y | nn razão | c1 | c2 | c3 | ensaio (dif vs 59,39) |",
         "|" + "---|" * 25]
    mark = lambda v: "n/d" if v is None else ("sim" if v else "não")
    for p in pops:
        r = res["pops"][p]; k = r["chave"]; s = r["stats"]; b = r["sangue"]; c = r["criterios"]
        px = res.get("proxy", {}).get(proxy_of.get(p, ""), None) if p in proxy_of else None
        pxs = "n/d" if not px else f"{px['total']:.2f} ± {px['dp']:.2f} ({px['dif_vs_59.39']:+.2f})"
        L.append("| " + " | ".join([p, f(s["comp"].get("blood")), f(s["hemoglobina_ge5"]), f(s["sujas_ge5_nao_sangue"]), f(s["genes_por_celula"], 0),
                                    f(s["dominante_p90"], 3), f(b.get("hemo_mediana"), 3), f(b.get("genes_mediana"), 0),
                                    f(k["sarcomero_cardiomiocitos"]), f(k["epicardio_epicardio"]), f(k["colageno_epicardio"]), f(k["colageno_endocardio"]),
                                    f(k["colageno_progenitores"]), f(k["ciclo_sangue"]), f(k["globinas_fora_sangue"]), f(k["ribossomais_todas"]),
                                    f(k.get("Mki67_sangue")), f(k.get("Hbb-bs_sangue")), f(k.get("Hbb-bt_sangue")), f(k.get("Hbb-y_sangue"), 0),
                                    f(r["nn"]["razao_vs_retidas"], 2), mark(c["c1_sarcomero_230_350"]), mark(c["c2_globinas_adultas_ge_real"]),
                                    mark(c["c3_Mki67_le_2x_real"]), pxs]) + " |")
    if res.get("proxy"):
        L += ["\n## Ensaio local (proxy E8.5->E9.5->E10.5; f0,2, sangue 15%, fator dentro 0,3, corte sangue 0,1; sorteios 42/43/44)\n",
              "| γ (passo1, passo2) | total | DE | direction | MMD | variograma | dif vs 59,39 |", "|---|---|---|---|---|---|---|"]
        for t, v in res["proxy"].items():
            L.append(f"| {t} | {v['total']:.2f} ± {v['dp']:.2f} | {v['de_score']} | {v['de_direction']} | {v['mmd_u']} | {v['variograma']} | {v['dif_vs_59.39']:+.2f} |")
    L += ["\n## Painel de genes (cp10k no grupo indicado)\n", "| gene | grupo | " + " | ".join(pops) + " |", "|" + "---|" * (2 + len(pops))]
    for gene, grp in GENES_HEAD:
        vals = []
        for p in pops:
            e = res["pops"][p]["painel"].get(f"{gene}|{grp}")
            vals.append("n/d" if not e or e["cp10k"] is None else f"{e['cp10k']:.1f}")
        L.append(f"| {gene} | {grp} | " + " | ".join(vals) + " |")
    L += ["\n## Distância mediana ao vizinho real E10.5 mais próximo (PCA 50) - razão vs retidas, por grupo\n",
          "| grupo | retidas (mediana) | " + " | ".join(pops) + " |", "|" + "---|" * (2 + len(pops))]
    for g, v in res["nn_referencia"]["por_grupo"].items():
        vals = []
        for p in pops:
            e = res["pops"][p]["nn"]["por_grupo"].get(g)
            vals.append("n/d" if not e or e["razao_vs_retidas"] is None else f"{e['razao_vs_retidas']:.2f} (n={e['n']})")
        L.append(f"| {g} | {v:.3f} | " + " | ".join(vals) + " |")
    L.append(f"\nGlobal: retidas {res['nn_referencia']['mediana_retidas']:.3f}. " + "; ".join(f"{p} {res['pops'][p]['nn']['mediana']:.3f}" for p in pops) + "\n")
    L += ["\n## Composição por grupo biológico (%)\n", "| grupo | " + " | ".join(pops) + " |", "|" + "---|" * (1 + len(pops))]
    for g in res["pops"][pops[0]]["composicao_grupos_pct"]:
        L.append(f"| {g} | " + " | ".join(f"{res['pops'][p]['composicao_grupos_pct'][g]:.1f}" for p in pops) + " |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- proxy
def cmd_proxy(args):
    import functools
    import src.scripts.e084_lineage_gate as g
    import src.scripts.run_e099_blood_weight as e099
    g.make_gate = functools.partial(g.make_gate, blood_inside_factor=0.3)
    e099.FACTORS = (0.2,); e099.PROXY_TARGETS = (0.15,); e099.BLOOD_CUT = BLOOD_CUT_104
    e099.PROXY_GAMMAS = tuple(args.gammas)
    e099.OUT = OUT / ("proxy_g" + "_".join(f"{x:g}" for x in args.gammas)); e099.OUT.mkdir(parents=True, exist_ok=True)
    (e099.OUT / "config.json").write_text(json.dumps({"gammas": args.gammas, "fator_gate": 0.2, "fator_dentro_sangue": 0.3, "alvo_sangue": 0.15,
                                                      "corte": e099.CUT, "corte_sangue": e099.BLOOD_CUT, "sorteios": e099.PROXY_DRAWS,
                                                      "model_seed": e099.MODEL_SEED, "seed": 42, "referencia_E101b": PROXY_REF}, indent=1) + "\n")
    t0 = time.time(); e099.phase_proxy(lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True))


def cmd_arm_e101b(args):
    """E104 extra: a própria E101b (γ 1,5/1,5) com as linhas de sangue trocadas por sangue do E10.5 real (seed 42)."""
    import anndata as ad
    import joblib
    import src.scripts.run_e099_blood_weight as e099
    from src.m0_contract import validate_task1_output
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e099_blood_weight import KNN, SURR_W, solve_blood_weight
    e099.BLOOD_CUT = BLOOD_CUT_104; clf = joblib.load(KNN)["classifier"]
    src = ad.read_h5ad(E101_DIR / "e12_5_rollout_small_zero_0_10000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
    genes = [str(g) for g in src.var_names]; cls = to_class(clf.predict(X))
    w, r = solve_blood_weight(cls, {"surrounding": SURR_W, "ambiguous": 1.0, "cardiac": 1.0}, BLOOD_TARGET)
    M = e099.apply_cut(X[r], cls[r]); bl = cls[r] == "blood"; nb = int(bl.sum())
    assert np.array_equal(M, np.asarray(ad.read_h5ad(E101B).X, np.float32)), "sorteio não reproduz a E101b"
    if getattr(args, "fonte", "real") == "e11":  # E105: sangue (kNN) do E11.5 previsto do próprio E101, seed 42
        e11 = np.asarray(ad.read_h5ad(E101_DIR / "e11_5_pred_10000.h5ad").X, dtype=np.float32)
        pool = np.flatnonzero(to_class(clf.predict(e11)) == "blood"); n_pool = int(len(pool))
        rows = np.sort(np.random.default_rng(SEED).choice(pool, nb, replace=False)); Rr = e11[rows]; del e11
        name, tag = "E101b_Be11", "E11.5_pred"
    else:
        Rr, rows, n_pool = sample_real_blood(nb); name, tag = "E101b_Breal", "E10.5_real"
    a = make_adata(swap_blood_rows(M, bl, e099.apply_cut(Rr, np.array(["blood"] * nb))),
                   src.obs.iloc[r], src.var_names, name, np.where(bl, tag, "pred"))
    validate_task1_output(a, genes, min_cells=638, max_cells=5118)
    p = OUT / f"arms/{name}/e12_5_{name}_{N_OUT}.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
    res = {"arquivo": str(p), "sha256": sha256(p), "n_sangue": nb, "n_sangue_E105_disponivel": n_pool}
    (OUT / f"arm_{name.lower()}.json").write_text(json.dumps(res, indent=1) + "\n"); print(res)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--device", default="auto"); g.add_argument("--force", action="store_true")
    sub.add_parser("arms"); sub.add_parser("arm-e101b").add_argument("--fonte", choices=["real", "e11"], default="real")
    m = sub.add_parser("metrics"); m.add_argument("--recompute", action="store_true")
    q = sub.add_parser("proxy"); q.add_argument("--gammas", nargs=2, type=float, required=True)
    a = p.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config.json").write_text(json.dumps({"recipes": RECIPES, "seed": SEED, "model_seed": 53, "blood_target": BLOOD_TARGET, "surrounding_weight": 0.15,
                                                 "cut": 0.3, "blood_cut": BLOOD_CUT_104, "n_out": N_OUT, "arms": ARMS, "criterios": CRITERIOS,
                                                 "e101b": str(E101B), "sub1": str(SUB1), "knn": "E094/knn_full.joblib",
                                                 "gen_flags": "--lineage-gate all --lineage-gate-factor 0.2 --blood-inside-factor 0.3 --n-cells 10000 --final-source-pool-cells 10000 --e115-cells 10000 --composition-diag"},
                                                indent=1) + "\n")
    {"gen": cmd_gen, "arms": cmd_arms, "metrics": cmd_metrics, "proxy": cmd_proxy, "arm-e101b": cmd_arm_e101b}[a.cmd](a)


if __name__ == "__main__":
    main()
