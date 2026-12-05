"""E110: recuperar a composição prevista no 2º passo + sangue com fração congelada (γ_prop = 0 nos grupos de sangue).

Hipótese: a receita E106 perdeu ~6 pontos no ensaio (sangue natural: E106 52,55 / E099 52,64 vs E076 γ1,5 58,37 /
E085 58,48) porque os pools de 10 mil fazem o 2º passo gerar 10.000 de 10.000 células: o sorteio sem reposição pega
todas as âncoras e ignora a composição prevista.
Critério declarado antes (aprovado pelo responsável): algum braço de composição respeitada com sangue natural ≥ 56
no ensaio (controle E106 52,55); se nenhum passar, a hipótese cai e a produção não é gerada.
Receita fixa = E106 (modelo seed 53, γ 1,5/1,5, gate all 0,2, globinas do sangue 0,3, âncora própria, corte 0,3 / 0,1
nas células de sangue pelo kNN E094). Placar = ensaio E099/E106/E109 (metade A, referência E9.5).
Braços do ensaio (E8.5 real 16.667 → E9.5 → E10.5):
  A1      → 5.000 → 1.500 direto (como a 1ª submissão e o E076); réplicas = seeds de geração 42/43/44
  A2      → 10.000 → 5.000 → sorteio uniforme de 1.500 (desenho da produção); réplicas = sorteios 42/43/44
  A2_s15  A2 com sangue reponderado até 15% (ou o máximo disponível)
  A2_frz  A2 com γ_prop = 0 nos grupos de sangue
  *_g2    γ 2/2
Produção (só se o critério passar): E10.5 real 16.667 → 10.000 → 5.000, γ_prop = 0 nos grupos de sangue,
sorteio de 1.500 com tecido ao redor 0,15 (sangue natural), corte, e o mesmo sem congelar.

    uv run --no-sync python -m src.scripts.run_e110_composition proxy
    uv run --no-sync python -m src.scripts.run_e110_composition prod
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import torch

OUT = Path("outputs/population_transformer/E110")
CKPT = Path("outputs/population_transformer/E077/e075_small_checkpoint_used.pt")
CRIT = 56.0


def proxy():
    from common import core_metrics as cm
    from src.scripts.e078_fixes import blood_prop_freeze_fn, globin_index
    from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
    from src.scripts.e086_celltype_knn import to_class
    from src.scripts.run_e028_official_only import read_partition, seed_all
    from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step
    from src.scripts.run_e076_gamma_rollout_proxy import build_original_pipeline
    from src.scripts.run_e081_seed_proxy import checkpoint_of
    import src.scripts.run_e099_blood_weight as e099
    from src.scripts.score_e105_local import lb_scale
    from src.scripts.score_local import N_E105, N_E95, _ler_linhas, _subamostra

    OUT.mkdir(parents=True, exist_ok=True); seed = 42; seed_all(seed, 4); e099.BLOOD_CUT = 0.1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = cm.to_dense(_ler_linhas("data/E95.h5ad", _subamostra(N_E95))).astype(np.float32)
    sub = _subamostra(N_E105); T = cm.to_dense(_ler_linhas("data/E105.h5ad", sub[cm.split_half(len(sub), 0)[0]])).astype(np.float32)
    genes, e85, _, lab85, _, normalize, encoder, clusterer, model = build_original_pipeline(
        Path("data/E85.h5ad"), Path("data/E95.h5ad"), checkpoint_of(53), seed, device)
    label = lambda x: clusterer.predict(encoder.transform(normalize(x)))
    pool85 = read_partition(Path("data/E85.h5ad"), (16667, 1, 1), seed + 1000)[0][0][0]
    sup85 = group_support_of(e85[0][0], lab85, 32)
    clf = joblib.load(e099.KNN)["classifier"]; gidx = globin_index(np.asarray(genes))
    gate = make_gate(genes, pool85, GATE_SETS["all"], 0.2, blood_inside_factor=0.3)
    path = OUT / "proxy_results.json"; res = json.loads(path.read_text()) if path.exists() else {}

    def score(P, cls):
        met = {"de_score": cm.de_score(P, T, ref)["score"], "de_direction": cm.de_direction(P, T, ref),
               "mmd_u": cm.mmd_unbiased(P, T, seed=0), "variogram": cm.variogram_score(P, T, seed=0)}
        return {k: round(v, 2) for k, v in lb_scale(met).items()} | {"sangue_pct": round(100 * float((cls == "blood").mean()), 1)}

    def roll(n1, n2, g, gen_seed, freeze=False):
        kw = {"change_gate": gate, "self_anchor": True, "composition_diag": True}
        if freeze: kw["prop_gamma_fn"] = blood_prop_freeze_fn(gidx, 32)
        m1, _, i1 = rollout_step(model, encoder, normalize, clusterer, pool85, sup85, n1, gen_seed, g, 0.0, 32, device, **kw)
        X, _, i2 = rollout_step(model, encoder, normalize, clusterer, m1, group_support_of(m1, label(m1), 32), n2, gen_seed, g, 0.0, 32,
                                device, **kw)
        return X, [i1["composition"], i2["composition"]]

    def summarize(name, runs):
        out = {k: round(float(np.mean([r[k] for r in runs.values()])), 2) for k in next(iter(runs.values()))}
        out["total_dp"] = round(float(np.std([r["total"] for r in runs.values()], ddof=1)), 2); out["runs"] = runs
        res[name] = out; path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
        print(name, {k: v for k, v in out.items() if k != "runs"}, flush=True)

    for g in (1.5, 2.0):
        sfx = "" if g == 1.5 else "_g2"
        runs = {}
        for gs in (42, 43, 44):
            X, _ = roll(5000, 1500, g, gs); cls = to_class(clf.predict(X)); runs[gs] = score(e099.apply_cut(X, cls), cls)
        summarize("A1" + sfx, runs)
        for frz in (False, True):
            X, comp = roll(10000, 5000, g, seed, freeze=frz); cls = to_class(clf.predict(X))
            arms = {"A2" + ("_frz" if frz else "") + sfx: None}
            if not frz: arms["A2_s15" + sfx] = min(0.15, (int((cls == "blood").sum()) - 1) / 1500)
            for name, tgt in arms.items():
                runs = {}
                for ds in (42, 43, 44):
                    w, rows = e099.solve_blood_weight(cls, {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0}, tgt, seed=ds)
                    runs[ds] = score(e099.apply_cut(X[rows], cls[rows]), cls[rows])
                summarize(name, runs); res[name]["composicao"] = comp; res[name]["alvo_sangue"] = tgt
            del X
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")


def prod():
    from src.m0_contract import validate_task1_output
    from src.scripts.e086_celltype_knn import to_class
    import src.scripts.run_e099_blood_weight as e099
    from src.scripts.run_e107_blood_all_genes import profile
    res = json.loads((OUT / "proxy_results.json").read_text())
    best = max(v["total"] for k, v in res.items() if k.startswith(("A1", "A2")) and "s15" not in k)
    if best < CRIT and len(sys.argv) < 3:
        print(f"critério não atingido (melhor {best} < {CRIT}): produção não gerada"); return
    e099.BLOOD_CUT = 0.1; clf = joblib.load(e099.KNN)["classifier"]; out = {}
    tags = (("frz", ["--blood-prop-freeze"], "1.5"), ("nofrz", [], "1.5")) if len(sys.argv) < 3 else (("nofrz_g2", [], "2"),)
    for tag, extra, g in tags:
        d = OUT / f"prod_{tag}/gen"; d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "src.scripts.run_e075_rollout_e125", "--output-dir", str(d), "--load-checkpoint", str(CKPT),
               "--step-gammas", g, g, "--lineage-gate", "all", "--lineage-gate-factor", "0.2", "--blood-inside-factor", "0.3",
               "--e115-cells", "10000", "--n-cells", "5000", "--final-source-pool-cells", "5000", "--composition-diag",
               "--self-anchor", *extra]
        print(" ".join(cmd), flush=True); subprocess.run(cmd, check=True)
        src = ad.read_h5ad(d / "e12_5_rollout_small_zero_0_5000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
        genes = [str(x) for x in src.var_names]; fine = clf.predict(X); cls = to_class(fine)
        w, r = e099.solve_blood_weight(cls, {"surrounding": e099.SURR_W, "ambiguous": 1.0, "cardiac": 1.0}, None)
        M = e099.apply_cut(X[r], cls[r]); a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
        a.obs_names = [f"E12.5_E110_{tag}_{i}" for i in range(a.n_obs)]
        rec = {"contrato": validate_task1_output(a, genes, min_cells=638, max_cells=5118),
               "pool_classes": {c: round(100 * float((cls == c).mean()), 1) for c in np.unique(cls)}}
        p = OUT / f"prod_{tag}/e12_5_E110_{tag}_1500.h5ad"; a.write_h5ad(p)
        out[tag] = rec | {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} | profile(M, cls[r], fine[r], genes)
        print(tag, json.dumps(out[tag], ensure_ascii=False, default=str)[:1500], flush=True)
    path = OUT / "prod_results.json"; old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(old | out, indent=1, ensure_ascii=False, default=str) + "\n")


def prod_s15(tag="nofrz"):
    """Sorteio com sangue 15% sobre o pool sem congelamento (análogo de produção do braço A2_s15)."""
    from src.m0_contract import validate_task1_output
    from src.scripts.e086_celltype_knn import to_class
    import src.scripts.run_e099_blood_weight as e099
    from src.scripts.run_e107_blood_all_genes import profile
    e099.BLOOD_CUT = 0.1; clf = joblib.load(e099.KNN)["classifier"]
    src = ad.read_h5ad(OUT / f"prod_{tag}/gen/e12_5_rollout_small_zero_0_5000.h5ad"); X = np.asarray(src.X, dtype=np.float32)
    genes = [str(x) for x in src.var_names]; fine = clf.predict(X); cls = to_class(fine)
    w, r = e099.solve_blood_weight(cls, {"surrounding": e099.SURR_W, "ambiguous": 1.0, "cardiac": 1.0}, 0.15)
    M = e099.apply_cut(X[r], cls[r]); a = ad.AnnData(M, obs=src.obs.iloc[r].copy()); a.var_names = src.var_names
    a.obs_names = [f"E12.5_E110_{tag}_s15_{i}" for i in range(a.n_obs)]
    rec = {"peso_sangue": round(w["blood"], 3), "contrato": validate_task1_output(a, genes, min_cells=638, max_cells=5118)}
    p = OUT / f"prod_{tag}_s15/e12_5_E110_{tag}_s15_1500.h5ad"; p.parent.mkdir(parents=True, exist_ok=True); a.write_h5ad(p)
    rec |= {"arquivo": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} | profile(M, cls[r], fine[r], genes)
    res = json.loads((OUT / "prod_results.json").read_text()); res[f"{tag}_s15"] = rec
    (OUT / "prod_results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    # prod g2 → só o braço nofrz_g2 (γ 2/2); prod_s15 nofrz_g2 → sorteio 15%
    {"proxy": proxy, "prod": prod, "prod_s15": lambda: prod_s15(*sys.argv[2:])}[sys.argv[1]]()

