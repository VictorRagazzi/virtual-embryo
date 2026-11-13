"""E083: de onde vem a inflação de sangue (e de outras linhagens) no rollout E10.5 → E11.5 → E12.5 (só inferência).

Refaz o pipeline do E075 (encoder/K-means nos três estágios, checkpoint carregado) e, em cada passo, mede a fração de
cada linhagem em cinco populações:
  pool      células de origem do passo;
  sorteio   células sorteadas pelas proporções previstas (efeito de composição);
  ancora    vizinho mais próximo, no latente de origem, do latente previsto: é a célula cuja expressão é copiada
            (`decode_zero_weighted_change`), e pode não ser a célula sorteada (efeito de reancoragem);
  saida     âncora + mudança decodificada, renormalizada (saída real do passo; efeito do decoder);
  sem_troca contrafactual: a célula sorteada como âncora + mudança decodificada a partir do próprio latente dela.
Linhagem = fração de contagens dos marcadores acima do p90 do E10.5 real (como no E079/E080); sangue também por
globina ≥5%. A saída de cada passo vem do `rollout_step` inalterado e é comparada bit a bit com o arquivo do E080.

    uv run --no-sync python -m src.scripts.analyze_e083_blood_origin
"""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

from src.approaches.population_transformer.anchored import weighted_population_without_replacement
from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
from src.scripts.analyze_e079_production import LINEAGES, lineage_shares
from src.scripts.e078_fixes import globin_index, globin_share
from src.scripts.e079_composition import split_scale_prediction
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e031_selective_activation import scale_prediction
from src.scripts.run_e075_rollout_e125 import group_support_of, rollout_step

P = Path("outputs/population_transformer")
OUT = P / "E083"
CKPT = P / "E077/e075_small_checkpoint_used.pt"
ARMS = {"g1_g1_p15": ((1.0, 1.0), (1.5, 1.5), P / "E080/prod_g1_g1_p15_none"),
        "g3_g2_same": ((3.0, 2.0), (None, None), P / "E079/prod_g3_g2_same_none")}
SEED, GROUPS = 42, 32


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); seed_all(SEED, 4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e85, genes = read_partition(Path("data/E85.h5ad"), (1024, 256, 2048), SEED)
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
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=False)["state_dict"]); model.eval()
    ids = torch.arange(GROUPS, device=device)[None]

    pool105 = read_partition(Path("data/E105.h5ad"), (16667, 1, 1), SEED + 1000)[0][0][0]
    sup105 = group_support_of(e105[0][0], lab105_train, GROUPS)
    lin_idx = {k: np.array([i for i, g in enumerate(genes) if g in set(v)]) for k, v in LINEAGES.items()}
    gidx = globin_index(genes)
    thr = {k: float(np.quantile(s, .9)) for k, s in lineage_shares(pool105, lin_idx).items()}
    sel_set = set(sel.tolist())
    marker_in_input = {k: f"{sum(int(i) in sel_set for i in v)}/{len(v)}" for k, v in lin_idx.items()}

    def profile(matrix):
        d = {k: 100 * float((s > thr[k]).mean()) for k, s in lineage_shares(matrix, lin_idx).items()}
        g = globin_share(matrix, gidx)
        return d | {"blood_ge5": 100 * float((g >= .05).mean()), "blood_ge20": 100 * float((g >= .20).mean())}

    def decode(pred_latent, anchor_latent, anchor_expr):
        change = encoder.inverse_transform(pred_latent) - encoder.inverse_transform(anchor_latent)
        out = np.maximum(anchor_expr + change, 0); out[anchor_expr == 0] = 0  # β=0
        return normalize_log1p_cp10k(out.astype(np.float32)), change

    def instrumented(source, support, n_out, gamma, prop_gamma, ref_path):
        out, out_groups, _ = rollout_step(model, encoder, normalize, clusterer, source, support, n_out, SEED, gamma, 0.0,
                                          GROUPS, device, prop_gamma=prop_gamma, composition_diag=True)
        src_latent = encoder.transform(normalize(source))
        state, features, labels = group_state(src_latent, clusterer)
        with torch.no_grad(): raw = model(torch.tensor(features[None], device=device), ids)
        raw = {k: v[0].cpu().numpy().astype(np.float32) for k, v in raw.items()}
        pred = scale_prediction(raw, state, gamma) if prop_gamma is None else split_scale_prediction(raw, state, gamma, prop_gamma)
        supported = pred["proportion"].copy(); supported[np.bincount(labels, minlength=GROUPS) == 0] = 0
        supported /= supported.sum()
        chosen = weighted_population_without_replacement(supported, labels, n_out, SEED)
        groups = labels[chosen]
        sc = pred["latent_dispersion"][groups] / np.maximum(state["latent_dispersion"][groups], 1e-4)
        new = (pred["latent_mean"][groups] + (src_latent[chosen] - state["latent_mean"][groups]) * np.clip(sc, 0, 3)).astype(np.float32)
        near = NearestNeighbors(n_neighbors=1).fit(src_latent).kneighbors(new, return_distance=False).ravel()
        redo, change = decode(new, src_latent[near], source[near])
        noswap, change_own = decode(new, src_latent[chosen], source[chosen])
        anchor_blood = globin_share(source[near], gidx) >= .05
        chosen_blood = globin_share(source[chosen], gidx) >= .05
        out_blood = globin_share(out, gidx) >= .05
        rec = {"identical_to_reference_file": bool(np.array_equal(np.asarray(ad.read_h5ad(ref_path).X), out)),
               "reimplementation_matches_step": bool(np.array_equal(redo, out)),
               "populations": {"pool": profile(source), "sorteio": profile(source[chosen]), "ancora": profile(source[near]),
                               "saida": profile(out), "sem_troca": profile(noswap)},
               "anchor_differs_from_chosen_pct": 100 * float((near != chosen).mean()),
               "anchor_group_differs_pct": 100 * float((labels[near] != groups).mean()),
               "latent_shift_norm_mean": float(np.linalg.norm(new - src_latent[chosen], axis=1).mean()),
               "blood_flow_pct_of_output": {
                   "sorteada_sangue": 100 * float(chosen_blood.mean()),
                   "ancora_sangue_sorteada_nao": 100 * float((anchor_blood & ~chosen_blood).mean()),
                   "ancora_nao_sorteada_sangue": 100 * float((~anchor_blood & chosen_blood).mean()),
                   "saida_sangue_ancora_nao": 100 * float((out_blood & ~anchor_blood).mean()),
                   "saida_nao_ancora_sangue": 100 * float((~out_blood & anchor_blood).mean())},
               "globin_decoded_change_mean_log": {"ancora_sangue": float(change[anchor_blood][:, gidx].mean()) if anchor_blood.any() else None,
                                                  "ancora_nao_sangue": float(change[~anchor_blood][:, gidx].mean())},
               "globin_share_median_pct": {"ancora": 100 * float(np.median(globin_share(source[near], gidx))),
                                           "saida": 100 * float(np.median(globin_share(out, gidx)))},
               "top_anchor_reuse": int(np.bincount(near).max()), "unique_anchors": int(len(np.unique(near)))}
        return out, rec

    report = {"thresholds_p90_E10.5_real": thr, "lineage_markers_in_512_input_genes": marker_in_input,
              "globins_in_512_input_genes": f"{sum(int(i) in sel_set for i in gidx)}/{len(gidx)}", "arms": {}}
    for name, ((g1, g2), (p1, p2), ref) in ARMS.items():
        e115, r1 = instrumented(pool105, sup105, 5000, g1, p1, ref / "e11_5_pred_5000.h5ad")
        lab115 = clusterer.predict(encoder.transform(normalize(e115)))
        _, r2 = instrumented(e115, group_support_of(e115, lab115, GROUPS), 1500, g2, p2, ref / "e12_5_rollout_small_zero_0_1500.h5ad")
        report["arms"][name] = {"step1_E10.5_to_E11.5": r1, "step2_E11.5_to_E12.5": r2}
        for step, r in report["arms"][name].items():
            print(f"\n== {name} {step}  idêntico ao arquivo: {r['identical_to_reference_file']}  reimplementação: {r['reimplementation_matches_step']}")
            keys = list(r["populations"]["pool"])
            print(f"{'':10}" + "".join(f"{k[:11]:>12}" for k in keys))
            for pop, d in r["populations"].items(): print(f"{pop:10}" + "".join(f"{d[k]:12.1f}" for k in keys))
            print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k not in ("populations",)})
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print("\nmarcadores nos 512 genes de entrada:", marker_in_input, report["globins_in_512_input_genes"])


if __name__ == "__main__":
    main()
