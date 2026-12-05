"""E075: Estratégia 1 — melhor configuração E10.5 (AE 512/48/256/200, small K=32, seed 53, γ=3, β=0)
retreinada com as transições reais E8.5→E9.5 e E9.5→E10.5 e rollout autorregressivo até E12.5.

Reaproveita o caminho de código de run_e029_grouped_official (dados, encoder, K-means, estados de grupo,
state_loss) e run_e031_selective_activation (scale_prediction = γ, generate_zero_weighted = β,
normalize_log1p_cp10k). Única mudança no treino: a loss é a média da state_loss das duas transições
(lote de 2 estados), com validação em partições de células disjuntas de cada estágio.

O GroupTransitionTransformer é markoviano: a entrada é só o estado de grupos do estágio de origem
(proporção, centros, dispersão, flag de vazio), sem tempo nem estado anterior. Por isso o rollout é:
    E10.5 real (pool) -> E11.5 previsto (n_e115 células) -> E12.5 previsto (n_cells células),
com as células E11.5 previstas passando pelo mesmo pipeline de entrada (seleção de genes, padronização,
encoder, K-means) que as reais. γ e β são aplicados em cada passo.

    uv run --no-sync python -m src.scripts.run_e075_rollout_e125 --output-dir outputs/population_transformer/E075/run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from src.approaches.population_transformer.nonlinear_pca import GroupTransitionTransformer, build_encoder
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import generate_zero_weighted, group_state, state_loss
from src.scripts.run_e031_selective_activation import scale_prediction
from src.scripts.e078_fixes import blood_prop_freeze_fn, clip_to_gene_max, erythroid_gamma_fn, gene_max_from_h5ad, globin_index
from src.scripts.e084_lineage_gate import GATE_SETS, make_gate
from src.scripts.e079_composition import cap_water_fill, split_scale_prediction, supported_composition, top_groups

T1_TEST = {"min_cells": 638, "max_cells": 5118, "genes_sha256_prefix": "807549e15be01989"}  # panels index.json (T1:test)


def fit_multi(pairs_train, pairs_val, args, device):
    """fit_model (run_e029) com várias transições: loss = média da state_loss por transição."""
    torch.manual_seed(args.model_seed)
    arch = ARCHITECTURES["small"]
    model = GroupTransitionTransformer(args.latent_dim, args.groups, arch["model_dim"], arch["heads"],
                                       arch["layers"], args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    ids = torch.arange(args.groups, device=device)[None]
    tens = lambda pairs: [(torch.tensor(f[None], device=device),
                           {k: torch.tensor(v, device=device) for k, v in t.items()}) for f, t in pairs]
    train, val = tens(pairs_train), tens(pairs_val)
    observed = lambda t: t["proportion"] > 0
    best, bad, history = float("inf"), 0, []
    checkpoint = args.output_dir / "small_checkpoint.pt"
    for epoch in range(args.epochs):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = [state_loss(model(x, ids), t, observed(t)) for x, t in train]
        loss = torch.stack(losses).mean(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_losses = [float(state_loss(model(x, ids), t, observed(t))) for x, t in val]
        validation = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": float(loss.detach()),
                        "train_losses": [float(v.detach()) for v in losses],
                        "validation_loss": validation, "validation_losses": val_losses})
        if validation < best - 1e-8:
            best, bad = validation, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_loss": validation,
                        "validation_losses": val_losses}, checkpoint)
        else:
            bad += 1
            if bad >= args.patience: break
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"]); model.eval()
    (args.output_dir / "small_history.json").write_text(json.dumps(history, indent=1) + "\n")
    return model, {"epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"]),
                   "validation_losses": saved["validation_losses"], "epochs_run": len(history)}


def group_support_of(expression, labels, groups):
    """Genes expressos por alguma célula de cada grupo (suporte do generate_zero_weighted)."""
    sup = np.zeros((groups, expression.shape[1]), dtype=bool)
    for g in range(groups):
        members = expression[labels == g]
        if len(members): sup[g] = (members > 0).any(0)
    return sup


def rollout_step(model, encoder, normalize, clusterer, source, support, n_out, gen_seed, gamma, beta, groups, device,
                 group_gamma_fn=None, prop_gamma=None, prop_cap=None, composition_diag=False, change_gate=None,
                 group_hook=None, self_anchor=False, prop_gamma_fn=None, return_selected=False):
    """Um passo: mesmo pipeline de entrada para células reais ou previstas; γ e β aplicados.

    E078: `group_gamma_fn(source, labels) -> γ por grupo` substitui `gamma` (padrão None = inalterado).
    E079: `prop_gamma` = γ das log-proporções (None = o mesmo γ dos centros, inalterado); `prop_cap` = teto por
    grupo na composição realizada (após zerar grupos sem origem e renormalizar; water-filling); `composition_diag`
    só acrescenta diagnósticos ao dict de retorno. Os três em None/False = comportamento original bit a bit.
    E084: `change_gate(anchor, change) -> change` restringe a mudança decodificada (None = inalterado).
    E110: `prop_gamma_fn(source, labels, base_prop_gamma) -> array(groups)` define o γ de proporção por grupo.
    E113: `return_selected=True` devolve também `selected` (índices das células sorteadas de `source`)."""
    ids = torch.arange(groups, device=device)[None]
    src_latent = encoder.transform(normalize(source))
    input_state, features, labels = group_state(src_latent, clusterer)
    with torch.no_grad(): raw = model(torch.tensor(features[None], device=device), ids)
    if group_gamma_fn is not None: gamma = group_gamma_fn(source, labels)
    if prop_gamma_fn is not None:
        prop_gamma = prop_gamma_fn(source, labels, gamma if prop_gamma is None else prop_gamma)
    raw_np = {k: v[0].cpu().numpy().astype(np.float32) for k, v in raw.items()}
    pred = (scale_prediction(raw_np, input_state, gamma) if prop_gamma is None
            else split_scale_prediction(raw_np, input_state, gamma, prop_gamma))
    comp = {}
    if prop_cap is not None or prop_gamma is not None or composition_diag:
        counts = np.bincount(labels, minlength=groups)
        sup, lost = supported_composition(pred["proportion"], counts)
        comp = {"prop_gamma": prop_gamma.tolist() if isinstance(prop_gamma, np.ndarray) else prop_gamma, "prop_cap": prop_cap, "mass_in_unsupported_groups": lost,
                "supported_groups": int((counts > 0).sum()), "target_max_before_cap": float(sup.max()),
                "target_top3_before_cap": top_groups(sup)}
        if prop_cap is not None:
            sup, comp["cap"] = cap_water_fill(sup, prop_cap)
            pred = dict(pred); pred["proportion"] = sup.astype(np.float32)
        comp |= {"target_max": float(sup.max()), "target_top3": top_groups(sup)}
    gen_res = generate_zero_weighted(pred, input_state, src_latent, source, labels, encoder, n_out,
                                     gen_seed, support, [beta],
                                     **({} if change_gate is None else {"change_gate": change_gate}),
                                     **({} if group_hook is None else {"group_hook": group_hook}),
                                     **({"self_anchor": True} if self_anchor else {}),
                                     **({"return_selected": True} if return_selected else {}))
    if return_selected:
        mats, out_groups, selected = gen_res
    else:
        mats, out_groups = gen_res
    out = normalize_log1p_cp10k(mats[float(beta)]); del mats
    info = {"input_proportion": input_state["proportion"].round(5).tolist(),
            "predicted_proportion": pred["proportion"].round(5).tolist(),
            "mean_center_shift_norm": float(np.linalg.norm(pred["latent_mean"] - input_state["latent_mean"], axis=1).mean())}
    if prop_gamma_fn is not None: info["prop_gamma_per_group"] = np.asarray(prop_gamma, dtype=np.float64).tolist()
    if comp:
        realized = np.bincount(out_groups, minlength=groups) / len(out_groups)
        info["composition"] = comp | {"realized_max": float(realized.max()), "realized_top3": top_groups(realized)}
    if return_selected:
        return out, out_groups, info, selected
    return out, out_groups, info


def population_stats(matrix, labels, groups):
    nz = matrix[matrix > 0]
    lib = np.expm1(matrix.astype(np.float64)).sum(1)
    return {"cells": int(matrix.shape[0]), "mean_expression": float(matrix.mean(dtype=np.float64)),
            "zero_fraction": float((matrix == 0).mean()), "min": float(matrix.min()), "max": float(matrix.max()),
            "nonzero_quantiles_50_90_99_999": [float(q) for q in np.quantile(nz, [.5, .9, .99, .999])],
            "cp10k_max_abs_error": float(np.abs(lib - 1e4).max()),
            "mean_detected_genes": float((matrix > 0).sum(1).mean()),
            "cells_max_above_7.78": int((matrix.max(1) > 7.78).sum()),
            "group_proportion": (np.bincount(labels, minlength=groups) / len(labels)).round(5).tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e85", type=Path, default=Path("data/E85.h5ad"))
    p.add_argument("--e95", type=Path, default=Path("data/E95.h5ad"))
    p.add_argument("--e105", type=Path, default=Path("data/E105.h5ad"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-cells", type=int, default=1024); p.add_argument("--validation-cells", type=int, default=256)
    p.add_argument("--input-genes", type=int, default=512); p.add_argument("--landmarks", type=int, default=256)
    p.add_argument("--latent-dim", type=int, default=48); p.add_argument("--groups", type=int, default=32)
    p.add_argument("--gamma", type=float, default=.002, help="kernel gamma (sem efeito no autoencoder)")
    p.add_argument("--ridge", type=float, default=.01); p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--patience", type=int, default=25); p.add_argument("--dropout", type=float, default=.05)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42, help="seed de dados/encoder/K-means/geração")
    p.add_argument("--model-seed", type=int, default=53)
    p.add_argument("--ae-hidden", type=int, default=256); p.add_argument("--ae-epochs", type=int, default=200)
    p.add_argument("--magnitude-gamma", type=float, default=3.0, help="γ aplicado em cada passo")
    p.add_argument("--beta", type=float, default=0.0, help="β (zero-change scale) em cada passo")
    p.add_argument("--n-cells", type=int, default=1500, help="células da saída E12.5 e do E10.5 in-sample")
    p.add_argument("--final-source-pool-cells", type=int, default=5000,
                   help="pool E9.5 do passo in-sample (igual ao original)")
    p.add_argument("--e115-cells", type=int, default=5000, help="células E11.5 previstas (= pool do passo 2)")
    p.add_argument("--step1-pool-cells", type=int, default=16667,
                   help="pool E10.5 real do passo 1 (razão pool/saída ≈ 5000/1500 do original)")
    p.add_argument("--encoder-stages", choices=["e85_e95_e105", "e85_e95"], default="e85_e95_e105",
                   help="estágios usados para genes/padronização/encoder/decoder/K-means")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--load-checkpoint", type=Path, default=None,
                   help="E077: carrega este small_checkpoint.pt em vez de treinar (encoder/K-means reconstruídos de forma determinística)")
    p.add_argument("--step-gammas", nargs=2, type=float, default=None, metavar=("G1", "G2"),
                   help="E077: γ do passo 1 (E10.5→E11.5) e do passo 2 (E11.5→E12.5); padrão = --magnitude-gamma nos dois")
    p.add_argument("--clip-gene-max", type=Path, default=None,
                   help="E078 A: limita cada gene do E12.5 final ao máximo deste .h5ad real (ex. data/E105.h5ad) e renormaliza")
    p.add_argument("--erythroid-gamma", choices=["none", "per_step", "step1_ids"], default="none",
                   help="E078 B: γ=--erythroid-step-gamma nos grupos eritroides (regra nas células de origem de cada passo, "
                        "ou flags do passo 1 reaproveitadas no passo 2)")
    p.add_argument("--erythroid-threshold", type=float, default=0.05)
    p.add_argument("--erythroid-step-gamma", type=float, default=1.0)
    p.add_argument("--prop-gammas", nargs=2, type=float, default=None, metavar=("P1", "P2"),
                   help="E079: γ das log-proporções no passo 1 e 2 (padrão = o γ do passo, aplicado a centros e proporções)")
    p.add_argument("--prop-cap", type=float, default=None,
                   help="E079: teto por grupo na composição realizada dos passos do rollout (water-filling)")
    p.add_argument("--lineage-gate", choices=["none", "blood", "all"], default="none",
                   help="E084: mudança decodificada dos marcadores só em células da própria linhagem "
                        "(blood = globinas; all = globinas + mesênquima + epitélio); limiares no pool E10.5 real")
    p.add_argument("--lineage-gate-factor", type=float, default=0.0,
                   help="E085: fator aplicado à mudança fora da linhagem (0 = zera, como no E084)")
    p.add_argument("--blood-inside-factor", type=float, default=1.0,
                   help="E101: fator na mudança das globinas dentro das células de sangue (1 = inalterado)")
    p.add_argument("--blood-inside-all", action="store_true",
                   help="E107: blood-inside-factor vale para todos os genes das células de sangue")
    p.add_argument("--blood-globin-extra", type=float, default=1.0,
                   help="E107b: fator extra nas globinas das células de sangue (exige --blood-inside-all)")
    p.add_argument("--blood-prop-freeze", action="store_true",
                   help="E110: γ de proporção = 0 nos grupos K-means de sangue (passos 1 e 2; não no in-sample)")
    p.add_argument("--self-anchor", action="store_true",
                   help="E106: âncora = própria célula sorteada (sem vizinho mais próximo)")
    p.add_argument("--composition-diag", action="store_true",
                   help="E079: só acrescenta diagnósticos de composição ao report.json (não muda os .h5ad)")
    args = p.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True); seed_all(args.seed, args.threads)
    if any("_ex" in path.name for path in (args.e85, args.e95, args.e105)): raise ValueError("E075 forbids _ex sources")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    t0 = time.time(); log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    # Mesmos sorteios de E8.5/E9.5 do original (tamanhos idênticos); E10.5 com seed + 2.
    e85, genes = read_partition(args.e85, (args.train_cells, args.validation_cells, 2048), args.seed)
    e95, g95 = read_partition(args.e95, (args.train_cells, args.validation_cells, 512), args.seed + 1)
    e105, g105 = read_partition(args.e105, (args.train_cells, args.validation_cells, 1), args.seed + 2)
    if not (np.array_equal(genes, g95) and np.array_equal(genes, g105)): raise ValueError("Gene order mismatch")
    genes_sha = hashlib.sha256("\n".join(genes).encode()).hexdigest()
    if not genes_sha.startswith(T1_TEST["genes_sha256_prefix"]): raise ValueError("gene order != official T1:test")
    stages = [e85, e95, e105]; enc_stages = stages if args.encoder_stages == "e85_e95_e105" else stages[:2]
    log("dados lidos")

    stacked = np.concatenate([s[0][0] for s in enc_stages]); variance = stacked.var(0)
    sel = np.sort(np.argpartition(variance, -args.input_genes)[-args.input_genes:])
    mean = stacked[:, sel].mean(0); scale = stacked[:, sel].std(0) + 1e-4; del stacked
    normalize = lambda x: ((x[:, sel] - mean) / scale).astype(np.float32)
    encoder = build_encoder("autoencoder", args.landmarks, args.latent_dim, args.gamma, args.ridge, args.seed,
                            hidden=args.ae_hidden, epochs=args.ae_epochs, layers=1, noise=0.0, lr=1e-3, dropout=0.0)
    encoder.fit_embedding(np.concatenate([normalize(s[0][0]) for s in enc_stages]))
    latent = [[encoder.transform(normalize(part[0])) for part in s[:2]] for s in stages]
    n_enc = len(enc_stages)
    encoder.fit_decoder([latent[i][0] for i in range(n_enc)], [stages[i][0][0] for i in range(n_enc)])
    clusterer = MiniBatchKMeans(args.groups, random_state=args.seed, n_init=5, batch_size=512).fit(
        np.concatenate([latent[i][0] for i in range(n_enc)]))
    states = [[group_state(latent[i][part], clusterer) for part in range(2)] for i in range(3)]
    log("encoder/K-means ajustados")

    # Transições: (estado origem features, estado alvo) para treino (parte 0) e validação (parte 1).
    pairs = lambda part: [(states[i][part][1], states[i + 1][part][0]) for i in range(2)]
    if args.load_checkpoint is None:
        model, ckpt = fit_multi(pairs(0), pairs(1), args, device); log(f"treino: {ckpt}")
    else:
        arch = ARCHITECTURES["small"]
        model = GroupTransitionTransformer(args.latent_dim, args.groups, arch["model_dim"], arch["heads"],
                                           arch["layers"], args.dropout).to(device)
        saved = torch.load(args.load_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"]); model.eval()
        ckpt = {"loaded": str(args.load_checkpoint), "epoch": int(saved["epoch"]), "validation_loss": float(saved["validation_loss"])}
        log(f"checkpoint carregado: {ckpt}")
    g1, g2 = args.step_gammas if args.step_gammas is not None else (args.magnitude_gamma, args.magnitude_gamma)
    ids = torch.arange(args.groups, device=device)[None]

    support_of = lambda expression, labels: group_support_of(expression, labels, args.groups)
    step = lambda source, support, n_out, gen_seed, gamma=args.magnitude_gamma: rollout_step(
        model, encoder, normalize, clusterer, source, support, n_out, gen_seed,
        gamma, args.beta, args.groups, device, **({"self_anchor": True} if args.self_anchor else {}))

    def save(matrix, groups, name, stage, extra, limits=None):
        a = ad.AnnData(matrix, obs={"group_id": groups.astype(str)}, var={"gene": genes}); a.var_names = genes
        a.obs_names = [f"{stage}_pred_{i}" for i in range(a.n_obs)]
        a.uns.update(experiment="E075", target_stage=stage, model="small", seed=args.seed, model_seed=args.model_seed,
                     magnitude_gamma=args.magnitude_gamma, beta=args.beta, sources=["E85.h5ad", "E95.h5ad", "E105.h5ad"],
                     external_ex_used=False, cell_pairing=False, **extra)
        if args.step_gammas is not None: a.uns["step_gammas"] = [g1, g2]  # só com a flag: padrão segue bit a bit
        if args.clip_gene_max is not None: a.uns["clip_gene_max"] = str(args.clip_gene_max)
        if args.erythroid_gamma != "none": a.uns["erythroid_gamma"] = args.erythroid_gamma
        contract = validate_task1_output(a, genes, **(limits or {}))
        path = args.output_dir / name; a.write_h5ad(path, compression="gzip")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        log(f"salvo {path} {contract}"); return {"path": str(path), "sha256": digest, "contract": contract}

    report = {"checkpoint": ckpt, "genes_sha256": genes_sha, "selected_genes": int(len(sel)), "steps": {}}
    # Sanidade in-sample: E9.5 (pool 5000, seed+1000, como o --final-e10 original) -> E10.5.
    pool95 = read_partition(args.e95, (args.final_source_pool_cells, 1, 1), args.seed + 1000)[0][0][0]
    sup95 = support_of(e95[0][0], states[1][0][2])
    m, g, info = step(pool95, sup95, args.n_cells, args.seed); del pool95
    report["steps"]["insample_e105"] = info | save(m, g, f"e10_5_insample_small_zero_{args.beta:g}_{args.n_cells}.h5ad",
                                                     "E10.5", {"note": "in-sample: E10.5 foi alvo de treino"})
    del m
    # Passo 1: E10.5 real -> E11.5 previsto.
    pool105, _ = read_partition(args.e105, (args.step1_pool_cells, 1, 1), args.seed + 1000)
    pool105 = pool105[0][0]; log(f"pool E10.5 {pool105.shape}")
    sup105 = support_of(e105[0][0], states[2][0][2])
    fn1 = fn2 = None; ery = {"step1": {}, "step2": {}}
    p1, p2 = args.prop_gammas if args.prop_gammas is not None else (None, None)
    gate = None if args.lineage_gate == "none" else make_gate(genes, pool105, GATE_SETS[args.lineage_gate], args.lineage_gate_factor,
                                                                  args.blood_inside_factor, **({"blood_inside_all": True} if args.blood_inside_all else {}),
                                                                  **({"blood_globin_extra": args.blood_globin_extra} if args.blood_globin_extra != 1.0 else {}))
    comp_kw = lambda pg: {"prop_gamma": pg, "prop_cap": args.prop_cap, "composition_diag": args.composition_diag} | (
        {} if gate is None else {"change_gate": gate}) | ({"self_anchor": True} if args.self_anchor else {}) | (
        {} if not args.blood_prop_freeze else {"prop_gamma_fn": blood_prop_freeze_fn(
            globin_index(genes), args.groups, args.erythroid_threshold, sink=blood_freeze_sink)})
    blood_freeze_sink = []
    comp_uns = {}  # só com as flags E079: padrão segue bit a bit
    if args.prop_gammas is not None: comp_uns["prop_gammas"] = [p1, p2]
    if args.prop_cap is not None: comp_uns["prop_cap"] = args.prop_cap
    if args.self_anchor: comp_uns["self_anchor"] = True
    if args.blood_prop_freeze: comp_uns["blood_prop_freeze"] = True
    if gate is not None: comp_uns["lineage_gate"] = args.lineage_gate; report["lineage_gate"] = gate.info
    if gate is not None and args.lineage_gate_factor != 0.0: comp_uns["lineage_gate_factor"] = args.lineage_gate_factor
    if gate is not None and args.blood_inside_factor != 1.0: comp_uns["blood_inside_factor"] = args.blood_inside_factor
    if gate is not None and args.blood_inside_all: comp_uns["blood_inside_all"] = True
    if gate is not None and args.blood_globin_extra != 1.0: comp_uns["blood_globin_extra"] = args.blood_globin_extra
    if args.erythroid_gamma != "none":
        gidx = globin_index(genes)
        fn1 = erythroid_gamma_fn(g1, gidx, args.groups, args.erythroid_threshold, args.erythroid_step_gamma, sink=ery["step1"])
    e115, g115, info = rollout_step(model, encoder, normalize, clusterer, pool105, sup105, args.e115_cells, args.seed,
                                    g1, args.beta, args.groups, device, group_gamma_fn=fn1, **comp_kw(p1))
    # amostra aleatória do pool (read_partition devolve linhas ordenadas; o prefixo seria enviesado)
    real105 = pool105[np.random.default_rng(args.seed).choice(len(pool105), min(args.e115_cells, len(pool105)), replace=False)]; lab105 = clusterer.predict(encoder.transform(normalize(real105))); del pool105
    report["steps"]["step1_e115"] = info | save(e115, g115, f"e11_5_pred_{args.e115_cells}.h5ad", "E11.5",
                                                {"rollout_step": 1, "input": "E10.5 real"} | comp_uns)
    # Passo 2: E11.5 previsto -> E12.5 previsto (mesmo pipeline de entrada; suporte do próprio E11.5 previsto).
    lab115 = clusterer.predict(encoder.transform(normalize(e115)))
    if args.erythroid_gamma != "none":
        fixed = ery["step1"]["flags"] if args.erythroid_gamma == "step1_ids" else None
        fn2 = erythroid_gamma_fn(g2, gidx, args.groups, args.erythroid_threshold, args.erythroid_step_gamma,
                                 fixed_flags=fixed, sink=ery["step2"])
    e125, g125, info = rollout_step(model, encoder, normalize, clusterer, e115, support_of(e115, lab115), args.n_cells,
                                    args.seed, g2, args.beta, args.groups, device, group_gamma_fn=fn2, **comp_kw(p2))
    if args.erythroid_gamma != "none": report["erythroid"] = ery
    if args.blood_prop_freeze: report["blood_prop_freeze"] = blood_freeze_sink
    if args.clip_gene_max is not None:
        e125, report["clip"] = clip_to_gene_max(e125, gene_max_from_h5ad(args.clip_gene_max)); log(f"clip: {report['clip']}")
    report["steps"]["step2_e125"] = info | save(
        e125, g125, f"e12_5_rollout_small_zero_{args.beta:g}_{args.n_cells}.h5ad", "E12.5",
        {"rollout_step": 2, "input": "E11.5 previsto"} | comp_uns,
        # E099: pool > limite do painel é intermediário (o arquivo submetido é sorteado e validado depois); n ≤ 5118 = igual
        {"min_cells": T1_TEST["min_cells"], "max_cells": max(T1_TEST["max_cells"], args.n_cells)})
    lab125 = clusterer.predict(encoder.transform(normalize(e125)))
    real95 = e95[0][0]; real85 = e85[0][0]
    report["stats"] = {
        "E8.5_real_train": population_stats(real85, states[0][0][2], args.groups),
        "E9.5_real_train": population_stats(real95, states[1][0][2], args.groups),
        f"E10.5_real_pool_random{len(real105)}": population_stats(real105, lab105, args.groups),
        "E11.5_pred": population_stats(e115, lab115, args.groups),
        "E12.5_pred": population_stats(e125, lab125, args.groups)}
    report["minutes"] = round((time.time() - t0) / 60, 1)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    log("fim")


if __name__ == "__main__":
    main()
