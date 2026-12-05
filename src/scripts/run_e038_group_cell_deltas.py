"""E038: cell-set outputs via deltas and unordered within-group distribution loss."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import torch
from veckit import score

from src.approaches.population_transformer.anchored import weighted_population_without_replacement
from src.approaches.population_transformer.group_cell_deltas import GroupCellDeltaTransformer, cell_delta_loss
from src.approaches.population_transformer.group_cell_sets import sample_group_cells
from src.approaches.population_transformer.nonlinear_pca import decode_zero_weighted_change
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import ARCHITECTURES, read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e037_group_cell_sets import write_json
from src.scripts.run_m3_known_population import expression_metrics


def set_input(cells, valid, proportion, device):
    return (torch.tensor(cells[None], device=device), torch.tensor(valid[None], device=device),
            torch.tensor(proportion[None], device=device), torch.arange(len(proportion), device=device)[None])


def fit(name, arch, inputs, targets, target_masks, target_props, directions, quantiles, args, device):
    torch.manual_seed(args.seed)
    model = GroupCellDeltaTransformer(32, 32, arch["model_dim"], arch["heads"], arch["layers"], .05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    path = args.output_dir / f"{name}_checkpoint.pt"
    if args.resume and path.exists():
        saved = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"]); model.eval()
        return model, {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                       "parameters": sum(p.numel() for p in model.parameters())}
    history, best, bad = [], float("inf"), 0
    for epoch in range(250):
        model.train(); opt.zero_grad(set_to_none=True)
        pred = model(*inputs[0])
        loss, terms = cell_delta_loss(pred, inputs[0][1], targets[0], target_masks[0], target_props[0], directions, quantiles, .01)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite training loss in {name}")
        loss.backward(); opt.step(); model.eval()
        with torch.no_grad():
            vl, vt = cell_delta_loss(model(*inputs[1]), inputs[1][1], targets[1], target_masks[1], target_props[1], directions, quantiles, .01)
        validation = float(vl)
        if not np.isfinite(validation):
            raise ValueError(f"Nonfinite validation loss in {name}")
        history.append({"epoch": epoch, "train_loss": float(loss.detach()), "validation_loss": validation,
                        "train_terms": {k: float(v.detach()) for k, v in terms.items()},
                        "validation_terms": {k: float(v) for k, v in vt.items()}})
        if validation < best - 1e-8:
            best, bad = validation, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "validation_loss": best,
                        "architecture": arch, "seed": args.seed, "latent_dim": 32, "groups": 32,
                        "context_cells": 128}, path)
        else:
            bad += 1
        if epoch % 50 == 0:
            print(f"{name} epoch{epoch}: train={float(loss.detach()):.6f} validation={validation:.6f}", flush=True)
        if bad >= 25:
            break
    saved = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"]); model.eval()
    write_json(args.output_dir / f"{name}_history.json", history)
    return model, {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                   "parameters": sum(p.numel() for p in model.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/population_transformer/E038/seed42_pca32_k32_s128_n512"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); root = args.output_dir; root.mkdir(parents=True, exist_ok=True)
    old_root = Path("outputs/population_transformer/E037/seed42_pca32_k32_s128_n512")
    config = vars(args) | {"latent_dim": 32, "groups": 32, "context_cells": 128, "train_cells": 1024,
        "validation_cells": 256, "source_pool_cells": 2048, "test_cells": 512, "beta": .1,
        "architectures": ARCHITECTURES, "epochs": 250, "patience": 25, "dropout": .05,
        "learning_rate": .001, "weight_decay": .0001, "delta_regularization_weight": .01,
        "loss_weights": {"mean": 1., "dispersion": 1., "sliced_wasserstein": 1., "proportion": 1.},
        "projection_count": 64, "quantile_count": 64, "source_set_seeds": [args.seed, args.seed+1, args.seed+2],
        "target_set_seeds": [args.seed+100, args.seed+101, args.seed+102], "scorer_seed": 0,
        "output": "per-cell latent delta, future cell set and separate group proportions",
        "loss_group_weighting": "equal weight among groups occupied on both sides; no cell pairing",
        "decoder": "unchanged E032 nearest-anchor zero-weighted decoder; only latent predictions change",
        "full_source_queries": True, "representation_source": str(old_root / "representation.joblib")}
    if (root / "config.json").exists():
        if not args.resume:
            raise ValueError("Use a fresh output directory")
        previous = json.loads((root / "config.json").read_text())
        assert {k: str(v) if isinstance(v, Path) else v for k, v in config.items() if k != "resume"} == {k:v for k,v in previous.items() if k != "resume"}
        write_json(root / "resume_config.json", config)
    else:
        write_json(root / "config.json", config)
    seed_all(args.seed, args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    hashes = {}
    for p in ["data/E85.h5ad", "data/E95.h5ad", str(old_root / "representation.joblib"), __file__,
              "src/approaches/population_transformer/group_cell_deltas.py"]:
        with Path(p).open("rb") as stream:
            hashes[p] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(root / ("resume_provenance.json" if args.resume else "provenance.json"), {"hashes": hashes,
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None})
    started = time.monotonic()
    e85, genes = read_partition(Path("data/E85.h5ad"), (1024,256,2048), args.seed)
    e95, g95 = read_partition(Path("data/E95.h5ad"), (1024,256,512), args.seed+1)
    assert np.array_equal(genes, g95)
    rep = joblib.load(old_root / "representation.joblib"); enc, km = rep["encoder"], rep["clusterer"]
    normalize = lambda x: ((x[:, rep["selected_genes"]] - rep["mean"]) / rep["scale"]).astype(np.float32)
    latent = [[enc.transform(normalize(p[0])) for p in stage] for stage in [e85,e95]]
    states = [[group_state(z, km) for z in stage] for stage in latent]
    inputs, targets, masks, props, sampling = [], [], [], [], {}
    for part, name in enumerate(["train","validation","test"]):
        cells, valid, rows = sample_group_cells(latent[0][part], states[0][part][2], 32, 128, args.seed+part)
        target, target_mask, target_rows = sample_group_cells(latent[1][part], states[1][part][2], 32,128,args.seed+100+part)
        inputs.append(set_input(cells,valid,states[0][part][0]["proportion"],device))
        targets.append(torch.tensor(target[None],device=device)); masks.append(torch.tensor(target_mask[None],device=device))
        props.append(torch.tensor(states[1][part][0]["proportion"][None],device=device))
        np.savez_compressed(root/f"{name}_sets.npz",source_rows=rows,source_valid=valid,target_rows=target_rows,target_valid=target_mask)
        common = valid.any(1) & target_mask.any(1)
        sampling[name] = {"source_sampled":int(valid.sum()),"target_sampled":int(target_mask.sum()),
            "common_groups":int(common.sum()),"source_empty_groups":int((~valid.any(1)).sum()),
            "target_empty_groups":int((~target_mask.any(1)).sum()),
            "target_mass_without_source":float(states[1][part][0]["proportion"][~valid.any(1)].sum()),
            "source_counts":np.bincount(states[0][part][2],minlength=32).tolist(),
            "target_counts":np.bincount(states[1][part][2],minlength=32).tolist()}
    write_json(root/"sampling.json",sampling)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    directions = torch.nn.functional.normalize(torch.randn(64,32,generator=generator,device=device),dim=1)
    quantiles = (torch.arange(64,device=device,dtype=torch.float32)+.5)/64
    np.savez_compressed(root/"loss_projections.npz",directions=directions.cpu().numpy(),quantiles=quantiles.cpu().numpy())
    for name,matrix,labels in [("reference",e85[2][0][:512],e85[2][1][:512]),("target",e95[2][0],e95[2][1])]:
        old = ad.read_h5ad(old_root/f"{name}.h5ad")
        assert np.array_equal(matrix,old.X) and np.array_equal(genes,old.var_names)
        data = ad.AnnData(matrix,obs={"celltype":labels}); data.var_names=genes
        data.write_h5ad(root/f"{name}.h5ad",compression="gzip")
    source_labels = states[0][2][2]
    maximum = int(np.bincount(source_labels,minlength=32).max())
    all_cells,all_valid,all_rows = sample_group_cells(latent[0][2],source_labels,32,maximum,args.seed+2)
    assert all_valid.sum()==2048
    query_cells=torch.tensor(all_cells[None],device=device); query_valid=torch.tensor(all_valid[None],device=device)
    support=np.zeros((32,len(genes)),dtype=bool)
    for group in range(32):
        members=e95[0][0][states[1][0][2]==group]
        if len(members): support[group]=(members>0).any(0)
    metrics,checks,checkpoints = {},{},{}
    old_metrics=json.loads((old_root/"metrics.json").read_text())["metrics"]
    for name,arch in ARCHITECTURES.items():
        print(f"Training delta-set {name}",flush=True)
        model,checkpoint=fit(name,arch,inputs,targets,masks,props,directions,quantiles,args,device)
        checkpoints[name]=checkpoint
        with torch.no_grad():
            pred=model(*inputs[2],query_cells,query_valid)
            test_loss,test_terms=cell_delta_loss(pred,query_valid,targets[2],masks[2],props[2],directions,quantiles,.01)
        future=np.empty_like(latent[0][2]); future[all_rows[all_valid]]=pred["cells"][0].cpu().numpy()[all_valid]
        proportions=pred["proportion"][0].cpu().numpy().astype(np.float32)
        assert np.isfinite(future).all() and np.isfinite(proportions).all() and np.isclose(proportions.sum(),1)
        supported=proportions.copy(); supported[np.bincount(source_labels,minlength=32)==0]=0; supported/=supported.sum()
        selected=weighted_population_without_replacement(supported,source_labels,512,args.seed)
        labels=source_labels[selected]
        matrix=decode_zero_weighted_change(enc,future[selected],latent[0][2][selected],e85[2][0][selected],labels,support,.1)
        matrix=normalize_log1p_cp10k(matrix)
        data=ad.AnnData(matrix,obs={"group_id":labels.astype(str)}); data.var_names=genes
        data.uns.update(experiment="E038",model=name,seed=args.seed,beta=.1,cell_pairing=False,external_ex_used=False)
        contract=validate_task1_output(data,genes,min_cells=512,max_cells=512)
        unique=len(np.unique(matrix,axis=0)); error=float(np.max(np.abs(np.expm1(matrix).sum(1)-10000)))
        assert unique==512 and error<=.01 and matrix.dtype==np.float32 and np.isfinite(matrix).all() and (matrix>=0).all()
        path=root/f"{name}.h5ad"; data.write_h5ad(path,compression="gzip")
        np.savez_compressed(root/f"{name}_latent_prediction.npz",future=future,source=latent[0][2],group_proportion=proportions,
                            labels=source_labels,selected_source_rows=selected)
        result=score(task="T1",input=str(path),target=str(root/"target.h5ad"),reference=str(root/"reference.h5ad"),seed=0)
        write_json(root/f"veckit_{name}.json",result)
        metrics[name]=result["metrics"]|expression_metrics(matrix,e95[2][0],args.seed)
        checks[name]={"contract":contract,"unique_cells":unique,"cp10k_max_abs_error":error,"zero_fraction":float((matrix==0).mean()),
            "test_distribution_loss":float(test_loss),"test_loss_terms":{k:float(v) for k,v in test_terms.items()},
            "mean_squared_latent_delta":float(np.square(future-latent[0][2]).mean()),"all_source_queries":len(future)}
        write_json(root/"metrics.json",{"metrics":metrics,"checkpoints":checkpoints,"checks":checks,"E037_comparators":old_metrics})
        print(f"Local delta-set {name}: {result['metrics']}",flush=True)
        del model
    rows=[]
    for name,values in {**old_metrics,**{f"delta_cells_{k}":v for k,v in metrics.items()}}.items():
        rows.append({"model":name,**{k:values[k] for k in ["de_score","de_direction","mmd_u","variogram"]}})
    with (root/"comparison.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    base=old_metrics["summary_small"]
    passed=[name for name,v in metrics.items() if v["de_score"]>=base["de_score"] and v["de_direction"]>=base["de_direction"]
            and v["mmd_u"]<=base["mmd_u"] and v["variogram"]<=base["variogram"] and any(v[k]!=base[k] for k in ["de_score","de_direction","mmd_u","variogram"])]
    data_unchanged=True
    for p,sha in hashes.items():
        if p.startswith("data/"):
            with Path(p).open("rb") as stream: data_unchanged &= hashlib.file_digest(stream,"sha256").hexdigest()==sha
    assert data_unchanged
    write_json(root/"validation.json",{"populations":3,"checks":checks,"primary_gain_gate_passed_by":passed,
        "same_reference_target_as_E037":True,"original_data_hashes_unchanged":data_unchanged,
        "elapsed_seconds":time.monotonic()-started,"peak_cpu_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        "peak_cuda_allocated_mb":torch.cuda.max_memory_allocated()/1024**2 if device.type=="cuda" else None,
        "interpretation":"Known E8.5-to-E9.5 transition; held-out cells, not held-out stage or E10.5 score"})


if __name__=="__main__": main()
