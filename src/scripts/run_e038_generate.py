"""Generate an E10.5 candidate using a frozen E038 cell-delta model."""
import argparse
from pathlib import Path
import hashlib
import anndata as ad
import joblib
import numpy as np
import torch

from src.approaches.population_transformer.anchored import weighted_population_without_replacement
from src.approaches.population_transformer.group_cell_deltas import GroupCellDeltaTransformer
from src.approaches.population_transformer.group_cell_sets import sample_group_cells
from src.approaches.population_transformer.nonlinear_pca import decode_zero_weighted_change
from src.m0_contract import validate_task1_output
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e029_generate import normalize_log1p_cp10k
from src.scripts.run_e029_grouped_official import group_state
from src.scripts.run_e038_group_cell_deltas import set_input, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['small', 'medium', 'large'], default='large')
    name = parser.parse_args().model
    seed_all(42, 4)
    root = Path(f'outputs/population_transformer/E038/final_{name}_beta0.1_seed42_n1500')
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'e10_5_delta_cells_{name}_beta0.1_1500.h5ad'
    if path.exists():
        raise FileExistsError(path)
    old = Path('outputs/population_transformer/E038/seed42_pca32_k32_s128_n512')
    representation = Path('outputs/population_transformer/E037/seed42_pca32_k32_s128_n512/representation.joblib')
    inputs = [Path('data/E85.h5ad'), Path('data/E95.h5ad'), representation, old/f'{name}_checkpoint.pt']
    def hashes():
        result = {}
        for item in inputs:
            with item.open('rb') as stream:
                result[str(item)] = hashlib.file_digest(stream, 'sha256').hexdigest()
        return result
    before = hashes()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    saved = torch.load(inputs[-1], map_location=device, weights_only=False)
    model = GroupCellDeltaTransformer(saved['latent_dim'], saved['groups'], **saved['architecture'], dropout=.05).to(device)
    model.load_state_dict(saved['state_dict']); model.eval()
    rep = joblib.load(representation)
    enc, km = rep['encoder'], rep['clusterer']
    def predict(z):
        state, _, labels = group_state(z, km)
        context, valid, _ = sample_group_cells(z, labels, 32, 128, 44)
        queries, query_valid, rows = sample_group_cells(z, labels, 32, int(np.bincount(labels, minlength=32).max()), 44)
        assert query_valid.sum() == len(z)
        with torch.no_grad():
            out = model(*set_input(context, valid, state['proportion'], device),
                        torch.tensor(queries[None], device=device), torch.tensor(query_valid[None], device=device))
        future = np.empty_like(z)
        future[rows[query_valid]] = out['cells'][0].cpu().numpy()[query_valid]
        return future, out['proportion'][0].cpu().numpy(), labels
    local = np.load(old/f'{name}_latent_prediction.npz')
    replay, replay_prop, _ = predict(local['source'])
    replay_error = float(np.max(np.abs(replay-local['future'])))
    assert np.allclose(replay, local['future'], atol=1e-6, rtol=1e-6)
    assert np.allclose(replay_prop, local['group_proportion'], atol=1e-6, rtol=1e-6)
    write_json(root/'config.json', {'experiment':'E038', 'model':name, 'seed':42, 'beta':.1,
        'source_stage':'E9.5', 'predicted_stage':'E10.5', 'source_pool':5000, 'source_seed':1042,
        'support_partition':[1024,256,512], 'support_seed':43, 'context_seed':44,
        'context_cells':128, 'groups':32, 'latent_dim':32, 'cells':1500,
        'checkpoint':str(inputs[-1]), 'representation':str(representation), 'device':str(device),
        'retrained':False, 'authorization':f'User requested {name} candidate despite partial local gate'})
    print('Frozen checkpoint replay verified; reading E9.5 source pool.', flush=True)
    train, genes = read_partition(Path('data/E95.h5ad'), (1024,256,512), 43)
    source, source_genes = read_partition(Path('data/E95.h5ad'), (5000,1,1), 1042)
    reference = ad.read_h5ad(old/'reference.h5ad', backed='r')
    assert np.array_equal(genes, source_genes) and np.array_equal(genes, reference.var_names)
    reference.file.close()
    def encode(x):
        return enc.transform(((x[:,rep['selected_genes']]-rep['mean'])/rep['scale']).astype(np.float32))
    support = np.zeros((32,len(genes)), dtype=bool)
    train_labels = km.predict(encode(train[0][0]))
    for group in range(32):
        members = train[0][0][train_labels==group]
        if len(members):
            support[group] = (members>0).any(0)
    z = encode(source[0][0])
    future, proportions, labels = predict(z)
    supported = proportions.copy()
    supported[np.bincount(labels,minlength=32)==0] = 0
    supported /= supported.sum()
    selected = weighted_population_without_replacement(supported, labels, 1500, 42)
    matrix = normalize_log1p_cp10k(decode_zero_weighted_change(enc, future[selected], z[selected],
        source[0][0][selected], labels[selected], support, .1))
    data = ad.AnnData(matrix, obs={'group_id':labels[selected].astype(str)})
    data.var_names = genes
    data.uns.update(experiment='E038', model=f'delta_cells_{name}', seed=42, beta=.1, predicted_stage='E10.5')
    contract = validate_task1_output(data, genes, min_cells=1500, max_cells=1500)
    unique = len(np.unique(matrix, axis=0))
    error = float(np.max(np.abs(np.expm1(matrix).sum(1)-10000)))
    assert unique==1500 and error<=.01 and np.isfinite(future).all()
    data.write_h5ad(path, compression='gzip')
    reread = ad.read_h5ad(path)
    assert np.array_equal(reread.X, matrix)
    validate_task1_output(reread, genes, min_cells=1500, max_cells=1500)
    after = hashes()
    assert before==after
    with path.open('rb') as stream:
        output_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    np.savez_compressed(root/'latent_prediction.npz', source=z, future=future, labels=labels,
                        group_proportion=proportions, selected_source_rows=selected)
    write_json(root/'validation.json', {'contract':contract, 'unique_cells':unique,
        'cp10k_max_abs_error':error, 'local_replay_max_abs_error':replay_error,
        'original_inputs_unchanged':True, 'input_hashes':before, 'output_sha256':output_hash,
        'output':str(path), 'zero_fraction':float((matrix==0).mean()), 'readback_exact':True,
        'official_score':None, 'local_joint_quality_gate_passed':False})
    print(f'Saved and validated: {path}; CP10k error={error}; replay error={replay_error}', flush=True)


if __name__ == '__main__':
    main()
