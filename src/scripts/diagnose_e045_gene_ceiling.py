"""E045 diagnostic: ceilings of the gene-direction cosine (train/validation partitions, seed 42)."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from src.approaches.population_transformer.nonlinear_pca import ApproximateKernelPCA
from src.approaches.population_transformer.gene_space_loss import group_pseudobulk_delta, group_weights
from src.scripts.run_e028_official_only import read_partition, seed_all
from src.scripts.run_e029_grouped_official import group_state
seed_all(42, 4)
e85, genes = read_partition("data/E85.h5ad", (1024, 256, 2048), 42)
e95, _ = read_partition("data/E95.h5ad", (1024, 256, 512), 43)
stacked = np.concatenate([e85[0][0], e95[0][0]]); sel = np.sort(np.argpartition(stacked.var(0), -512)[-512:])
mean = stacked[:, sel].mean(0); scale = stacked[:, sel].std(0) + 1e-4
norm = lambda x: ((x[:, sel] - mean) / scale).astype(np.float32)
enc = ApproximateKernelPCA(256, 32, .002, .01, 42); enc.fit_embedding(np.concatenate([norm(e85[0][0]), norm(e95[0][0])]))
lat = [[enc.transform(norm(p[0])) for p in st] for st in (e85, e95)]
enc.fit_decoder([lat[0][0], lat[1][0]], [e85[0][0], e95[0][0]])
km = MiniBatchKMeans(32, random_state=42, n_init=5, batch_size=512).fit(np.concatenate([lat[0][0], lat[1][0]]))
W = enc.decoder_[:-1].astype(np.float64)
Q, _ = np.linalg.qr(W.T)  # orthonormal basis of the decoder row space
def cos(a, b): return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
for part, name in ((0, "train"), (1, "validation")):
    s0, _, l0 = group_state(lat[0][part], km); s1, _, l1 = group_state(lat[1][part], km)
    delta, present = group_pseudobulk_delta(e85[part][0], l0, e95[part][0], l1, 32); w = group_weights(s1["proportion"], present)
    d = delta.astype(np.float64)
    oracle = cos((s1["latent_mean"] - s0["latent_mean"]) @ W, d)
    proj = cos(d @ Q @ Q.T, d)
    print(name, "groups present", int(present.sum()),
          "| 1-cos oracle latent delta %.3f" % ((1 - oracle) @ w), "| 1-cos best in decoder span %.3f" % ((1 - proj) @ w),
          "| median cells/group E8.5 %d E9.5 %d" % (np.median(np.bincount(l0, minlength=32)[present]), np.median(np.bincount(l1, minlength=32)[present])))
# split-half noise floor on train: cosine between two halves' deltas
rng = np.random.default_rng(0)
s0, _, l0 = group_state(lat[0][0], km); s1, _, l1 = group_state(lat[1][0], km)
i0 = rng.permutation(1024); i1 = rng.permutation(1024)
da, pa = group_pseudobulk_delta(e85[0][0][i0[:512]], l0[i0[:512]], e95[0][0][i1[:512]], l1[i1[:512]], 32)
db, pb = group_pseudobulk_delta(e85[0][0][i0[512:]], l0[i0[512:]], e95[0][0][i1[512:]], l1[i1[512:]], 32)
p = pa & pb; w = group_weights(s1["proportion"], p)
print("split-half 1-cos of real deltas (noise floor, half size): %.3f" % ((1 - cos(da.astype(float), db.astype(float))) @ w))
