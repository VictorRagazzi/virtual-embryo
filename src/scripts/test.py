import anndata as ad

aligned = ad.read_h5ad("data/E105.h5ad")  # ou qualquer outro estágio
ref = ad.read_h5ad("data/E105.h5ad")


print("Aligned data shape:", aligned.shape)
print(aligned.obs.head())
print(aligned.obs.columns.tolist())