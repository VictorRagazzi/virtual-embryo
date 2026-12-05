"""E086: classificador kNN de tipo celular (rótulo fino oficial) e sorteio ponderado por classe.

Os rótulos só decidem o sorteio das células; não entram em nenhum arquivo de saída.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.scripts.run_e028_official_only import read_partition

# Mapa fixado antes de rodar (decisão do responsável); rótulo fora do mapa -> erro.
CLASS_LABELS = {
    "cardiac": ("Endocardium", "Endocardium-1", "Endocardium-2", "EndoMT Endocardium", "Epicardium",
                "Proepicardium", "Early VIC", "JCF"),
    "blood": ("Blood",),
    "surrounding": ("Foregut", "Gut Endoderm", "Hepatocyte", "Surface Ectoderm", "Epithelium", "Paraxial Mesoderm",
                    "Neural Tube", "EXEM", "ST", "pPHM", "aPHM"),
    "ambiguous": ("pSHF", "aSHF", "Pericardium", "NCC", "NCC-derived", "BEC", "Macrophage", "Endothelium"),
}
CLASSES = ("cardiac", "blood", "surrounding", "ambiguous")
STAGES = {"E8.5": "data/E85.h5ad", "E9.5": "data/E95.h5ad", "E10.5": "data/E105.h5ad"}
ARMS = {"control": {"surrounding": 1.0, "ambiguous": 1.0, "cardiac": 1.0, "blood": 1.0},
        "partial": {"surrounding": 0.25, "ambiguous": 1.0, "cardiac": 1.0, "blood": 1.0},
        "strong": {"surrounding": 0.0, "ambiguous": 0.5, "cardiac": 1.0, "blood": 1.0}}


def label_to_class(label: str) -> str:
    if label.endswith("-CM"):
        return "cardiac"
    for cls, labels in CLASS_LABELS.items():
        if label in labels:
            return cls
    raise ValueError(f"Rótulo fora do mapa de classes: {label!r}")


def to_class(labels) -> np.ndarray:
    return np.array([label_to_class(str(x)) for x in labels], dtype=object)


@dataclass
class Classifier:
    genes: np.ndarray  # índices (nas colunas oficiais) dos genes de maior variância
    mean: np.ndarray
    std: np.ndarray
    pca: PCA
    knn: KNeighborsClassifier

    def embed(self, matrix) -> np.ndarray:
        x = (np.asarray(matrix[:, self.genes], dtype=np.float32) - self.mean) / self.std
        return self.pca.transform(x)

    def predict(self, matrix) -> np.ndarray:
        return self.knn.predict(self.embed(matrix))


def top_variance_genes(matrices, n_genes: int = 2000) -> np.ndarray:
    """Variância por gene sobre a união das células, em float64 e por blocos de colunas."""
    n = sum(m.shape[0] for m in matrices); g = matrices[0].shape[1]
    var = np.empty(g)
    for s in range(0, g, 2048):
        block = np.concatenate([m[:, s:s + 2048] for m in matrices]).astype(np.float64)
        var[s:s + 2048] = block.var(0)
    return np.sort(np.argsort(-var, kind="stable")[:n_genes])


def fit_classifier(matrix, labels, genes: np.ndarray, n_components: int = 50, n_neighbors: int = 15,
                   seed: int = 42) -> Classifier:
    x = np.asarray(matrix[:, genes], dtype=np.float32)
    mean = x.mean(0); std = x.std(0); std[std == 0] = 1.0
    pca = PCA(n_components, random_state=seed).fit((x - mean) / std)
    knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")
    knn.fit(pca.transform((x - mean) / std), np.asarray(labels, dtype=str))
    return Classifier(genes, mean, std, pca, knn)


def load_stages(n_cells: int = 5000, seed: int = 42):
    """Amostra n_cells por estágio (leitura por linhas; rótulos alinhados às linhas lidas)."""
    out, genes = {}, None
    for stage, path in STAGES.items():
        parts, genes = read_partition(Path(path), (n_cells, 1, 1), seed)
        out[stage] = parts[0]  # (matriz, rótulos) alinhados pelas mesmas linhas
    return out, genes


def draw_arm(classes, weights: dict, n: int, seed: int = 42) -> np.ndarray:
    """n linhas sem reposição, probabilidade ∝ peso da classe; devolve índices em ordem original."""
    w = np.array([weights[c] for c in classes], dtype=np.float64)
    if (w > 0).sum() < n:
        raise ValueError("Células com peso > 0 insuficientes para o sorteio.")
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(w), n, replace=False, p=w / w.sum()))


def split_indices(labels, stage_seed: int = 42):
    idx = np.arange(len(labels))
    try:
        return train_test_split(idx, test_size=0.2, stratify=labels, random_state=stage_seed)
    except ValueError:  # classe com <2 células
        return train_test_split(idx, test_size=0.2, random_state=stage_seed)
