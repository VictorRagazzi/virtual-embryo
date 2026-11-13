"""E081: resumo por braço/seed do proxy multi-seed (LB local + hold-out de 3 folds), diferenças pareadas e Spearman.

    uv run --no-sync python -m src.scripts.analyze_e081_seed_proxy
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

D = Path("outputs/population_transformer/E081")
ARMS = ["single", "g2", "prod"]
COMP = ["de_score", "de_direction", "mmd_u", "variogram", "total"]
SHORT = {"de_score": "DE", "de_direction": "Dir", "mmd_u": "MMD", "variogram": "Vario", "total": "Total"}


def main() -> None:
    report = json.loads((D / "run/report.json").read_text())
    seeds = sorted({r["seed"] for r in report["runs"].values()})
    lb = {a: {c: [] for c in COMP} for a in ARMS}; ho = {a: {c: [] for c in COMP} for a in ARMS}
    for a in ARMS:
        for s in seeds:
            n = f"s{s}_{a}"
            x = json.loads((D / f"scores/{n}.json").read_text())["lb_scale"]
            h = [json.loads((D / f"holdout/{n}_f{f}.json").read_text())["lb_scale"] for f in range(3)]
            for c in COMP:
                lb[a][c].append(x[c]); ho[a][c].append(float(np.mean([v[c] for v in h])))
    lb = {a: {c: np.array(v) for c, v in d.items()} for a, d in lb.items()}
    ho = {a: {c: np.array(v) for c, v in d.items()} for a, d in ho.items()}
    out = ["# E081 — proxy multi-seed", "", f"Seeds: {seeds} (n={len(seeds)})", ""]

    out += ["## Média ± dp entre seeds (LB local / hold-out)", "",
            "| braço | " + " | ".join(SHORT[c] for c in COMP) + " |", "|---" * (len(COMP) + 1) + "|"]
    for a in ARMS:
        out.append(f"| {a} | " + " | ".join(
            f"{lb[a][c].mean():.2f} ± {lb[a][c].std(ddof=1):.2f} / {ho[a][c].mean():.2f}" for c in COMP) + " |")

    out += ["", "## Diferenças pareadas por seed (média ± erro-padrão; LB local | hold-out)", "",
            "| comparação | " + " | ".join(SHORT[c] for c in COMP) + " |", "|---" * (len(COMP) + 1) + "|"]
    for a, b in (("prod", "g2"), ("prod", "single"), ("g2", "single")):
        cells = []
        for c in COMP:
            d, e = lb[a][c] - lb[b][c], ho[a][c] - ho[b][c]
            se = d.std(ddof=1) / np.sqrt(len(d))
            cells.append(f"{d.mean():+.2f} ± {se:.2f} | {e.mean():+.2f}")
        out.append(f"| {a} − {b} | " + " | ".join(cells) + " |")

    out += ["", "## Spearman entre seeds (LB local)", "", "| componente | single×prod | single×g2 | g2×prod |", "|---|---|---|---|"]
    for c in COMP:
        r = [spearmanr(lb[x][c], lb[y][c])[0] for x, y in (("single", "prod"), ("single", "g2"), ("g2", "prod"))]
        out.append(f"| {SHORT[c]} | " + " | ".join(f"{v:.2f}" for v in r) + " |")
    out += ["", f"Spearman LB × hold-out (total, prod): {spearmanr(lb['prod']['total'], ho['prod']['total'])[0]:.2f}"]

    out += ["", "## Por seed (LB local, total; DE/Dir/MMD/Vario)", "", "| seed | " + " | ".join(ARMS) + " |", "|---" * (len(ARMS) + 1) + "|"]
    for i, s in enumerate(seeds):
        out.append(f"| {s} | " + " | ".join(
            f"{lb[a]['total'][i]:.2f} ({'/'.join(f'{lb[a][c][i]:.1f}' for c in COMP[:4])})" for a in ARMS) + " |")
    (D / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
