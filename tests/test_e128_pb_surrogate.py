import numpy as np

from src.approaches.pseudo_truth import fast_score as fs
from src.approaches.pseudo_truth.pb_surrogate import de_dir_raw, skill_from


def test_de_dir_igual_truthctx():
    rng = np.random.default_rng(0)
    G, n = 400, 120
    ref = fs.RefCache(rng.gamma(0.3, 1.0, (n, G)).astype(np.float32))
    shift = rng.normal(0, 0.4, G)
    truth = np.clip(rng.gamma(0.3, 1.0, (n, G)) + shift, 0, None).astype(np.float32)
    pred = np.clip(rng.gamma(0.3, 1.0, (n, G)) + 0.5 * shift + rng.normal(0, 0.2, G), 0, None).astype(np.float32)
    pc = fs.PredCache.from_array(pred, "p")
    ctx = fs.TruthCtx(truth, ref, exact_de=False)
    de, di = de_dir_raw(ctx.pb, ref, pc)
    assert abs(de - ctx.de_score(pc)) < 1e-12
    assert abs(di - ctx.de_direction(pc)) < 1e-12
    assert 0 < len(ctx.up) + len(ctx.dn)
    for v, teto in ((de, 0.8), (di, 0.7)):
        assert 0 <= skill_from(v, teto) <= 100
    assert skill_from(float("nan"), 0.8) == 0.0
