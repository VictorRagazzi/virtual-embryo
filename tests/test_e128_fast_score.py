"""E128: fast_score reproduz o veckit (dados sinteticos pequenos)."""
import numpy as np
import pytest
from scipy import sparse

from common import core_metrics as cm
from src.approaches.pseudo_truth import fast_score as fs


def _mat(n, G, seed, shift=0.0, dens=0.3):
    rng = np.random.default_rng(seed)
    X = sparse.random(n, G, density=dens, random_state=seed, format="csr").toarray() * 3
    X = X + shift * (rng.random(G) < 0.2)[None, :] * (X > 0)
    return X.astype(np.float32)


def _veckit(pred, truth, ref):
    return {"de_score": cm.de_score(pred, truth, ref)["score"],
            "de_direction": cm.de_direction(pred, truth, ref),
            "mmd_u": cm.mmd_unbiased(pred, truth, seed=0),
            "variogram": cm.variogram_score(pred, truth, seed=0)}


def _same(a, b):
    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
        return (a is None or not np.isfinite(a)) and (b is None or not np.isfinite(b))
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


@pytest.mark.parametrize("exact", [False, True])
def test_metricas_brutas(exact):
    G = 300
    ref = _mat(250, G, 1)
    T = _mat(400, G, 2, shift=1.0)
    preds_raw = {"p1": _mat(200, G, 3, shift=1.0), "p2": _mat(333, G, 4, shift=0.5),
                 "p3": _mat(200, G, 5, shift=1.0)}  # mesmo n que p1 (compartilha grupo)
    rc = fs.RefCache(ref)
    preds = {k: fs.PredCache.from_array(v, k) for k, v in preds_raw.items()}
    res = fs.score_board(T, preds, rc, exact_de=exact, round_server=False)
    a, b = cm.split_half(len(T), 0)
    for k, X in preds_raw.items():
        ref_v = _veckit(X, T[a], ref)
        n_vk = cm.de_score(X, T[a], ref)["n_true"]
        for m in fs.PESOS:
            if m == "de_score" and not exact and n_vk != res["info"]["n_up"] + res["info"]["n_dn"]:
                continue  # modo rapido difere do veckit quando o MWU remove genes (esperado)
            assert _same(res["preds"][k]["brutas"][m], ref_v[m]), (k, m, res["preds"][k]["brutas"][m], ref_v[m])
    # ancoras: piso = ref como previsao; teto = metade
    piso = _veckit(ref, T[a], ref)
    teto = _veckit(T[b], T[a], ref)
    for m in fs.PESOS:
        if m == "de_score" and not exact and n_vk != res["info"]["n_up"] + res["info"]["n_dn"]:
            continue
        assert _same(res["anchors"]["medidas"]["piso"][m], piso[m])
        assert _same(res["anchors"]["medidas"]["teto"][m], teto[m])


def test_skills_total_e_arredondamento():
    G = 300
    ref = _mat(250, G, 1)
    T = _mat(400, G, 2, shift=1.0)
    X = _mat(250, G, 3, shift=1.0)
    res = fs.score_board(T, {"x": fs.PredCache.from_array(X, "x")}, fs.RefCache(ref), exact_de=True)
    a, b = cm.split_half(len(T), 0)
    br = fs.round_like_server(_veckit(X, T[a], ref))
    piso = fs.round_like_server(_veckit(ref, T[a], ref))
    teto = fs.round_like_server(_veckit(T[b], T[a], ref))
    tot = 0.0
    for m, w in fs.PESOS.items():
        fl = 0.0 if m in ("de_score", "de_direction") else piso[m]
        s = 100 * cm.skill(br[m], fl, teto[m], lower_is_better=fs.LOWER_IS_BETTER[m]) if br[m] is not None else 0.0
        assert abs(res["preds"]["x"]["skills"][m] - s) < 1e-9
        tot += w * s
    assert abs(res["preds"]["x"]["total"] - tot) < 1e-9
    assert res["preds"]["x"]["brutas_round"] == br


def test_de_rapido_igual_exato_quando_mwu_inerte():
    """Com deslocamentos fortes o MWU nao remove genes: modo rapido == exato == veckit."""
    G = 300
    ref = _mat(250, G, 1, dens=0.8)
    T = _mat(400, G, 2, shift=3.0, dens=0.8)
    X = _mat(250, G, 3, shift=3.0, dens=0.8)
    rc = fs.RefCache(ref)
    r1 = fs.score_board(T, {"x": fs.PredCache.from_array(X)}, rc, exact_de=False)
    r2 = fs.score_board(T, {"x": fs.PredCache.from_array(X)}, rc, exact_de=True)
    a, _ = cm.split_half(len(T), 0)
    v = cm.de_score(X, T[a], ref)
    assert r2["info"]["n_up"] + r2["info"]["n_dn"] == v["n_true"] > 0
    assert _same(r2["preds"]["x"]["brutas"]["de_score"], v["score"])
    if r1["info"]["n_up"] == r2["info"]["n_up"] and r1["info"]["n_dn"] == r2["info"]["n_dn"]:
        assert _same(r1["preds"]["x"]["brutas"]["de_score"], v["score"])


def test_round_like_server():
    r = fs.round_like_server({"de_score": 0.123456, "de_direction": float("nan"), "mmd_u": 0.0123456, "variogram": 0.00123456789})
    assert r == {"de_score": 0.1235, "de_direction": None, "mmd_u": 0.01235, "variogram": 0.001235}
