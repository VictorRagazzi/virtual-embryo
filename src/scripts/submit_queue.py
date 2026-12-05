"""Submete a fila de predições T1 à API do Virtual Embryo Challenge.

Uso: uv run --no-sync python -m src.scripts.submit_queue --start-utc 2026-10-21T00:00:00 [--dry-run]
A chave vem de VE_CHALLENGE_API_KEY (.env). Reexecutar é seguro: o estado fica em
logs/submission_state.json e a Idempotency-Key de cada item é fixa.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

API = "https://api.virtualembryo.ai"
ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "logs" / "submission_state.json"
LOG = ROOT / "logs" / "submission_log.jsonl"


def log(event: str, **kw) -> None:
    rec = {"t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **kw}
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_key() -> str:
    key = os.environ.get("VE_CHALLENGE_API_KEY")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("VE_CHALLENGE_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("VE_CHALLENGE_API_KEY ausente")
    return key


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def request(method: str, path: str, headers: dict, retries: int = 4, **kw) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.request(method, API + path, headers=headers, timeout=300, **kw)
            if r.status_code < 500:
                return r
            log("http_5xx", path=path, status=r.status_code)
        except requests.RequestException as exc:
            log("http_error", path=path, error=str(exc))
        time.sleep(2 ** (attempt + 1))
    raise SystemExit(f"falha persistente em {path}")


def upload(item: dict, task: str, headers: dict, format_only: bool) -> dict:
    path = ROOT / item["file"]
    data = {"task": task, "model": item["model"]}
    if format_only:
        data["format_only"] = "true"
    h = dict(headers)
    if not format_only:
        h["Idempotency-Key"] = item["id"]
    with path.open("rb") as f:
        r = request("POST", "/challenge/submissions", h, data=data, files={"file": (path.name, f)})
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
    return {"http": r.status_code, **body}


def wait_scored(sid: str, headers: dict) -> dict:
    while True:
        r = request("GET", f"/challenge/submissions/{sid}", headers)
        s = r.json()
        if s.get("status") in {"scored", "rejected", "cancelled", "eligibility_review", "awaiting_evidence"}:
            return s
        time.sleep(20)


def annotate(item: dict, final: dict, reference: float) -> None:
    """Anota o LB no experimento de origem (EXPERIMENTS.md) e no STATUS.md."""
    exp = item["experiment"]
    m = final.get("metrics") or {}
    total = final.get("headline")
    line = (
        f"- **LB {item['id']}** ({final.get('scored_at', '?')}, submissão `{final.get('id')}`): status `{final.get('status')}`; "
        f"total **{total}** (DE {m.get('de_score')}, direção {m.get('de_direction')}, MMD {m.get('mmd_u')}, "
        f"variograma {m.get('variogram')}); rank {final.get('rank')}/{final.get('board_size')}; "
        f"referência {reference} → {'acima' if total and total > reference else 'não supera'}. "
        "Anotado automaticamente por `src/scripts/submit_queue.py`.\n"
    )
    ex = ROOT / "docs" / "EXPERIMENTS.md"
    lines = ex.read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith(f"### {exp} "))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("### ")), len(lines))
    while end > start and not lines[end - 1].strip():
        end -= 1
    lines[end:end] = ["\n", line]
    ex.write_text("".join(lines))
    st = ROOT / "docs" / "STATUS.md"
    lines = st.read_text().splitlines(keepends=True)
    idx = next(i for i, l in enumerate(lines) if l.startswith(f"**{exp} "))
    lines[idx] = lines[idx].rstrip("\n") + f" LB {item['id']}: {total}.\n"
    st.write_text("".join(lines))
    log("annotated", id=item["id"], experiment=exp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=str(ROOT / "configs" / "submission_queue.json"))
    ap.add_argument("--start-utc", help="ISO UTC; espera até este instante antes de submeter")
    ap.add_argument("--dry-run", action="store_true", help="só format_only, sem criar submissão")
    args = ap.parse_args()

    LOG.parent.mkdir(exist_ok=True)
    queue = json.loads(Path(args.queue).read_text())
    task = queue["task"]
    headers = {"Authorization": f"Bearer {load_key()}"}
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    for item in queue["items"]:
        p = ROOT / item["file"]
        digest = sha256(p)
        if not digest.startswith(item["sha256_prefix"]):
            raise SystemExit(f"SHA-256 divergente em {item['id']}: {digest}")
        chk = upload(item, task, headers, format_only=True)
        log("format_check", id=item["id"], sha256=digest, result=chk)
        if chk.get("http") != 200 or not chk.get("ok", False):
            raise SystemExit(f"formato inválido: {item['id']}")
    if args.dry_run:
        return

    if args.start_utc:
        start = datetime.fromisoformat(args.start_utc).replace(tzinfo=timezone.utc)
        while (left := (start - datetime.now(timezone.utc)).total_seconds()) > 0:
            time.sleep(min(left, 60))
    log("start")

    prev_total = None
    for item in queue["items"]:
        done = state.get(item["id"])
        if done:
            prev_total = done.get("headline")
            log("skip_done", id=item["id"], headline=prev_total)
            continue
        floor = item.get("only_if_previous_total_at_least")
        if floor is not None and (prev_total is None or prev_total < floor):
            log("skip_condition", id=item["id"], previous_total=prev_total, floor=floor)
            state[item["id"]] = {"skipped": True}
            STATE.write_text(json.dumps(state, indent=1))
            continue
        quota = request("GET", "/challenge/integration/quota", headers).json()["daily"][task]
        if quota["used"] >= quota["limit"]:
            log("quota_exhausted", quota=quota)
            break
        res = upload(item, task, headers, format_only=False)
        log("submitted", id=item["id"], result=res)
        if res["http"] != 200 or "id" not in res:
            log("abort", id=item["id"], reason="upload falhou")
            break
        wait_scored(res["id"], headers)
        final = request("GET", f"/challenge/submissions/{res['id']}", headers).json()
        prev_total = final.get("headline")
        log("scored", id=item["id"], final=final)
        state[item["id"]] = {"submission_id": res["id"], "status": final.get("status"), "headline": prev_total}
        STATE.write_text(json.dumps(state, indent=1))
        try:
            annotate(item, final, queue["reference_total"])
        except Exception as exc:  # a anotação nunca deve interromper a fila
            log("annotate_failed", id=item["id"], error=repr(exc))
        if final.get("status") != "scored":
            break


if __name__ == "__main__":
    main()
