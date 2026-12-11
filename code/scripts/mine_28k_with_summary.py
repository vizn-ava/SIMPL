#!/usr/bin/env python3
"""Raw-stream pattern mining with the summary template shared with the benchmark side."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402

from embed_28k_unified import (  # noqa: E402
    RAW_DIR, _hhmmss, _parse_ts, embed_df, hist_line, load_env_key,
)
from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

OUTDIR = OUTPUT_ROOT / "proagent" / "mine28k_sum"
CKPT = OUTDIR / "ckpts"
OUT28 = OUTPUT_ROOT / "proagent" / "emb28k_sum.parquet"
OUT6K = OUTPUT_ROOT / "proagent" / "emb6000_sum.parquet"
OUTDIR.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

HIST_WINDOW_SEC, HIST_MAX = 300, 20
SUM_CHARS = 200
EPOCHS, SEED = 300, 0
LAPLACE_M = 5.0


def build_text(app, window, summary, hist_lines):
    hist = "\n".join(hist_lines) if hist_lines else "(no activity records in the past 5 minutes)"
    s = (summary or "").strip().replace("\n", " ")[:SUM_CHARS] or "(no summary)"
    return (f"App: {app or '?'}\n"
            f"Window: {(window or '?')[:120]}\n"
            f"Summary: {s}\n"
            f"Recent activity:\n{hist}")[:4000]


def load_raw_rows_sum():
    import csv
    id_map = {}
    for row in csv.DictReader(open(RAW_DIR / "volunteer_id_map.csv", encoding="utf-8-sig")):
        id_map[row["new_name"]] = row["old_name"]
    rows, n_sum = [], 0
    for f in sorted(RAW_DIR.glob("志愿者*.json")):
        d = json.load(open(f, encoding="utf-8"))
        old = id_map.get(d["metadata"]["participant_name"],
                         d["metadata"]["participant_name"])
        evs = []
        for e in d["events"]:
            c = (e.get("content") or [{}])[0]
            t0, t1 = _parse_ts(e.get("start_time")), _parse_ts(e.get("end_time"))
            if t0 is None:
                continue
            dur = (t1 - t0).total_seconds() if t1 else 0.0
            summ = (e.get("event_summary") or "").strip() or \
                   (e.get("detailed_description") or "").strip()
            evs.append({
                "eid": e.get("event_id"), "t": t0, "ts": e.get("start_time", ""),
                "app": c.get("application") or "", "win": c.get("window") or "",
                "dur": max(dur, 0.0), "summ": summ,
                "label": 1 if str(e.get("is_llm_event")) == "True" else 0,
            })
        evs.sort(key=lambda x: x["t"])
        for i, e in enumerate(evs):
            hist = []
            j = i - 1
            while j >= 0 and len(hist) < HIST_MAX:
                p = evs[j]
                if (e["t"] - p["t"]).total_seconds() > HIST_WINDOW_SEC:
                    break
                hist.append(hist_line(p["ts"], p["app"], p["win"], p["dur"]))
                j -= 1
            hist.reverse()
            if e["summ"]:
                n_sum += 1
            rows.append({
                "sid": f"raw_{e['eid']}", "user": old,
                "timestamp": e["t"].isoformat(), "label": e["label"],
                "intent": "",
                "embed_text": build_text(e["app"], e["win"], e["summ"], hist),
            })
    print(f"raw rows={len(rows)}  with-summary={n_sum} ({n_sum/len(rows):.0%})",
          flush=True)
    return rows


def load_bench_rows_sum():
    rows, n_sum = [], 0
    for s in load_pool():
        cur = s["current"]
        hist = []
        evs = sorted(s["history"], key=lambda e: e.get("start_time") or "")
        for e in evs[-HIST_MAX:]:
            hist.append(hist_line(e.get("start_time") or "",
                                  e.get("app_name") or "",
                                  e.get("window_title") or "",
                                  float(e.get("duration_seconds") or 0)))
        summ = (cur.get("event_summary") or "").strip()
        if summ:
            n_sum += 1
        rows.append({
            "sid": s["sid"], "user": s["user"], "timestamp": s["timestamp"],
            "label": int(s["label"]), "intent": s.get("intent") or "",
            "embed_text": build_text(cur.get("app_name") or "",
                                     cur.get("window_title") or "",
                                     summ, hist),
        })
    print(f"bench rows={len(rows)}  with-summary={n_sum} ({n_sum/len(rows):.0%})",
          flush=True)
    return rows


def stage_embed():
    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=120))
    bench = pd.DataFrame(load_bench_rows_sum())
    raw = pd.DataFrame(load_raw_rows_sum())
    print("--- 样例 ---", flush=True)
    print(raw.iloc[500]["embed_text"][:350], flush=True)
    embed_df(bench, OUT6K, client, "text-embedding-v3", 1024, 10)
    embed_df(raw, OUT28, client, "text-embedding-v3", 1024, 10)
    print("EMBED_DONE", flush=True)


def leak_filter(e28: pd.DataFrame, pool) -> pd.DataFrame:
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    cutoffs = {}
    for u, ss in by.items():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        if k < len(ss):
            cutoffs[u] = ss[k]["timestamp"]
    mask = [(cutoffs.get(r.user) is None or str(r.timestamp) < str(cutoffs[r.user]))
            for r in e28.itertuples()]
    return e28.loc[mask].reset_index(drop=True)


def stage_train_eval():
    import torch
    import torch.nn.functional as F
    from src.models.ga_sae import GASAE, train_gasae
    from sae_baseline_zoo import auc, platt_acc, soft_p_help

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool = load_pool()
    sid2s = {s["sid"]: s for s in pool}

    e28 = pd.read_parquet(OUT28)
    e28f = leak_filter(e28, pool)
    X28 = np.stack([np.asarray(v, np.float32) for v in e28f["embedding"]])
    print(f"28k-sum filtered {len(e28f)}  device={device}", flush=True)

    emb6 = pd.read_parquet(OUT6K).set_index("sid")
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    tr, te = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        tr += [x["sid"] for x in ss[:cut] if x["sid"] in emb6.index]
        te += [x["sid"] for x in ss[cut:] if x["sid"] in emb6.index]

    def pack(sids):
        X = np.stack([np.asarray(emb6.loc[s, "embedding"], np.float32) for s in sids])
        y = np.array([sid2s[s]["label"] for s in sids], float)
        return X, y

    X_tr, y_tr = pack(tr)
    X_te, y_te = pack(te)
    print(f"bench-sum train={len(tr)} test={len(te)}", flush=True)

    @torch.no_grad()
    def encode(m, X, bs=512):
        m.eval()
        Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
        return np.concatenate([m.encode(Xt[i:i + bs], sparsify=True).numpy()
                               for i in range(0, len(Xt), bs)], 0)

    def get_model(tag, X_train, k, topk):
        p = CKPT / f"{tag}.pt"
        m = GASAE(1024, k, topk=topk)
        if p.exists():
            m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            print(f"[{tag}] loaded ckpt", flush=True)
            return m
        print(f"[{tag}] training K={k} ...", flush=True)
        m, _ = train_gasae(X_train, n_proto=k, topk=topk, epochs=EPOCHS,
                           batch_size=256, lr=2e-3, seed=SEED, device=device)
        torch.save(m.state_dict(), p)
        return m

    def evaluate(name, m, X_alive):
        W_tr, W_te = encode(m, X_tr), encode(m, X_te)
        p = soft_p_help(W_tr, y_tr, m=LAPLACE_M)
        mix_tr, mix = W_tr @ p, W_te @ p
        acc = float(((mix >= 0.5) == y_te).mean())
        pacc = platt_acc(mix_tr, y_tr, mix, y_te)
        usage = encode(m, X_alive).mean(0)
        alive = int((usage > 1e-3).sum())
        top3 = float(np.sort(W_te, 1)[:, -3:].sum(1).mean())
        Xt = F.normalize(torch.tensor(X_te, dtype=torch.float32), dim=1, eps=1e-8)
        with torch.no_grad():
            R = torch.tensor(W_te, dtype=torch.float32) @ m.D.T.cpu()
        Rn = F.normalize(R, dim=1, eps=1e-8).numpy()
        Xn = Xt.numpy()
        cos = (Xn * Rn).sum(1)
        md = Xn.mean(0)
        md /= max(np.linalg.norm(md), 1e-8)
        base = 1.0 - (Xn * md).sum(1)
        ex = float(1.0 - (1.0 - cos).mean() / max(base.mean(), 1e-8))
        row = {"name": name, "K": m.n_proto, "auc": float(auc(mix, y_te)),
               "acc": acc, "platt": pacc, "alive": alive, "expl": ex,
               "top3": top3}
        print(f"[{name}] AUC={row['auc']:.3f} Acc@0.5={acc:.1%} "
              f"Platt={pacc:.1%} alive={alive}/{m.n_proto} expl={ex:.3f} "
              f"top3={top3:.2f}", flush=True)
        return row

    results = []
    m64 = get_model("gasae_28ksum_k64", X28, 64, 6)
    results.append(evaluate("28k-sum K=64 (transfer)", m64, X28))
    m256 = get_model("gasae_28ksum_k256", X28, 256, 6)
    results.append(evaluate("28k-sum K=256 (transfer)", m256, X28))
    mn = get_model("gasae_6ksum_k64", X_tr, 64, 6)
    results.append(evaluate("bench-native-sum K=64", mn, X_tr))

    baseline = {"28k K=64 app+win": 0.708, "28k K=256 app+win": 0.790,
                "native K=64 app+win": 0.787}
    out = {"template": "App/Window/Summary(200ch)/Recent activity",
           "n_28k_filtered": len(e28f), "n_train": len(tr), "n_test": len(te),
           "epochs": EPOCHS, "seed": SEED,
           "results": results, "app_window_baseline_auc": baseline,
           "ts": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(out, open(OUTDIR / "results.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n==== SUMMARY-TEMPLATE MINING DONE ====", flush=True)
    print(f"results -> {OUTDIR / 'results.json'}", flush=True)


def main():
    t0 = time.time()
    stage_embed()
    stage_train_eval()
    print(f"ALL_DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
