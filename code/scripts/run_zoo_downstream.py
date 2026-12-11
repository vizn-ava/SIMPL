#!/usr/bin/env python3
"""Downstream pipeline for the baseline SAE families: training, card building with LLM naming, and LLM evaluation."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from sae_baseline_zoo import (  # noqa: E402
    train_batchtopk_sae, train_gated_sae, train_jump_sae, train_relu_sae,
)

PA = OUTPUT_ROOT / "proagent"
ZOO = PA / "arch_zoo"
EMB = PA / "sample_embeddings_official.parquet"

KINDS = {
    # kind: (train_fn, kwargs, in_scale, zoo_topk)
    "relu": (train_relu_sae, dict(l1=1e-3), 32.0, 0),
    "gated": (train_gated_sae, dict(l1_gate=0.01), 1.0, 0),
    "jump": (train_jump_sae, dict(l0=3e-3), 32.0, 0),
    "batchtopk": (train_batchtopk_sae, dict(), 1.0, 6),
}


def stage_train():
    emb = pd.read_parquet(EMB).set_index("sid")
    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        tr += [x["sid"] for x in ss[:int(len(ss) * 0.7)] if x["sid"] in emb.index]
    X_tr = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in tr])

    for kind, (fn, kw, scale, ztopk) in KINDS.items():
        d = ZOO / kind
        d.mkdir(parents=True, exist_ok=True)
        ck = d / f"{kind}_sae.pt"
        if ck.exists():
            print(f"[{kind}] ckpt exists, skip train", flush=True)
        else:
            print(f"[{kind}] training ...", flush=True)
            m = fn(X_tr, **kw)
            torch.save(m.state_dict(), ck)
        meta = {"n_proto": 64, "topk": ztopk, "model_kind": kind,
                "in_scale": scale}
        json.dump(meta, open(d / "meta.json", "w", encoding="utf-8"), indent=1)


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT))
    if r.returncode != 0:
        print(f"!! exit {r.returncode}: {' '.join(cmd)}", flush=True)
    return r.returncode


def main():
    t0 = time.time()
    stage_train()

    py = sys.executable
    for kind, (_, _, scale, ztopk) in KINDS.items():
        d = ZOO / kind
        if not (d / "pattern_cards.json").exists():
            run([py, "scripts/build_cards_generic.py",
                 "--model-kind", kind, "--out-dir", str(d),
                 "--in-scale", str(scale), "--zoo-topk", str(ztopk)])
        else:
            print(f"[{kind}] cards exist, skip build", flush=True)

    for kind in KINDS:
        d = ZOO / kind
        mfile = PA / (f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_"
                      f"time7030_test_mem-arch-custom_{kind}_metrics.json")
        if mfile.exists():
            print(f"[{kind}] downstream metrics exist, skip", flush=True)
            continue
        run([py, "scripts/pa_run_eval.py",
             "--model", "qwen3-max-2025-09-23", "--method", "zeroshot",
             "--n", "0", "--protocol", "paperd", "--split", "time7030_test",
             "--memory", "arch-custom", "--arch-dir", str(d),
             "--run-tag", kind, "--workers", "8"])

    print("\n==== 下游对比(vs SIMPL 主线 78.9/83.2/46.1/0.593)====", flush=True)
    for kind in KINDS:
        mfile = PA / (f"qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_"
                      f"time7030_test_mem-arch-custom_{kind}_metrics.json")
        if not mfile.exists():
            print(f"{kind:>10}: (missing)", flush=True)
            continue
        m = json.load(open(mfile, encoding="utf-8"))
        w, i = m["when"], m["intent"]
        ss = m.get("semsim", {}).get("sem_sim", float("nan"))
        print("%10s: Acc=%.1f P=%.1f R=%.1f F1=%.1f | Intent=%.1f SemSim=%.3f"
              % (kind, w["accuracy"] * 100, w["precision"] * 100,
                 w["recall"] * 100, w["f1"] * 100,
                 i["intent_acc"] * 100, ss), flush=True)
    print(f"ALL_ZOO_DOWNSTREAM_DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
