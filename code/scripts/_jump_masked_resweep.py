import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from sae_baseline_zoo import encode_dense, eval_run, train_jump_sae  # noqa: E402

emb = pd.read_parquet(OUTPUT_ROOT / "proagent" /
                      "sample_embeddings_masked.parquet").set_index("sid")
pool = load_pool()
sid2s = {s["sid"]: s for s in pool}
by = {}
for s in pool:
    by.setdefault(s["user"], []).append(s)
tr, te = [], []
for ss in by.values():
    ss = sorted(ss, key=lambda x: x["timestamp"])
    cut = int(len(ss) * 0.7)
    tr += [x["sid"] for x in ss[:cut] if x["sid"] in emb.index]
    te += [x["sid"] for x in ss[cut:] if x["sid"] in emb.index]


def pack(sids):
    X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in sids])
    y = np.array([sid2s[s]["label"] for s in sids], float)
    return X, y


X_tr, y_tr = pack(tr)
X_te, y_te = pack(te)
for l0 in (1e-3, 3e-3, 1e-2):
    m = train_jump_sae(X_tr, l0)
    Z_tr, _ = encode_dense(m, X_tr, jump=True)
    Z_te, R_te = encode_dense(m, X_te, jump=True)
    eval_run(f"JumpReLU l0={l0:g} (masked)", Z_tr, Z_te, R_te, X_te, y_tr, y_te)
