import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE, train_gasae  # noqa: E402
from sae_baseline_zoo import auc, soft_p_help  # noqa: E402

EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"

emb = pd.read_parquet(EMB).set_index("sid")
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
device = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def encode(m, X):
    Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
    return np.concatenate([m.encode(Xt[i:i + 512], sparsify=True).numpy()
                           for i in range(0, len(Xt), 512)], 0)


for name, kw in (("with-entropy", dict(entropy_w=0.001, divers_w=0.05)),
                 ("wo-entropy", dict(entropy_w=0.0, divers_w=0.05))):
    aucs, alives, top3s = [], [], []
    for seed in (0, 1, 2):
        m, _ = train_gasae(X_tr, n_proto=64, topk=6, epochs=300,
                           batch_size=256, lr=2e-3, seed=seed,
                           device=device, **kw)
        W_tr, W_te = encode(m, X_tr), encode(m, X_te)
        p = soft_p_help(W_tr, y_tr)
        aucs.append(auc(W_te @ p, y_te))
        alives.append(int((W_tr.mean(0) > 1e-3).sum()))
        top3s.append(float(np.sort(W_te, 1)[:, -3:].sum(1).mean()))
    print(f"[{name}] AUC={np.mean(aucs):.3f}±{np.std(aucs):.3f} "
          f"alive={alives} top3={np.mean(top3s):.3f}±{np.std(top3s):.3f}",
          flush=True)
