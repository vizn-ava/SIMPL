import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

CK = OUTPUT_ROOT / "proagent" / "ga_sae_method_ablation" / "ckpts"
EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"

emb = pd.read_parquet(EMB).set_index("sid")
pool = load_pool()
by = {}
for s in pool:
    by.setdefault(s["user"], []).append(s)
te = []
for ss in by.values():
    ss = sorted(ss, key=lambda x: x["timestamp"])
    te += [x["sid"] for x in ss[int(len(ss) * 0.7):] if x["sid"] in emb.index]
X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in te])
Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)

for tag in ("GA-SAE_default", "GA-SAE_wo_entropy"):
    m = GASAE(1024, 64, topk=6)
    m.load_state_dict(torch.load(CK / f"{tag}.pt", map_location="cpu",
                                 weights_only=True))
    m.eval()
    effs, cover, cons = [], [], []
    with torch.no_grad():
        for i in range(0, len(Xt), 512):
            xb = Xt[i:i + 512]
            wd = m.encode(xb, sparsify=False)
            H = -(wd * (wd + 1e-12).log()).sum(-1)
            effs.append(H.exp().numpy())
            top6 = wd.topk(6, dim=-1).values.sum(-1)
            cover.append(top6.numpy())
            ws = m.encode(xb, sparsify=True)
            rd = F.normalize(m.decode(wd), dim=1, eps=1e-8)
            rs = F.normalize(m.decode(ws), dim=1, eps=1e-8)
            cons.append((rd * rs).sum(-1).numpy())
    effs = np.concatenate(effs)
    cover = np.concatenate(cover)
    cons = np.concatenate(cons)
    print(f"{tag:>20}: dense有效原型数 mean={effs.mean():.2f} p90={np.percentile(effs,90):.2f} | "
          f"top-6截断前质量 mean={cover.mean():.3f} p10={np.percentile(cover,10):.3f} | "
          f"稠密/稀疏重建余弦 mean={cons.mean():.4f} p10={np.percentile(cons,10):.4f}")
