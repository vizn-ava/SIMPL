import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
OUT_MD = ROOT / "research" / "卡片48_命名上下文.md"
_lines = []
_orig_print = print


def print(*args, **kwargs):
    _orig_print(*args, **kwargs)
    _lines.append(" ".join(str(a) for a in args))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402
from src.models.ga_sae import GASAE  # noqa: E402

J = 48
EMB = OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet"
DIR = OUTPUT_ROOT / "proagent" / "ga_sae_official"

cards = json.load(open(DIR / "pattern_cards.json", encoding="utf-8"))["cards"]
card = next(c for c in cards if c["proto_id"] == J)
print("=" * 90)
print(f"卡片 #{J}")
print(f"  中文名(qwen3-8b 命名): {card['name']}")
print(f"  p_help={card['p_help']:.3f}  lift={card['lift']:.2f}  "
      f"support={card['support']:.1f}")
print(f"  intent_dist: {card['intent_dist']}")
print(f"  exemplars: {card['exemplars']}")
print("=" * 90)

emb = pd.read_parquet(EMB).set_index("sid")
pool = load_pool()
sid2s = {s["sid"]: s for s in pool}
by_user = {}
for s in pool:
    by_user.setdefault(s["user"], []).append(s)
train_sids = []
for ss in by_user.values():
    ss = sorted(ss, key=lambda x: x["timestamp"])
    train_sids.extend(x["sid"] for x in ss[:int(len(ss) * 0.7)]
                      if x["sid"] in emb.index)

X = np.stack([np.asarray(emb.loc[s, "embedding"], np.float32) for s in train_sids])
texts = [str(emb.loc[s, "embed_text"]) for s in train_sids]

m = GASAE(1024, 64, topk=6)
m.load_state_dict(torch.load(DIR / "gasae_official.pt", map_location="cpu",
                             weights_only=True))
m.eval()
Xt = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1, eps=1e-8)
with torch.no_grad():
    W = np.concatenate([m.encode(Xt[i:i + 512], sparsify=True).numpy()
                        for i in range(0, len(Xt), 512)], 0)

order = np.argsort(-W[:, J])
shown = 0
for rank, ii in enumerate(order[:30], 1):
    w = W[ii, J]
    if w < 1e-4 or shown >= 6:
        break
    shown += 1
    s = sid2s[train_sids[ii]]
    print(f"\n———— 命名上下文 {shown}/6 | 权重 w={w:.3f} | sid={train_sids[ii]} "
          f"| user={s['user']} | label={'求助' if s['label'] else '未求助'} ————")
    print(texts[ii])

OUT_MD.write_text("# 卡片 #48 命名上下文(top-6,官方序列化全文)\n\n```\n"
                  + "\n".join(_lines) + "\n```\n", encoding="utf-8")
_orig_print(f"\nsaved -> {OUT_MD}")
