"""kNN help-rate prior on the same embeddings, and NMI/purity between SIMPL top-1 prototypes and focus applications."""
import io, json, sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")

import numpy as np
import pandas as pd
import torch

from proagent.data import load_pool
from src.models.ga_sae import GASAE

ROOT = Path(r"<PROJECT_ROOT>")


def time7030(pool):
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    train, test = [], []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        cut = int(len(ss) * 0.7)
        train.extend(ss[:cut])
        test.extend(ss[cut:])
    return train, test


def auc_score(y, s):
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(s)
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    train, test = time7030(pool)

    emb = pd.read_parquet(ROOT / "sample_embeddings_official.parquet").set_index("sid")

    def mat(samples):
        X = np.stack([np.asarray(emb.loc[s["sid"], "embedding"], dtype=np.float32) for s in samples])
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X

    Xtr, Xte = mat(train), mat(test)
    ytr = np.array([s["label"] for s in train], dtype=float)
    yte = np.array([s["label"] for s in test], dtype=float)
    print(f"train {len(train)}  test {len(test)}  base rate {ytr.mean():.3f}")

    sims = Xte @ Xtr.T
    out = {"knn": {}}
    for k in (10, 25, 50, 100):
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        prior = ytr[idx].mean(axis=1)
        auc = auc_score(yte, prior)
        acc = float(((prior >= 0.5) == yte).mean())
        out["knn"][k] = {"auc": round(float(auc), 4), "acc@0.5": round(acc * 100, 1)}
        print(f"kNN k={k:>3}: AUC={auc:.4f}  Acc@0.5={acc*100:.1f}%")

    tr_apps = [(s["current"].get("app_name") or "unknown").lower() for s in train]
    te_apps = [(s["current"].get("app_name") or "unknown").lower() for s in test]
    rate, cnt = {}, {}
    for a, y in zip(tr_apps, ytr):
        rate[a] = rate.get(a, 0.0) + y
        cnt[a] = cnt.get(a, 0) + 1
    m = 5
    pbar = ytr.mean()
    app_p = {a: (rate[a] + m * pbar) / (cnt[a] + m) for a in rate}
    prior_app = np.array([app_p.get(a, pbar) for a in te_apps])
    auc_app = auc_score(yte, prior_app)
    acc_app = float(((prior_app >= 0.5) == yte).mean())
    out["app_prior"] = {"auc": round(float(auc_app), 4), "acc@0.5": round(acc_app * 100, 1)}
    print(f"\napp-only prior: AUC={auc_app:.4f}  Acc@0.5={acc_app*100:.1f}%")

    base = ROOT / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        W = model.encode(torch.from_numpy(Xtr), sparsify=True).numpy()
    proto = W.argmax(axis=1)
    apps = np.array([(s["current"].get("app_name") or "unknown").lower() for s in train])

    def nmi(a, b):
        na, nb = len(set(a)), len(set(b))
        ca = {v: i for i, v in enumerate(sorted(set(a)))}
        cb = {v: i for i, v in enumerate(sorted(set(b)))}
        M = np.zeros((na, nb))
        for x, y in zip(a, b):
            M[ca[x], cb[y]] += 1
        P = M / M.sum()
        px, py = P.sum(1), P.sum(0)
        nz = P > 0
        mi = (P[nz] * np.log(P[nz] / np.outer(px, py)[nz])).sum()
        hx = -(px[px > 0] * np.log(px[px > 0])).sum()
        hy = -(py[py > 0] * np.log(py[py > 0])).sum()
        return mi / np.sqrt(hx * hy) if hx > 0 and hy > 0 else 0.0

    purity = 0.0
    for j in set(proto):
        sub = apps[proto == j]
        if len(sub):
            purity += np.bincount(np.unique(sub, return_inverse=True)[1]).max()
    purity /= len(proto)
    v_nmi = nmi(proto.tolist(), apps.tolist())
    n_apps = len(set(apps))
    print(f"\nGA-SAE top-1 vs app: NMI={v_nmi:.3f}  purity={purity:.3f}  (#apps={n_apps}, #protos used={len(set(proto))})")

    out["nmi_app"] = {"nmi": round(float(v_nmi), 3), "purity": round(float(purity), 3),
                      "n_apps": n_apps, "n_protos_used": len(set(proto))}
    with open(ROOT / "knn_prior_nmi.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved -> outputs/proagent/knn_prior_nmi.json")


if __name__ == "__main__":
    main()
