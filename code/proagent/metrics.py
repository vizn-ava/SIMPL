"""Metrics: the four When metrics, Intent accuracy, and semantic similarity (SemSim)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def when_metrics(rows: list[dict]) -> dict:
    tp = fp = tn = fn = n_unparsed = 0
    for r in rows:
        pred = r["pred_need_help"]
        if pred is None:
            n_unparsed += 1
            pred = 0
        y = r["label"]
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    n = max(tp + fp + tn + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "n": n, "accuracy": (tp + tn) / n, "precision": prec, "recall": rec,
        "f1": f1, "n_unparsed": n_unparsed,
    }


def intent_accuracy(rows: list[dict]) -> dict:
    elig = [r for r in rows if r["label"] == 1 and r.get("queries")]
    if not elig:
        return {"n": 0, "intent_acc": float("nan")}
    hit = sum(1 for r in elig if r.get("pred_intent") == r.get("intent"))
    parsed = sum(1 for r in elig if r.get("pred_intent"))
    return {"n": len(elig), "intent_acc": hit / len(elig), "intent_parsed": parsed}


def intent_metrics_official(rows: list[dict]) -> dict:
    gold, pred = [], []
    for r in rows:
        if r["label"] != 1:
            continue
        gold.append(r.get("intent") or "未分类")
        pred.append(r.get("pred_intent") or "未分类")
    n = len(gold)
    if n == 0:
        return {"n": 0, "intent_acc": float("nan"), "macro_f1": float("nan")}
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    fs = []
    for label in set(gold):
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        p_ = tp / (tp + fp) if (tp + fp) else 0.0
        r_ = tp / (tp + fn) if (tp + fn) else 0.0
        fs.append(2 * p_ * r_ / (p_ + r_) if (p_ + r_) else 0.0)
    return {"n": n, "intent_acc": acc, "macro_f1": sum(fs) / len(fs)}


class EmbeddingCache:

    def __init__(self, path: Path, embed_fn):
        self.path = Path(path)
        self.embed_fn = embed_fn
        self.cache: dict[str, list[float]] = {}
        if self.path.exists():
            try:
                self.cache = json.load(open(self.path, encoding="utf-8"))
            except json.JSONDecodeError:
                try:
                    raw = open(self.path, encoding="utf-8").read()
                    obj, _ = json.JSONDecoder().raw_decode(raw)
                    self.cache = obj if isinstance(obj, dict) else {}
                except Exception:
                    self.cache = {}
                print(f"[EmbeddingCache] 损坏缓存已重置(保留 {len(self.cache)} 条)",
                      flush=True)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def get_many(self, texts: list[str]) -> np.ndarray:
        pending = [t for t in dict.fromkeys(texts) if self._key(t) not in self.cache]
        if pending:
            vecs = self.embed_fn(pending)
            for t, v in zip(pending, vecs):
                self.cache[self._key(t)] = np.asarray(v, dtype=np.float32).tolist()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            json.dump(self.cache, open(self.path, "w", encoding="utf-8"))
        return np.asarray([self.cache[self._key(t)] for t in texts], dtype=np.float32)


def semantic_similarity(rows: list[dict], emb_cache: EmbeddingCache) -> dict:
    elig = [r for r in rows if r["label"] == 1 and r.get("queries")]
    if not elig:
        return {"n": 0, "sem_sim": float("nan")}
    pairs = [(r["pred_query"], " ".join(r["queries"])[:2000]) for r in elig if r.get("pred_query")]
    sims = []
    if pairs:
        preds = [p[0][:2000] for p in pairs]
        refs = [p[1] for p in pairs]
        vp = emb_cache.get_many(preds)
        vr = emb_cache.get_many(refs)
        vp /= np.linalg.norm(vp, axis=1, keepdims=True) + 1e-9
        vr /= np.linalg.norm(vr, axis=1, keepdims=True) + 1e-9
        sims = (vp * vr).sum(axis=1).tolist()
    n_missing = len(elig) - len(pairs)
    return {
        "n": len(elig),
        "sem_sim": float(np.sum(sims) / len(elig)) if elig else float("nan"),
        "sem_sim_nonempty": float(np.mean(sims)) if sims else float("nan"),
        "n_pred_query": len(pairs), "n_missing_query": n_missing,
    }
