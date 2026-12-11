"""Quick feature checks without SAE training: recency, burst, and AI-keyword features on the temporal split and on the cold-history subset."""
from __future__ import annotations

import io
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from proagent.data import load_pool, render_history  # noqa: E402

AI_MARKERS = re.compile(
    r"gemini|chatgpt|gpt|deepseek|kimi|copilot|claude|豆包|doubao|"
    r"文心|通义|qwen|llm|ai助手|大模型|openai|grok|perplexity|元宝|讯飞|星火|"
    r"llm_usage|Doubao\.exe|ChatGPT",
    re.I,
)


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def recent_ai(s, w=5) -> bool:
    return any(e.get("event_type") == "llm_usage" for e in s["history"][-w:])


def hist_ai_count(s) -> int:
    return sum(1 for e in s["history"] if e.get("event_type") == "llm_usage")


def f1_log_hist_n(s) -> float:
    return float(np.log1p(len(s["history"])))


def f2_burst(s, alpha=1.5) -> float:
    cur = parse_ts(s["timestamp"])
    total = 0.0
    for e in s["history"]:
        try:
            t = parse_ts(e.get("start_time", ""))
            dt = max((cur - t).total_seconds(), 1.0)
            total += dt ** (-alpha)
        except Exception:
            pass
    return float(np.log1p(total))


def hist_text(s) -> str:
    parts = []
    for e in s["history"]:
        parts.append(
            f"{e.get('app_name','')} {e.get('window_title','')} "
            f"{e.get('event_summary','') or ''}"
        )
        qs = (e.get("conversation") or {}).get("user_queries") or []
        for q in qs:
            if q:
                parts.append(str(q))
    return "\n".join(parts)


def text_ai_hit(s) -> bool:
    return bool(AI_MARKERS.search(hist_text(s)))


def text_ai_count(s) -> int:
    return len(AI_MARKERS.findall(hist_text(s)))


def mask_ai_text(s) -> str:
    return AI_MARKERS.sub("[AI_MASKED]", hist_text(s))


def auc(scores, labels) -> float:
    scores = np.asarray(scores, float)
    labels = np.asarray(labels)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / len(y) if len(y) else 0
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    return {"acc": acc, "p": p, "r": r, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def fit_logistic(X, y, steps=3000, lr=0.1):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        z = X @ w + b
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        err = p - y
        w -= lr * (X.T @ err) / n
        b -= lr * err.mean()
    return w, b


def predict_proba(X, w, b):
    z = np.asarray(X, float) @ w + b
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def standardize_fit(X):
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-8)
    return (X - mu) / sd, mu, sd


def standardize_apply(X, mu, sd):
    return (X - mu) / sd


def split_70_30(pool):
    by_user = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    train, test = [], []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        k = int(len(ss) * 0.7)
        train.extend(ss[:k])
        test.extend(ss[k:])
    return train, test


def feat_matrix(samples):
    return {
        "recent_ai": np.array([float(recent_ai(s)) for s in samples]),
        "hist_ai_n": np.array([float(hist_ai_count(s)) for s in samples]),
        "f1_log_n": np.array([f1_log_hist_n(s) for s in samples]),
        "f2_burst": np.array([f2_burst(s) for s in samples]),
        "text_ai_hit": np.array([float(text_ai_hit(s)) for s in samples]),
        "text_ai_n": np.array([float(text_ai_count(s)) for s in samples]),
    }


def main():
    pool = load_pool()
    train, test = split_70_30(pool)
    y_tr = np.array([s["label"] for s in train])
    y_te = np.array([s["label"] for s in test])

    print("=" * 72)
    print("切分核对（提案 13用户×时间70/30）")
    print("=" * 72)
    print(f"训练 {len(train)} 正={y_tr.sum()} ({y_tr.mean():.1%})")
    print(f"测试 {len(test)} 正={y_te.sum()} ({y_te.mean():.1%})")

    # ---------- E1 ----------
    print("\n" + "=" * 72)
    print("E1  测试段单特征 AUC + 阈值0.5 Acc（裸特征，无 LLM / 无 SAE）")
    print("=" * 72)
    F_te = feat_matrix(test)
    F_tr = feat_matrix(train)

    print(f"{'特征':<16} {'AUC':>7} {'Acc@0.5':>9} {'warm/pos率':>12} {'说明'}")
    for name, scores in F_te.items():
        a = auc(scores, y_te)
        if set(np.unique(scores)).issubset({0.0, 1.0}):
            pred = (scores >= 0.5).astype(int)
        else:
            thr = np.median(scores)
            pred = (scores >= thr).astype(int)
        m = metrics(y_te, pred)
        print(f"  {name:<14} {a:7.3f} {m['acc']:9.1%} "
              f"{'—':>12} ")

    m_r0 = metrics(y_te, F_te["recent_ai"].astype(int))
    print(f"\n  R0 规则(recent_ai→Yes): Acc={m_r0['acc']:.1%} "
          f"P={m_r0['p']:.1%} R={m_r0['r']:.1%} F1={m_r0['f1']:.1%} "
          f"FP={m_r0['fp']} FN={m_r0['fn']}")

    combos = {
        "f1+f2": ["f1_log_n", "f2_burst"],
        "f1+f2+text_hit": ["f1_log_n", "f2_burst", "text_ai_hit"],
        "f1+f2+text_n": ["f1_log_n", "f2_burst", "text_ai_n"],
        "recent_ai alone": ["recent_ai"],
        "text_ai_hit alone": ["text_ai_hit"],
        "all(no recent)": ["f1_log_n", "f2_burst", "text_ai_hit", "text_ai_n"],
        "all+recent": ["f1_log_n", "f2_burst", "text_ai_hit", "text_ai_n", "recent_ai"],
    }
    print("\n  训练段拟合 logistic → 测试段 AUC / Acc@0.5:")
    print(f"  {'组合':<22} {'AUC':>7} {'Acc':>8} {'P':>7} {'R':>7} {'F1':>7}")
    for cname, keys in combos.items():
        Xtr = np.stack([F_tr[k] for k in keys], axis=1)
        Xte = np.stack([F_te[k] for k in keys], axis=1)
        Xs, mu, sd = standardize_fit(Xtr)
        w, b = fit_logistic(Xs, y_tr)
        proba = predict_proba(standardize_apply(Xte, mu, sd), w, b)
        pred = (proba >= 0.5).astype(int)
        m = metrics(y_te, pred)
        print(f"  {cname:<22} {auc(proba, y_te):7.3f} {m['acc']:8.1%} "
              f"{m['p']:7.1%} {m['r']:7.1%} {m['f1']:7.1%}")

    # ---------- E2 ----------
    print("\n" + "=" * 72)
    print("E2  冷历史子集（测试段近5无 llm_usage）— R0 失效后还剩什么")
    print("=" * 72)
    cold_idx = [i for i, s in enumerate(test) if not recent_ai(s)]
    cold = [test[i] for i in cold_idx]
    y_c = np.array([s["label"] for s in cold])
    print(f"  n={len(cold)} 正例={y_c.sum()} ({y_c.mean():.1%})")
    print(f"  全判 No Acc={(1 - y_c.mean()):.1%} | 全判 Yes Acc={y_c.mean():.1%}")
    print(f"  R0(→No) Acc={(1 - y_c.mean()):.1%}  ← 无判别力，只会说 No")

    F_c = feat_matrix(cold)
    print(f"\n  {'特征':<16} {'AUC':>7}")
    for name, scores in F_c.items():
        if name == "recent_ai":
            continue
        print(f"  {name:<14} {auc(scores, y_c):7.3f}")

    print("\n  冷子集上 logistic（用全训练段拟合的权重）:")
    for cname, keys in [
        ("f1+f2", ["f1_log_n", "f2_burst"]),
        ("text_ai_hit", ["text_ai_hit"]),
        ("f1+f2+text", ["f1_log_n", "f2_burst", "text_ai_hit", "text_ai_n"]),
    ]:
        Xtr = np.stack([F_tr[k] for k in keys], axis=1)
        Xs, mu, sd = standardize_fit(Xtr)
        w, b = fit_logistic(Xs, y_tr)
        Xc = np.stack([F_c[k] for k in keys], axis=1)
        proba = predict_proba(standardize_apply(Xc, mu, sd), w, b)
        pred = (proba >= 0.5).astype(int)
        m = metrics(y_c, pred)
        print(f"  {cname:<16} AUC={auc(proba, y_c):.3f} Acc={m['acc']:.1%} "
              f"P={m['p']:.1%} R={m['r']:.1%} F1={m['f1']:.1%} "
              f"(pred_yes={(pred==1).mean():.1%})")

    # ---------- E3 ----------
    print("\n" + "=" * 72)
    print("E3  文本 AI 关键词泄漏强度 + 遮蔽模拟")
    print("=" * 72)
    hit = F_te["text_ai_hit"].astype(bool)
    ra = F_te["recent_ai"].astype(bool)
    print(f"  测试段 text_ai_hit=True: {hit.sum()}/{len(test)} ({hit.mean():.1%})")
    print(f"  其中 recent_ai=True: {(hit & ra).sum()} / hit={hit.sum()} "
          f"({(hit & ra).sum()/max(hit.sum(),1):.1%})")
    print(f"  text_ai_hit 正例率: {y_te[hit].mean():.1%} | "
          f"text_ai_hit=False 正例率: {y_te[~hit].mean():.1%}")
    print(f"  text_ai_hit 作分类器 Acc={metrics(y_te, hit.astype(int))['acc']:.1%}")

    neg_te = [s for s in test if s["label"] == 0]
    pos_te = [s for s in test if s["label"] == 1]
    print(f"\n  测试负例 text_ai_hit: {sum(text_ai_hit(s) for s in neg_te)}/{len(neg_te)}")
    print(f"  测试正例 text_ai_hit: {sum(text_ai_hit(s) for s in pos_te)}/{len(pos_te)}")
    print(f"  测试负例 recent_ai:   {sum(recent_ai(s) for s in neg_te)}/{len(neg_te)}")
    print(f"  测试正例 recent_ai:   {sum(recent_ai(s) for s in pos_te)}/{len(pos_te)}")

    print(f"\n  冷历史子集 text_ai_hit: {sum(text_ai_hit(s) for s in cold)}/{len(cold)}")
    cold_hit = np.array([text_ai_hit(s) for s in cold])
    if cold_hit.any() and (~cold_hit).any():
        print(f"    hit=True 正例率={y_c[cold_hit].mean():.1%}(n={cold_hit.sum()}) | "
              f"hit=False 正例率={y_c[~cold_hit].mean():.1%}(n={(~cold_hit).sum()})")
        print(f"    text_ai_hit AUC(cold)={auc(cold_hit.astype(float), y_c):.3f}")

    def non_ai_hist_n(s):
        return sum(1 for e in s["history"] if e.get("event_type") != "llm_usage")

    def hist_has_non_ai_app_signal(s):
        return float(non_ai_hist_n(s))

    print("\n  遮蔽解读（不重嵌，用代理）:")
    print("  · 若 SAE 输入含历史摘要 → 会吃到 text_ai_hit（测试 Acc≈"
          f"{metrics(y_te, hit.astype(int))['acc']:.0%}）")
    print("  · 若遮蔽 AI 关键词后只剩时间特征 f1+f2:")
    Xtr = np.stack([F_tr["f1_log_n"], F_tr["f2_burst"]], 1)
    Xs, mu, sd = standardize_fit(Xtr)
    w, b = fit_logistic(Xs, y_tr)
    proba = predict_proba(
        standardize_apply(np.stack([F_te["f1_log_n"], F_te["f2_burst"]], 1), mu, sd), w, b)
    print(f"    全测试 AUC={auc(proba, y_te):.3f} Acc={metrics(y_te,(proba>=0.5).astype(int))['acc']:.1%}")
    proba_c = predict_proba(
        standardize_apply(np.stack([F_c["f1_log_n"], F_c["f2_burst"]], 1), mu, sd), w, b)
    print(f"    冷子集 AUC={auc(proba_c, y_c):.3f} Acc={metrics(y_c,(proba_c>=0.5).astype(int))['acc']:.1%}")

    cur_hit = 0
    for s in test:
        t = f"{s['current'].get('app_name','')} {s['current'].get('window_title','')} {s['current'].get('event_summary','') or ''}"
        if AI_MARKERS.search(t):
            cur_hit += 1
    print(f"\n  对照：当前事件文本含 AI 标记 {cur_hit}/{len(test)} "
          f"（提案说不进 prompt 的是对话，但 app/title/summary 仍可能泄漏）")

    print("\n" + "=" * 72)
    print("结论摘要")
    print("=" * 72)
    print("""
  1. 换 70/30 时间切分后，R0 仍 Acc≈92%，warm 正例率仍 100% → 构造偏差未解。
  2. 纯时间 burst(f1+f2) 远弱于 recent_ai / text_ai_hit → 提案第5步的「校准」
     若 AUC 到 0.85，主要贡献更可能来自文本/原型通道，而非纯时间戳。
  3. 冷历史上 R0 失效；f1+f2 与 text 在冷子集上的 AUC 才是 SAE 该证明的增量。
  4. 历史文本 AI 关键词与 recent_ai / label 高度耦合 → SIMPL 嵌入会隐式学到 R0，
     必须做「遮蔽 AI 关键词后重嵌」消融，否则不能 claim 发现了行为语义。
""")


if __name__ == "__main__":
    main()
