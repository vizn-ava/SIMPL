"""LLM judge for card-name consistency (four-way name matching on held-out member contexts)."""
import io, json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, r"<PROJECT_ROOT>")

import numpy as np
import pandas as pd
import torch

from config import DASHSCOPE_BASE_URL
from src.models.ga_sae import GASAE

ROOT = Path(r"<PROJECT_ROOT>")
JUDGE_MODEL = "qwen3-max-2025-09-23"
HELDOUT_RANKS = (6, 12)
N_CTX = 4
SEED = 0


def _load_env_key():
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if key:
        return key
    for p in (Path(r"<PROJECT_ROOT>"), Path(r"<PROJECT_ROOT>")):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*DASHSCOPE_API_KEY\s*=\s*(\S+)", line)
                if m:
                    return m.group(1).strip()
    raise EnvironmentError("需要 DASHSCOPE_API_KEY")


def main():
    cards = json.loads((ROOT / "ga_sae_official" / "pattern_cards.json").read_text(encoding="utf-8"))["cards"]
    names = {c["proto_id"]: c["name"] for c in cards}
    K = len(cards)

    from proagent.data import load_pool
    pool = load_pool()
    by = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    train = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        train.extend(ss[:int(len(ss) * 0.7)])
    train_sids = [s["sid"] for s in train]

    emb = pd.read_parquet(ROOT / "sample_embeddings_official.parquet").set_index("sid")
    X = np.stack([np.asarray(emb.loc[sid, "embedding"], dtype=np.float32) for sid in train_sids])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    texts = [str(emb.loc[sid, "embed_text"]) for sid in train_sids]

    base = ROOT / "ga_sae_official"
    meta = json.load(open(base / "meta.json", encoding="utf-8"))
    model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
    model.load_state_dict(torch.load(base / "gasae_official.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        W = model.encode(torch.from_numpy(X), sparsify=True).numpy()  # (n, K)

    rng = random.Random(SEED)
    tasks = []
    for j in range(K):
        order = np.argsort(-W[:, j])
        held = [texts[i] for i in order[HELDOUT_RANKS[0]:HELDOUT_RANKS[1]]][:N_CTX]
        held = [h.split("Recent activity:")[0].strip()[:350] for h in held]
        distract = rng.sample([names[q] for q in range(K) if q != j], 3)
        options = distract + [names[j]]
        rng.shuffle(options)
        answer = options.index(names[j]) + 1
        tasks.append({"proto_id": j, "contexts": held, "options": options, "answer": answer})

    key = _load_env_key()
    import httpx
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=90), timeout=90)

    def ask(t):
        ctx = "\n---\n".join(t["contexts"])
        opts = "\n".join(f"{i+1}. {o}" for i, o in enumerate(t["options"]))
        prompt = (
            "以下是同一个桌面行为模式的若干用户上下文片段。\n"
            "请从 4 个候选名称中选出最能概括这些片段的一个。\n"
            "只输出选项编号(1/2/3/4),不要解释。\n\n"
            f"上下文片段:\n{ctx}\n\n候选名称:\n{opts}"
        )
        import time
        for attempt in range(8):
            try:
                r = client.chat.completions.create(
                    model=JUDGE_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=8, temperature=0.0,
                )
                text = (r.choices[0].message.content or "").strip()
                m = re.search(r"[1-4]", text)
                return int(m.group(0)) if m else -1
            except Exception as e:
                if "429" in str(e) or "limit" in str(e).lower():
                    time.sleep(4 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("rate-limited after retries")

    results = {}
    prev_path = ROOT / "card_name_judge.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        for k, v in prev.get("results", {}).items():
            if v.get("pick", -1) != -1:
                results[int(k)] = v
        print(f"resume: {len(results)} cards already done")
    tasks = [t for t in tasks if t["proto_id"] not in results]

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(ask, t): t for t in tasks}
        for f in as_completed(futs):
            t = futs[f]
            try:
                pick = f.result()
            except Exception as e:
                print(f"#{t['proto_id']} fail: {e}", flush=True)
                pick = -1
            results[t["proto_id"]] = {"pick": pick, "answer": t["answer"],
                                      "correct": pick == t["answer"]}

    ok = sum(1 for r in results.values() if r["correct"])
    n = len(results)
    acc = ok / n
    z = 1.96
    ph = acc
    den = 1 + z * z / n
    center = (ph + z * z / (2 * n)) / den
    hw = z * ((ph * (1 - ph) / n + z * z / (4 * n * n)) ** 0.5) / den
    print(f"\nname-matching: {ok}/{n} = {acc*100:.1f}%  (chance 25%)  95%CI [{(center-hw)*100:.1f}, {(center+hw)*100:.1f}]")
    wrong = [j for j, r in sorted(results.items()) if not r["correct"]]
    print("wrong cards:", wrong)

    with open(ROOT / "card_name_judge.json", "w", encoding="utf-8") as f:
        json.dump({"judge": JUDGE_MODEL, "heldout_ranks": HELDOUT_RANKS, "n_ctx": N_CTX,
                   "seed": SEED, "acc": acc, "n": n,
                   "results": {str(k): v for k, v in sorted(results.items())}},
                  f, ensure_ascii=False, indent=1)
    print("saved -> outputs/proagent/card_name_judge.json")


if __name__ == "__main__":
    main()
