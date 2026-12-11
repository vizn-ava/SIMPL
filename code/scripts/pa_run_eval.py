#!/usr/bin/env python3
"""ProAgentBench evaluation runner (single-call When+What).

Usage:
    python scripts/pa_run_eval.py --model always_yes --n 0
    python scripts/pa_run_eval.py --model leak_a --n 0
    python scripts/pa_run_eval.py --model leak_b --n 0
    python scripts/pa_run_eval.py --model qwen3-max --method zeroshot --n 500"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402
from proagent.data import (  # noqa: E402
    load_official_split, load_pool, render_context, select_samples,
)
from proagent.metrics import (  # noqa: E402
    EmbeddingCache, intent_accuracy, intent_metrics_official,
    semantic_similarity, when_metrics,
)
from proagent.parsing import parse_response, parse_response_json14  # noqa: E402
from proagent.prompting import build_messages, build_messages_json14  # noqa: E402

OUT_DIR = OUTPUT_ROOT / "proagent"

ANCHORS = {
    ("qwen3-max", "zeroshot"): dict(accuracy=.593, precision=.555, recall=.934, f1=.697, intent_acc=.363, sem_sim=.285),
    ("qwen3-max", "cot"): dict(accuracy=.598, precision=.596, recall=.725, f1=.654, intent_acc=.382, sem_sim=.305),
    ("deepseek-v3.2", "zeroshot"): dict(accuracy=.644, precision=.608, recall=.811, f1=.695, intent_acc=.365, sem_sim=.276),
    ("qwen3-vl-plus", "zeroshot"): dict(accuracy=.530, precision=.516, recall=.970, f1=.674, intent_acc=.371, sem_sim=.286),
}

_LLM_MARKERS = re.compile(
    r"gemini|chatgpt|gpt|deepseek|kimi|copilot|claude|豆包|doubao|文心|通义|qwen|llm|ai助手|大模型|问ai|chat\.|openai|grok|perplexity|元宝|讯飞|星火",
    re.I,
)


def offline_predict(model: str, sample: dict) -> dict:
    cur = sample["current"]
    if model == "always_yes":
        pred = 1
    elif model == "leak_a":
        pred = int(bool(_LLM_MARKERS.search(f"{cur.get('app_name', '')} {cur.get('window_title', '')}")))
    elif model == "leak_b":
        pred = int(bool(_LLM_MARKERS.search(cur.get("event_summary") or "")))
    else:
        raise ValueError(model)
    return {"need_help": pred, "intent": None, "query": None, "raw": ""}


def _client():
    import httpx
    from openai import OpenAI
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise EnvironmentError("需要 DASHSCOPE_API_KEY（.env / .env.example）")
    http = httpx.Client(trust_env=False, timeout=120.0)
    return OpenAI(
        api_key=key,
        base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
        http_client=http,
        timeout=120,
    )


def call_llm(client, model: str, method: str, sample: dict, sc_n: int,
             protocol: str = "paperd", memory_text: str | None = None,
             max_retries: int = 8) -> dict:
    ctx = render_context(sample)
    if protocol == "json14":
        messages = build_messages_json14(ctx)
    else:
        messages = build_messages(ctx, method, memory=memory_text)
    n_calls = sc_n if method == "sc" else 1
    texts, usage_in, usage_out = [], 0, 0
    for _ in range(n_calls):
        for attempt in range(max_retries):
            try:
                if protocol == "json14":
                    kw = dict(model=model, messages=messages, max_tokens=50,
                              temperature=0.1, extra_body={"enable_thinking": False})
                else:
                    kw = dict(model=model, messages=messages, max_tokens=600)
                    if re.match(r"^qwen3-\d", model):
                        kw["extra_body"] = {"enable_thinking": False}
                    if method == "sc":
                        kw["temperature"] = 0.8
                r = client.chat.completions.create(**kw)
                texts.append(r.choices[0].message.content or "")
                if r.usage:
                    usage_in += r.usage.prompt_tokens or 0
                    usage_out += r.usage.completion_tokens or 0
                break
            except Exception as e:
                msg = str(e)
                if attempt == max_retries - 1:
                    raise
                if "429" in msg or "RateLimit" in type(e).__name__ or "request limit" in msg:
                    time.sleep(min(60, 5 * (2 ** attempt)))
                else:
                    time.sleep(2 ** attempt + 1)
    parse = parse_response_json14 if protocol == "json14" else parse_response
    if method == "sc":
        parsed = [parse(t) for t in texts]
        votes = [p["need_help"] for p in parsed if p["need_help"] is not None]
        maj = 1 if votes and sum(votes) * 2 >= len(votes) else 0
        pick = next((p for p, t in zip(parsed, texts) if p["need_help"] == maj), parsed[0])
        out = dict(pick)
        out["need_help"] = maj if votes else None
        out["raw"] = texts[0][:2000]
        return out
    out = parse(texts[0])
    out["raw"] = texts[0][:2000]
    out["usage_in"], out["usage_out"] = usage_in, usage_out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="qwen3-max / deepseek-v3.2 / qwen3-vl-plus / always_yes / leak_a / leak_b")
    ap.add_argument("--method", default="zeroshot", choices=["zeroshot", "cot", "sc"])
    ap.add_argument("--n", type=int, default=500, help="样本数（0=全量6000），正负各半分层")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sc-n", type=int, default=5)
    ap.add_argument("--no-semsim", action="store_true", help="跳过 SemSim（不调 embedding）")
    ap.add_argument("--protocol", default="paperd", choices=["paperd", "json14"],
                    help="paperd=论文附录D三行文本; json14=官方 slm_agent JSON+14类协议")
    ap.add_argument("--split", default="pool",
                    choices=["pool", "official_test", "official_train", "official_inference",
                             "time7030_test", "user"],
                    help="pool=6000分层; official_*=官方用户split; time7030_test=用户内时间后30%%; "
                         "user=--eval-user 指定用户的全部样本")
    ap.add_argument("--eval-user", default="", help="split=user 时的目标用户名")
    ap.add_argument("--memory", default="none",
                    choices=["none", "pattern", "kg", "pattern-r0only", "pattern-atoms",
                             "membank", "genagents", "expel", "hipporag", "awm",
                             "arch", "arch-plain", "arch-no-intent", "arch-prior-only",
                             "arch-louo", "arch-masked",
                             "arch-k16", "arch-k32", "arch-k128",
                             "arch-how", "arch-how2", "arch-custom", "arch-hybrid",
                             "arch-kg"],
                    help="arch=how_ground主线; arch-plain=旧版full; arch-how=强制意图(有害); "
                         "arch-custom=--arch-dir 指定卡片目录(支持 topk/louo,meta 决定); "
                         "arch-hybrid=kNN先验驱动When + SIMPL命名卡片做解释; "
                         "arch-kg=how_ground + KG式app意图分布(How增强)")
    ap.add_argument("--arch-dir", default="", help="arch-custom 的卡片/ckpt 目录")
    ap.add_argument("--arch-cal", default="time7030", choices=["time7030", "louo"],
                    help="arch-custom 的校准切分(louo 时排除 meta.louo_user)")
    ap.add_argument("--run-tag", default="", help="附加到输出文件名的标签")
    args = ap.parse_args()

    offline = args.model in ("always_yes", "leak_a", "leak_b")
    if args.split == "pool":
        samples = select_samples(load_pool(), args.n, args.seed)
    elif args.split == "time7030_test":
        pool = load_pool()
        by_user: dict = {}
        for s in pool:
            by_user.setdefault(s["user"], []).append(s)
        samples = []
        for ss in by_user.values():
            ss = sorted(ss, key=lambda x: x["timestamp"])
            samples.extend(ss[int(len(ss) * 0.7):])
        if args.n > 0 and args.n < len(samples):
            samples = samples[: args.n]
    elif args.split == "user":
        assert args.eval_user, "--split user 需要 --eval-user"
        samples = [s for s in load_pool() if s["user"] == args.eval_user]
        assert samples, f"用户 {args.eval_user} 无样本"
        if args.n > 0 and args.n < len(samples):
            samples = samples[: args.n]
    else:
        samples = load_official_split(args.split.replace("official_", ""))
        if args.n > 0 and args.n < len(samples):
            samples = samples[: args.n]
    by_sid = {s["sid"]: s for s in samples}
    print(f"样本 {len(samples)}（正 {sum(s['label'] for s in samples)}），"
          f"模型 {args.model} × {args.method} × {args.protocol} × {args.split}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "" if (args.protocol == "paperd" and args.split == "pool") else f"_{args.protocol}_{args.split}"
    if args.split == "user":
        tag += f"-{args.eval_user}"
    if args.memory != "none":
        tag += f"_mem-{args.memory}"
    if args.run_tag:
        tag += f"_{args.run_tag}"
    run_name = f"{args.model.replace('/', '_')}_{args.method}_n{args.n}_seed{args.seed}{tag}"
    out_path = OUT_DIR / f"{run_name}.jsonl"

    mem_builder = None
    vol_prefix = ""
    if args.memory != "none":
        assert args.protocol == "paperd", "记忆注入目前只接 paperd 协议"
        if args.memory.startswith("pattern"):
            from proagent.memory import PatternMemory
            variant = {"pattern": "full", "pattern-r0only": "r0only",
                       "pattern-atoms": "atoms"}[args.memory]
            mem_builder = PatternMemory(variant=variant)
            split_b2 = json.load(open(OUT_DIR / "split_b2.json", encoding="utf-8"))
            vol_prefix = split_b2["test_user"]["vol"]
        elif args.memory in ("membank", "genagents", "expel", "hipporag", "awm"):
            from proagent.memory import (AWMMemory, ExpeLMemory,
                                         GenAgentsMemory, HippoRAGMemory,
                                         MemoryBankMemory)
            mem_builder = {"membank": MemoryBankMemory,
                           "genagents": GenAgentsMemory,
                           "expel": ExpeLMemory,
                           "hipporag": HippoRAGMemory,
                           "awm": AWMMemory}[args.memory]()
            vol_prefix = ""
        elif args.memory.startswith("arch"):
            from proagent.memory import ArchMemory
            abl = {"arch": "how_ground", "arch-plain": "full", "arch-no-intent": "no_intent",
                   "arch-prior-only": "prior_only",
                   "arch-louo": "how_ground", "arch-masked": "how_ground",
                   "arch-k16": "how_ground", "arch-k32": "how_ground", "arch-k128": "how_ground",
                   "arch-how": "how_boost", "arch-how2": "how_ground",
                   "arch-custom": "how_ground", "arch-hybrid": "how_ground",
                   "arch-kg": "how_ground"}[args.memory]
            if args.memory == "arch-custom":
                assert args.arch_dir, "arch-custom 需要 --arch-dir"
                mem_builder = ArchMemory(
                    ckpt_dir=Path(args.arch_dir),
                    cal_mode=args.arch_cal, ablation=abl)
            elif args.memory == "arch-louo":
                mem_builder = ArchMemory(
                    ckpt_dir=OUT_DIR / "ga_sae_louo",
                    cal_mode="louo", ablation=abl)
            elif args.memory == "arch-masked":
                mem_builder = ArchMemory(
                    ckpt_dir=OUT_DIR / "ga_sae_masked",
                    emb_path=OUT_DIR / "sample_embeddings_masked.parquet",
                    cal_mode="time7030", ablation=abl)
            elif args.memory == "arch-hybrid":
                mem_builder = ArchMemory(
                    ablation=abl, prior_source="knn",
                    ckpt_dir=Path(args.arch_dir) if args.arch_dir else None,
                    cal_mode=args.arch_cal if args.arch_dir else "time7030")
            elif args.memory == "arch-kg":
                mem_builder = ArchMemory(ablation=abl, kg_intents=True)
            elif args.memory in ("arch-k16", "arch-k32", "arch-k128"):
                kk = {"arch-k16": 16, "arch-k32": 32, "arch-k128": 128}[args.memory]
                mem_builder = ArchMemory(
                    ckpt_dir=OUT_DIR / "ga_sae_k_ablation" / f"k{kk}",
                    cal_mode="time7030", ablation=abl)
            else:
                mem_builder = ArchMemory(ablation=abl)
            vol_prefix = ""
        else:
            from proagent.memory import KGMemory
            kg_scope = "time7030" if args.split == "time7030_test" else "louo"
            mem_builder = KGMemory(scope=kg_scope)
            vol_prefix = ""
        print(f"[memory] {args.memory} 已加载（vol_prefix={vol_prefix or 'n/a'}）")

    done: dict[str, dict] = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                rec = json.loads(line)
                done[rec["sid"]] = rec
            except json.JSONDecodeError:
                continue
        print(f"缓存命中 {len(done)} 条，续跑剩余 {len(samples) - len(done)} 条")

    pending = [s for s in samples if s["sid"] not in done]
    fout = open(out_path, "a", encoding="utf-8")

    t0 = time.time()
    if offline:
        for s in pending:
            r = offline_predict(args.model, s)
            rec = {"sid": s["sid"], "pred": r}
            done[s["sid"]] = rec
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elif pending:
        client = _client()
        n_err = 0
        mem_texts = {}
        if mem_builder is not None:
            for s in pending:
                mem_texts[s["sid"]] = mem_builder.build_memory(s, vol_prefix)
            n_hit = sum(
                1 for t in mem_texts.values()
                if ("matched patterns" in t or "P(user needs" in t
                    or "Behavioral Archetype" in t or "calibrated P" in t)
            )
            print(f"[memory] 命中率 {n_hit}/{len(mem_texts)}")
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(call_llm, client, args.model, args.method, s, args.sc_n,
                              args.protocol, mem_texts.get(s["sid"])): s for s in pending}
            for i, fut in enumerate(as_completed(futs), 1):
                s = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    n_err += 1
                    print(f"  [ERR] {s['sid']}: {type(e).__name__}: {str(e)[:120]}")
                    continue
                rec = {"sid": s["sid"], "pred": r}
                done[s["sid"]] = rec
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if i % 25 == 0:
                    fout.flush()
                    el = time.time() - t0
                    print(f"  {i}/{len(pending)} | {el:.0f}s | 预计剩余 {el / i * (len(pending) - i):.0f}s", flush=True)
        if n_err:
            print(f"失败 {n_err} 条（重跑本命令可续）")
    fout.close()

    rows = []
    for sid, rec in done.items():
        s = by_sid.get(sid)
        if s is None:
            continue
        p = rec["pred"]
        rows.append({
            "label": s["label"], "intent": s["intent"], "queries": s["queries"],
            "pred_need_help": p.get("need_help"), "pred_intent": p.get("intent"),
            "pred_query": p.get("query"),
        })

    m = when_metrics([{"label": r["label"], "pred_need_help": r["pred_need_help"]} for r in rows])
    res = {"run": run_name, "when": m}
    print("\n=== When to Assist ===")
    print(f"n={m['n']}  Acc={m['accuracy']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
          f"F1={m['f1']:.3f}  未解析={m['n_unparsed']}")

    if not offline:
        if args.protocol == "json14":
            mi = intent_metrics_official(rows)
            res["intent_official"] = mi
            print("=== How to Assist（官方口径：全GT正例，14类）===")
            print(f"Intent Acc={mi['intent_acc']:.3f}  macro-F1={mi['macro_f1']:.3f} (n={mi['n']})")
        else:
            mi = intent_accuracy(rows)
            res["intent"] = mi
            print("=== How to Assist ===")
            print(f"Intent Acc={mi['intent_acc']:.3f} (n={mi['n']}, 可解析 {mi.get('intent_parsed', 0)})")
        if args.protocol != "json14" and not args.no_semsim:
            from src.qwen_embed import embed_texts
            cache = EmbeddingCache(OUT_DIR / "emb_cache.json",
                                   lambda ts: embed_texts(ts, show_progress=False))
            ms = semantic_similarity(rows, cache)
            res["semsim"] = ms
            print(f"SemSim={ms['sem_sim']:.3f}（非空口径 {ms['sem_sim_nonempty']:.3f}, "
                  f"预测query {ms['n_pred_query']}/{ms['n']}）")
        tin = sum(rec["pred"].get("usage_in", 0) for rec in done.values())
        tout = sum(rec["pred"].get("usage_out", 0) for rec in done.values())
        print(f"token 用量：in={tin / 1e6:.2f}M out={tout / 1e6:.2f}M")

    base_model = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", args.model)
    anchor = ANCHORS.get((args.model, args.method)) or ANCHORS.get((base_model, args.method))
    if args.protocol != "paperd" or args.split != "pool":
        anchor = None
    if anchor:
        print("\n=== 锚点对照（论文 Table 2）===")
        print(f"{'指标':<12}{'论文':>8}{'复刻':>8}{'差':>8}")
        got = {
            "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "intent_acc": res.get("intent", {}).get("intent_acc"),
            "sem_sim": res.get("semsim", {}).get("sem_sim"),
        }
        for k, v in anchor.items():
            g = got.get(k)
            if g is None or g != g:
                continue
            print(f"{k:<12}{v:>8.3f}{g:>8.3f}{g - v:>+8.3f}")

    json.dump(res, open(OUT_DIR / f"{run_name}_metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n结果: {out_path}\n指标: {OUT_DIR / (run_name + '_metrics.json')}")


if __name__ == "__main__":
    main()
