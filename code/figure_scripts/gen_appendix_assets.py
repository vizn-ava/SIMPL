#!/usr/bin/env python3
"""LaTeX tables and figures for the technical appendix (64-card catalog, per-user statistics, and related assets)."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402
from proagent.data import load_pool  # noqa: E402

PA = OUTPUT_ROOT / "proagent"
TAB = ROOT / "tables"
FIG = ROOT / "figures"
TAB.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "pdf.fonttype": 42,
})

CARD_EN = {
    0: "Analyzing subsidiary governance \\& parent-company control with Kimi",
    1: "Reading \\& comparing finance Transformer papers in the browser",
    2: "Rapid window switching across applications",
    3: "Browsing disease-treatment \\& drug-strategy documents",
    4: "Edge new-tab browsing and file operations",
    5: "Vehicle classification / labeling with Gemini",
    6: "Browsing startup financing histories on a PE-data platform",
    7: "Search engine + AI tools for lookup \\& document analysis",
    8: "Editing English essays in WPS with proofreading",
    9: "Comparing brand information for industry research",
    10: "Investment-related slides and email materials",
    11: "Organizing data files in File Explorer",
    12: "Multi-task switching to assess company tech \\& investment value",
    13: "Reading materials-thermodynamics lab docs (procedures, phase diagrams)",
    14: "Culture-quiz learning and answer preparation with Kimi",
    15: "Browsing desktop files and apps, preparing to start a task",
    16: "Assessing company tech \\& core competitiveness in the browser",
    17: "Analyzing VC investment data in Excel with AI-generated reports",
    18: "Materials-thermodynamics lab documents and homework in WPS",
    19: "Data filtering and report generation with desktop tools",
    20: "Remote server administration \\& development via Xshell",
    21: "Editing finance-case slides in PowerPoint (currency swaps)",
    22: "Multi-year sector trading-data analysis \\& visualization via ChatGPT",
    23: "Editing finance documents in Word with Gemini analysis",
    24: "WPS documents with frequent switches to Gemini in Edge",
    25: "Querying build-tool code-encryption issues via DeepSeek",
    26: "Organizing financing info in Notepad with AI-assisted queries",
    27: "Browsing IPO and industry reports",
    28: "Online meetings in Tencent Meeting with annotation tools",
    29: "Learning financial-accounting methods and concepts via Gemini",
    30: "Editing spreadsheets with frequent saves/closes",
    31: "Learning financial-instrument analysis \\& cost calculation",
    32: "Python data analysis \\& code edits assisted by ChatGPT",
    33: "Discussing RL-paper technical details with Gemini",
    34: "Viewing pharma R\\&D reports and financial forecasts",
    35: "Solving finance calculation problems with AI, organizing docs",
    36: "Preparing slides across multiple applications",
    37: "Editing financial-report PDFs and Excel models",
    38: "Summarizing and reading documents with an AI assistant",
    39: "Integrating cross-border investment data for research reports",
    40: "Analyzing alloy phase diagrams (composition \\& temperature)",
    41: "Editing industry weekly reports in Word (markets, M\\&A)",
    42: "Reviewing national digital-market \\& phone-sales reports",
    43: "Organizing biomedical terminology \\& clinical-trial data in Excel",
    44: "Brief unlock and quick task-manager operations after lock screen",
    45: "Comparing PC forecast tables with Gemini",
    46: "Analyzing stock declines and financial info in the browser",
    47: "Literature research \\& report writing on battery materials in Cursor",
    48: "Debugging Python for image classification beside Gemini",
    49: "Writing MNIST neural-network code with an AI assistant",
    50: "Browsing \\& managing project screenshots and data files",
    51: "Processing financial data in Excel (K-line charts, imports)",
    52: "Analyzing smartphone market share across countries",
    53: "Browsing LLM-platform docs, preparing model tests",
    54: "Multi-factor model development and debugging",
    55: "AI-assisted text polishing for academic/official writing",
    56: "Reading academic papers in WPS with AI-assisted understanding",
    57: "Analyzing satellite-industry companies with Gemini",
    58: "Browsing Feishu cloud docs (project management workflows)",
    59: "Editing finance-strategy documents with charts and data",
    60: "Debugging deep-learning training scripts over SSH in VSCode",
    61: "Capturing \\& editing math-formula screenshots with PixPin",
    62: "LLM interaction \\& code generation in Cursor",
    63: "Editing drug-R\\&D documents (issue lists, clinical trials)",
}

# Names generalized for privacy in the public appendix; marked with a dagger in Tables 9-10.
GENERALIZED = {3, 9, 25, 27, 39, 42, 47, 57}

INTENT_EN = {
    "信息查询": "lookup", "知识问答": "QA", "数据分析": "data", "代码编程": "code",
    "内容生成": "gen", "建议咨询": "advice", "总结归纳": "summ", "文档编辑": "edit",
    "对比评测": "compare", "翻译": "transl", "创意设计": "design", "格式转换": "format",
    "数学计算": "math", "功能测试": "test", "纠错": "fix", "未分类": "n/a",
}

THEME_EN = {
    0: "Code debugging", 1: "Materials modeling",
    2: "Lecture slides", 3: "Tech-ops research",
    4: "Literature review", 5: "File management",
    6: "Quant strategy dev.", 7: "Spreadsheet work",
    8: "Academic editing", 9: "Finance reconciliation",
    10: "Bio-finance analysis", 11: "Collaborative docs",
    12: "Scholarly PDF reading", 13: "Trade data checking",
    14: "Funding reports", 15: "Investment prep",
}

RUNS = {
    "ZS": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test.jsonl",
    "KG": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-kg.jsonl",
    "Arch": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch.jsonl",
    "Hybrid": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-hybrid.jsonl",
    "TopK": "qwen3-max-2025-09-23_zeroshot_n0_seed0_paperd_time7030_test_mem-arch-custom_topk.jsonl",
}


def load_preds(fn):
    out = {}
    for line in open(PA / fn, encoding="utf-8"):
        try:
            r = json.loads(line)
            out[r["sid"]] = r["pred"]
        except json.JSONDecodeError:
            continue
    return out


APP_ZH = {"小绿鲸英文文献阅读器": "xlj-litreader", "向日葵": "sunlogin"}


def esc(s: str) -> str:
    for zh, en in APP_ZH.items():
        s = s.replace(zh, en)
    s = s.replace("\\", "").replace("&", "\\&").replace("%", "\\%") \
         .replace("_", "\\_").replace("#", "\\#")
    if any(ord(ch) > 127 for ch in s):
        ascii_part = "".join(ch for ch in s if ord(ch) < 128).strip()
        s = ascii_part if ascii_part else "zh-app"
    return s


def main():
    pool = load_pool()
    sid2 = {s["sid"]: s for s in pool}
    by_user: dict = {}
    for s in pool:
        by_user.setdefault(s["user"], []).append(s)
    test_sids = []
    for ss in by_user.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        test_sids += [x["sid"] for x in ss[int(len(ss) * 0.7):]]
    test_set = set(test_sids)

    preds = {k: load_preds(v) for k, v in RUNS.items()}

    cards = json.load(open(PA / "ga_sae_official" / "pattern_cards.json", encoding="utf-8"))
    base_rate = cards["base_rate"]
    cc = sorted(cards["cards"], key=lambda z: -z["lift"])
    rows = []
    for x in cc:
        it = list(x.get("intent_dist", {}).items())[:2]
        its = ", ".join(f"{INTENT_EN.get(k, k)} {v:.0%}".replace("%", "\\%") for k, v in it)
        name = CARD_EN[x["proto_id"]] + ("$^\\dagger$" if x["proto_id"] in GENERALIZED else "")
        rows.append(
            f"\\#{x['proto_id']:02d} & {name} & {x['support']:.0f} & "
            f"{x['p_help']:.2f} & {x['lift']:.2f} & {its} \\\\")
    header = ("\\begin{tabular}{@{}c p{7.5cm} rrr p{3.1cm}@{}}\n\\toprule\n"
              "ID & Prototype (translated name) & Supp. & $p_j$ & Lift & Top intents \\\\\n\\midrule\n")
    half = len(rows) // 2
    with open(TAB / "app_cards_full_1.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated by gen_appendix_assets.py\n")
        f.write(header + "\n".join(rows[:half]) + "\n\\bottomrule\n\\end{tabular}\n")
    with open(TAB / "app_cards_full_2.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated by gen_appendix_assets.py\n")
        f.write(header + "\n".join(rows[half:]) + "\n\\bottomrule\n\\end{tabular}\n")

    lines = []
    users = sorted(by_user, key=lambda u: -len(by_user[u]))
    for i, u in enumerate(users, 1):
        ss = by_user[u]
        n = len(ss)
        pos = sum(s["label"] for s in ss) / n
        apps = len({(s["current"].get("app_name") or "?").lower() for s in ss})
        te = [s for s in ss if s["sid"] in test_set]
        accs = []
        for k in ("ZS", "Arch", "Hybrid", "TopK"):
            ok = tot = 0
            for s in te:
                p = preds[k].get(s["sid"], {}).get("need_help")
                if p is None:
                    continue
                tot += 1
                ok += int(p == s["label"])
            accs.append(f"{ok / tot * 100:.1f}" if tot else "---")
        lines.append(f"U{i:02d} & {n} & {pos * 100:.1f} & {apps} & {len(te)} & "
                     + " & ".join(accs) + " \\\\")
    with open(TAB / "app_user_stats.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n"
                "User & $n$ & Pos\\% & \\#Apps & $n_{\\mathrm{test}}$ & ZS & Arch & Hybrid & TopK \\\\\n"
                "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    app_stat: dict = {}
    for sid in test_sids:
        s = sid2[sid]
        a = (s["current"].get("app_name") or "?").lower()
        d = app_stat.setdefault(a, {"n": 0, "pos": 0, "zs": [0, 0], "arch": [0, 0]})
        d["n"] += 1
        d["pos"] += s["label"]
        for key, run in (("zs", "ZS"), ("arch", "Arch")):
            p = preds[run].get(sid, {}).get("need_help")
            if p is not None:
                d[key][1] += 1
                d[key][0] += int(p == s["label"])
    top_apps = sorted(app_stat.items(), key=lambda kv: -kv[1]["n"])[:16]
    lines = []
    for a, d in top_apps:
        zs = d["zs"][0] / d["zs"][1] * 100 if d["zs"][1] else float("nan")
        ar = d["arch"][0] / d["arch"][1] * 100 if d["arch"][1] else float("nan")
        lines.append(f"\\texttt{{{esc(a)}}} & {d['n']} & {d['pos'] / d['n'] * 100:.0f} & "
                     f"{zs:.1f} & {ar:.1f} & {ar - zs:+.1f} \\\\")
    with open(TAB / "app_app_analysis.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
                "Focus app & $n$ & Pos\\% & ZS Acc & Arch Acc & $\\Delta$ \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    hier = json.load(open(PA / "ga_sae_28k" / "hierarchy.json", encoding="utf-8"))
    fine = sorted(hier["fine"], key=lambda x: (x["parent"], -x["usage"]))
    prows = []
    for x in fine:
        app = esc((x.get("top_apps") or ["?"])[0].replace(".exe", "").replace(".EXE", ""))[:8]
        prows.append((x["parent"], f"{x['id']} & T{x['parent']} & {x['usage'] * 100:.2f} & "
                                   f"{x['lift']:.2f} & \\texttt{{{app}}} \\\\"))
    hdr = ("\\begin{tabular}{@{}rlrrl@{}}\n\\toprule\n"
           "ID & Th. & Use\\% & Lift & Top app \\\\\n\\midrule\n")
    groups = [prows[i::4] for i in range(4)]
    ncol = (len(prows) + 3) // 4
    cols = [prows[i * ncol:(i + 1) * ncol] for i in range(4)]
    with open(TAB / "app_proto256.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n")
        for i, g in enumerate(cols):
            f.write(hdr + "\n".join(r for _, r in g) + "\n\\bottomrule\n\\end{tabular}\n")
            if i < 3:
                f.write("\\hfill\n")

    cost_rows = []
    for tag, fn in [
        ("Main comparison (ZS/KG/Arch)", None),
        ("Hybrid run", RUNS["Hybrid"]),
        ("TopK-Arch run", RUNS["TopK"]),
    ]:
        pass
    tot_in = tot_out = tot_calls = 0
    per_run = []
    for name, fn in RUNS.items():
        ti = to = n = 0
        for line in open(PA / fn, encoding="utf-8"):
            try:
                p = json.loads(line)["pred"]
            except json.JSONDecodeError:
                continue
            n += 1
            ti += p.get("usage_in", 0) or 0
            to += p.get("usage_out", 0) or 0
        per_run.append((name, n, ti, to))
        tot_in += ti
        tot_out += to
        tot_calls += n
    lines = [f"{name} & {n} & {ti / 1e6:.2f} & {to / 1e6:.2f} \\\\" for name, n, ti, to in per_run]
    lines.append("\\midrule")
    lines.append(f"Total (these runs) & {tot_calls} & {tot_in / 1e6:.2f} & {tot_out / 1e6:.2f} \\\\")
    with open(TAB / "app_cost.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n"
                "Run & Calls & In (M tok) & Out (M tok) \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    usage = np.array(sorted((x["usage"] for x in hier["fine"]), reverse=True))
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.0))
    ax[0].plot(np.arange(1, 257), usage * 100, lw=1.2, color="#2563eb")
    ax[0].set_xlabel("prototype rank")
    ax[0].set_ylabel("usage share (%)")
    ax[0].set_title("(a) Usage by rank, $K{=}256$ on 13,251 events")
    ax[1].plot(np.arange(1, 257), np.cumsum(usage) * 100, lw=1.2, color="#059669")
    ax[1].axhline(50, ls=":", c="gray", lw=0.8)
    ax[1].axhline(90, ls=":", c="gray", lw=0.8)
    ax[1].set_xlabel("prototype rank")
    ax[1].set_ylabel("cumulative usage (%)")
    ax[1].set_title("(b) Cumulative usage")
    fig.tight_layout()
    fig.savefig(FIG / "fig_app_zipf.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_app_zipf.png", bbox_inches="tight")
    plt.close(fig)
    n50 = int(np.searchsorted(np.cumsum(usage), 0.5) + 1)
    n90 = int(np.searchsorted(np.cumsum(usage), 0.9) + 1)
    print(f"zipf: 50% mass at rank {n50}, 90% at rank {n90}, min usage {usage.min()*100:.3f}%")

    ns = [len(by_user[u]) for u in users]
    ps = [sum(s["label"] for s in by_user[u]) / len(by_user[u]) * 100 for u in users]
    x = np.arange(len(users))
    fig, ax1 = plt.subplots(figsize=(3.4, 1.9))
    ax1.bar(x, ns, color="#93b4f2", width=0.7)
    ax1.set_ylabel("samples")
    ax1.set_xlabel("user (sorted by size)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"U{i + 1:02d}" for i in range(len(users))], rotation=60, fontsize=5.5)
    ax2 = ax1.twinx()
    ax2.plot(x, ps, "o-", color="#dc2626", ms=2.5, lw=1)
    ax2.set_ylabel("positive rate (%)", color="#dc2626")
    ax2.spines["right"].set_visible(True)
    fig.tight_layout()
    fig.savefig(FIG / "fig_app_bench.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_app_bench.png", bbox_inches="tight")
    plt.close(fig)

    pj = np.array(sorted((c["p_help"] for c in cc), reverse=True))
    supp = np.array([c["support"] for c in cc])
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 1.9))
    ax[0].bar(np.arange(1, 65), pj, color=plt.get_cmap("RdYlGn")(pj), width=0.85)
    ax[0].axhline(base_rate, ls="--", c="k", lw=0.8)
    ax[0].text(63, base_rate + 0.03, f"base rate {base_rate:.2f}", ha="right", fontsize=6.5)
    ax[0].set_xlabel("card rank")
    ax[0].set_ylabel("calibrated help rate $p_j$")
    ax[0].set_title("(a) $p_j$ across the 64-card atlas")
    ax[1].hist(supp, bins=16, color="#2563eb", alpha=0.85)
    ax[1].set_xlabel("soft support $\\sum_i w_{ij}$")
    ax[1].set_ylabel("cards")
    ax[1].set_title("(b) Support distribution (min %.0f)" % supp.min())
    fig.tight_layout()
    fig.savefig(FIG / "fig_app_pj.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_app_pj.png", bbox_inches="tight")
    plt.close(fig)

    top20 = sorted(cc, key=lambda z: -z["support"])[:20]
    intents = ["数据分析", "知识问答", "代码编程", "信息查询", "建议咨询", "内容生成", "总结归纳", "翻译"]
    M = np.array([[c.get("intent_dist", {}).get(i, 0.0) for i in intents] for c in top20])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=0.8)
    ax.set_xticks(range(len(intents)))
    ax.set_xticklabels([INTENT_EN[i] for i in intents], rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(20))
    ax.set_yticklabels([f"#{c['proto_id']:02d}" for c in top20], fontsize=6)
    ax.set_title("Intent mixtures, 20 highest-support cards")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_app_intent.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_app_intent.png", bbox_inches="tight")
    plt.close(fig)

    from proagent.data import render_context
    dump = open(PA / "_case_dump.txt", "w", encoding="utf-8")
    n_found = {"save": 0, "catch": 0, "fail": 0}
    used_users = {"save": set(), "catch": set(), "fail": set()}
    for sid in test_sids:
        s = sid2[sid]
        zs = preds["ZS"].get(sid, {}).get("need_help")
        ar = preds["Arch"].get(sid, {}).get("need_help")
        kind = None
        if s["label"] == 0 and zs == 1 and ar == 0 and n_found["save"] < 5:
            kind = "save"
        elif s["label"] == 1 and zs == 0 and ar == 1 and n_found["catch"] < 5:
            kind = "catch"
        elif s["label"] == 1 and zs == 1 and ar == 0 and n_found["fail"] < 3:
            kind = "fail"
        if not kind:
            continue
        if s["user"] in used_users[kind]:
            continue
        used_users[kind].add(s["user"])
        n_found[kind] += 1
        dump.write(f"\n===== {kind} #{n_found[kind]}  sid={sid} user={s['user']} label={s['label']} zs={zs} arch={ar}\n")
        dump.write(render_context(s)[:1200] + "\n")
        dump.write("--- arch raw ---\n" + str(preds["Arch"].get(sid, {}).get("raw"))[:400] + "\n")
        dump.write("--- zs raw ---\n" + str(preds["ZS"].get(sid, {}).get("raw"))[:400] + "\n")
    dump.close()
    print("cases:", n_found)

    from collections import Counter
    ic = Counter(s["intent"] for s in pool if s["label"] == 1 and s["intent"])
    tot = sum(ic.values())
    lines = [f"{INTENT_EN.get(k, k)} & {v} & {v / tot * 100:.1f} \\\\"
             for k, v in ic.most_common()]
    with open(TAB / "app_intent_dist.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n\\begin{tabular}{@{}lrr@{}}\n\\toprule\n"
                "Intent (gloss) & $n$ & \\% \\\\\n\\midrule\n"
                + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    fine_by = {f["id"]: f for f in hier["fine"]}
    trs = []
    for t in sorted(hier["themes"], key=lambda x: -x["usage"]):
        lifts = [fine_by[j]["lift"] for j in t["children"]]
        apps = Counter()
        for j in t["children"]:
            for a in (fine_by[j].get("top_apps") or [])[:1]:
                apps[esc(a.replace(".exe", "").replace(".EXE", ""))[:12]] += 1
        da, dn = apps.most_common(1)[0]
        trs.append(f"T{t['id']} & {THEME_EN[t['id']]} & {len(t['children'])} & "
                   f"{min(lifts):.2f}--{max(lifts):.2f} & \\texttt{{{da[:8]}}} ({dn}/{len(t['children'])}) \\\\")
    with open(TAB / "app_theme_anatomy.tex", "w", encoding="utf-8") as f:
        f.write("% auto-generated\n\\setlength{\\tabcolsep}{3pt}\n"
                "\\begin{tabular}{@{}clrrl@{}}\n\\toprule\n"
                "ID & Theme & \\#P & Lift range & Dominant app \\\\\n\\midrule\n"
                + "\n".join(trs) + "\n\\bottomrule\n\\end{tabular}\n")
    print("tables ->", TAB)


if __name__ == "__main__":
    main()
