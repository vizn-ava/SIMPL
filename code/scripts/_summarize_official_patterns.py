import io, json, sys
from collections import Counter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
p = r"<PROJECT_ROOT>"
d = json.load(open(p, encoding="utf-8"))
cards = d["cards"]
print("n_proto", d["n_proto"], "base", round(d["base_rate"], 3), "n_train", d["n_train"])
hi = [c for c in cards if c["lift"] >= 1.5]
lo = [c for c in cards if c["lift"] <= 0.67]
mid = [c for c in cards if 0.67 < c["lift"] < 1.5]
print(f"high-help lift>=1.5: {len(hi)} | mid: {len(mid)} | suppress lift<=0.67: {len(lo)}")

# cluster by dominant intent among high-help
print("\n=== TOP help ===")
for c in sorted(cards, key=lambda x: -x["p_help"])[:12]:
    intents = ", ".join(f"{k}{v:.0%}" for k, v in list(c.get("intent_dist", {}).items())[:3])
    print(f"#{c['proto_id']:>2} lift={c['lift']:.2f} p={c['p_help']:.2f} supp={c['support']:.0f} | {c['name']}")
    if intents:
        print(f"     intents: {intents}")
    if c.get("exemplars"):
        print(f"     ex: {c['exemplars'][0][:70]}")

print("\n=== TOP suppress ===")
for c in sorted(cards, key=lambda x: x["p_help"])[:10]:
    print(f"#{c['proto_id']:>2} lift={c['lift']:.2f} p={c['p_help']:.2f} supp={c['support']:.0f} | {c['name']}")

# rough thematic buckets by keyword in name
buckets = Counter()
for c in hi:
    n = c["name"]
    if any(k in n for k in ["代码", "Python", "编程", "调试", "Cursor", "构建工具"]):
        buckets["代码/工程"] += 1
    elif any(k in n for k in ["论文", "文献", "学术", "知乎", "Transformer"]):
        buckets["论文/学术"] += 1
    elif any(k in n for k in ["金融", "投资", "交易", "财务", "会计", "赛道", "卫星", "融资"]):
        buckets["金融/产业分析"] += 1
    elif any(k in n for k in ["翻译", "章程", "治理"]):
        buckets["翻译/文档理解"] += 1
    elif any(k in n for k in ["Gemini", "ChatGPT", "Kimi", "DeepSeek", "AI"]):
        buckets["通用AI协作"] += 1
    else:
        buckets["其他高求助"] += 1
print("\n高求助主题粗分:", dict(buckets))

sb = Counter()
for c in lo:
    n = c["name"]
    if any(k in n for k in ["会议", "腾讯会议"]):
        sb["会议协作"] += 1
    elif any(k in n for k in ["PPT", "演示", "文稿"]):
        sb["演示文稿"] += 1
    elif any(k in n for k in ["切换", "锁屏", "任务", "管理器"]):
        sb["系统/切换操作"] += 1
    elif any(k in n for k in ["浏览", "飞书", "文档", "PDF", "相图", "实验"]):
        sb["静默阅读/浏览"] += 1
    else:
        sb["其他低求助"] += 1
print("低求助主题粗分:", dict(sb))
