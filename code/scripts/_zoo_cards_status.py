import io
import json
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
for kind in ("relu", "gated", "jump", "batchtopk"):
    d = json.load(open(rf"outputs/proagent/arch_zoo/{kind}/pattern_cards.json",
                       encoding="utf-8"))
    cards = d["cards"]
    named = sum(1 for c in cards
                if c.get("name") and not c["name"].startswith("原型"))
    alive = sum(1 for c in cards if c.get("support", 0) > 1)
    m = json.load(open(rf"outputs/proagent/arch_zoo/{kind}/meta.json",
                       encoding="utf-8"))
    print(f"{kind:>10}: cards={len(cards)} named={named} alive(supp>1)={alive} "
          f"| meta: kind={m.get('model_kind')} in_scale={m.get('in_scale')} "
          f"topk={m.get('topk')}")
    for c in [c for c in cards
              if c.get("name") and not c["name"].startswith("原型")][:2]:
        print(f"    #{c['proto_id']} {c['name'][:34]}  p={c['p_help']:.2f} "
              f"supp={c['support']:.0f}")
