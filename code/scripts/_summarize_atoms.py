import io
import json
import sys
from collections import Counter

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
p = r"<PROJECT_ROOT>"
d = json.load(open(p, encoding="utf-8"))
rules = d["rules"]
by = Counter(r["type"] for r in rules)
print("规则类型计数:", dict(by))

r1 = [r for r in rules if r["type"] == "R1"]
r2 = [r for r in rules if r["type"] == "R2"]
s1 = [r for r in rules if r["type"] == "S1"]

print(f"\nR1 单原子前兆: {len(r1)} 条")
print(f"  lift: {min(r['lift'] for r in r1):.2f} ~ {max(r['lift'] for r in r1):.2f}")
print(f"  cross_user: {min(r['cross_user'] for r in r1)} ~ {max(r['cross_user'] for r in r1)}")
print("  全部 R1 原子名:")
for r in sorted(r1, key=lambda x: -x["lift"]):
    nm = r.get("atom_names", [str(r["atoms"])])[0]
    apps = r.get("atom_apps", {}).get(str(r["atoms"][0]), "")[:50]
    intents = ", ".join(list(r.get("intent_dist", {}).keys())[:3])
    print(f"    #{r['atoms'][0]} {nm} | lift={r['lift']} n={r['n']} users={r['cross_user']} | {apps}")

print(f"\nR2 组合前兆: {len(r2)} 条 (展示 lift top 8)")
for r in sorted(r2, key=lambda x: -x["lift"])[:8]:
    nm = " + ".join(r.get("atom_names", ["?", "?"]))
    print(f"    {nm} | lift={r['lift']} n={r['n']} super={r.get('super_additive')}")

print(f"\nS1 抑制规则: {len(s1)} 条 (展示 lift 最低 8)")
for r in sorted(s1, key=lambda x: x["lift"])[:8]:
    nm = " + ".join(r.get("atom_names", [str(a) for a in r["atoms"]]))
    print(f"    {nm} | lift={r['lift']} n={r['n']}")

ic = Counter()
for r in r1 + r2:
    for k, v in r.get("intent_dist", {}).items():
        ic[k] += v
print("\n原子/组合规则关联意图 top10:", ic.most_common(10))
