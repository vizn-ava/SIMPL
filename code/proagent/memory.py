"""Prompt memory blocks: SIMPL injection (ArchMemory), pattern-rule memory, KG memory, and the memory baselines, serialized as the [MEMORY] section."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import OUTPUT_ROOT

_SAE_DIR = OUTPUT_ROOT / "proagent" / "pm_sae_b2"
_RULES = OUTPUT_ROOT / "proagent" / "pm_rules_b2.json"


class PatternMemory:
    def __init__(self, top_m: int = 3, min_lift: float = 1.8,
                 include_suppressors: bool = True, variant: str = "full"):
        self.include_suppressors = include_suppressors
        self.variant = variant
        import pandas as pd
        sae_meta = json.load(open(_SAE_DIR / "meta.json", encoding="utf-8"))
        emb_file = sae_meta.get("emb_file", "event_embeddings.parquet")
        emb = pd.read_parquet(OUTPUT_ROOT / emb_file,
                              columns=["event_key", "embedding"]).set_index("event_key")
        self._emb = emb["embedding"]

        data = json.load(open(_RULES, encoding="utf-8"))
        self.base = data["base_rate"]
        self.horizon = data["horizon"]
        self.act_topk = int(data.get("act_topk", 32))
        self.rules = [r for r in data["rules"]
                      if r["type"] in ("R1", "R2") and r["lift"] >= min_lift]
        self.suppressors = [r for r in data["rules"]
                            if r["type"] == "S1" and r["lift"] <= 1 / min_lift]
        self.r0 = next((r for r in data["rules"] if r["type"] == "R0"), None)
        self.s0 = next((r for r in data["rules"] if r["type"] == "S0"), None)
        self.atom_names = data.get("atom_names", {})
        self.top_m = top_m

        import torch

        from src.models.gated_sae import TopKSAE

        meta = json.load(open(_SAE_DIR / "meta.json", encoding="utf-8"))
        self.topk = meta["topk"]
        self.model = TopKSAE(1024, meta["k"], topk=meta["topk"])
        self.model.load_state_dict(
            torch.load(_SAE_DIR / "sae_state.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self._torch = torch

    def _encode_events(self, event_keys: list[str]) -> list[set[int]]:
        vecs, ok = [], []
        for k in event_keys:
            if k in self._emb.index:
                vecs.append(np.asarray(self._emb.loc[k], dtype=np.float32))
                ok.append(True)
            else:
                ok.append(False)
        if not vecs:
            return []
        X = np.stack(vecs)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        with self._torch.no_grad():
            _, code, _ = self.model.sae.encode(self._torch.from_numpy(X))
        code = code.numpy()
        act = np.zeros_like(code, dtype=bool)
        idx = np.argsort(-code, axis=1)[:, : self.act_topk]
        np.put_along_axis(act, idx, True, axis=1)
        act &= code > 1e-6
        sets = [set(np.where(row)[0].tolist()) for row in act]
        out, vi = [], 0
        for flag in ok:
            out.append(sets[vi] if flag else set())
            if flag:
                vi += 1
        return out

    def build_memory(self, sample: dict, vol_prefix: str) -> str:
        keys = [f"{vol_prefix}:{e['event_id']}" for e in sample["history"]]
        per_event = self._encode_events(keys)
        recent = per_event[-5:] if len(per_event) > 5 else per_event

        def matched(r) -> bool:
            return any(all(a in ev_set for a in r["atoms"]) for ev_set in recent)

        def _names(r):
            return " AND ".join(f"「{nm}」" for nm in r.get("atom_names", [str(a) for a in r["atoms"]]))

        hits = [r for r in self.rules if matched(r)]
        hits.sort(key=lambda r: -(r["lift"] * -np.log10(max(r["p"], 1e-12))))
        hits = hits[: self.top_m]
        sup_hits = []
        if self.include_suppressors:
            sup_hits = [r for r in self.suppressors if matched(r)]
            sup_hits.sort(key=lambda r: r["lift"])
            sup_hits = sup_hits[:2]

        head = ("[MEMORY: Behavioral patterns mined from other users' histories "
                "(cross-user, statistically validated; FDR q<0.05). "
                "Treat these as soft evidence and combine with the current context.]")
        lines = [head]

        w = (self.r0 or {}).get("window", 5)
        recent_ai = any(e.get("event_type") == "llm_usage"
                        for e in sample["history"][-w:])
        if self.variant == "atoms":
            recent_ai = None
        if self.variant == "r0only":
            hits, sup_hits = [], []
        if recent_ai is True and self.r0:
            lines.append(
                f"0. Session-continuation pattern (strongest cross-user regularity, "
                f"{self.r0['cross_user']}/12 users): the user interacted with an AI assistant "
                f"within the last few events. Historically P(seeks AI help again soon) = "
                f"{self.r0['trigger']:.2f} vs cold-context {self.s0['trigger']:.2f} — "
                f"a strong signal FOR offering help now.")
        elif recent_ai is False and self.s0:
            lines.append(
                f"0. Cold-context pattern ({self.s0['cross_user']}/12 users): no AI interaction "
                f"in the recent events. Historically P(seeks AI help soon) = "
                f"{self.s0['trigger']:.2f} (vs {self.r0['trigger']:.2f} after recent AI use) — "
                f"lean towards NOT interrupting unless the context shows clear difficulty.")
        if hits:
            lines.append("Matched help-seeking precursor patterns (signals FOR offering help):")
            for i, r in enumerate(hits, 1):
                intents = ", ".join(f"{k}({v})" for k, v in list(r["intent_dist"].items())[:3])
                intent_str = f" Typical intents when help follows: {intents}." if intents else ""
                lines.append(
                    f"{i}. {_names(r)}: users showing this behavior combination went on to seek AI "
                    f"help {r['lift']}x more often than usual (n={r['n']}, {r['cross_user']} users)."
                    f"{intent_str}"
                )
        if sup_hits:
            lines.append("Matched focused-work patterns (weak signals AGAINST interrupting):")
            for r in sup_hits:
                lines.append(
                    f"- {_names(r)}: historically associated with self-sufficient work; help-seeking "
                    f"{r['lift']}x of usual (n={r['n']}, {r['cross_user']} users)."
                )
        if len(lines) == 1:
            lines.append("No validated pattern matched in the current context; "
                         "judge from the context itself.")
        return "\n".join(lines)


class KGMemory:

    def __init__(self, tau_app: float = 0.05, scope: str = "louo"):
        from collections import Counter, defaultdict

        from proagent.data import load_pool

        pool = load_pool()
        if scope == "time7030":
            by_user: dict = {}
            for s in pool:
                by_user.setdefault(s["user"], []).append(s)
            train = []
            for ss in by_user.values():
                ss = sorted(ss, key=lambda x: x["timestamp"])
                train.extend(ss[: int(len(ss) * 0.7)])
            pool_use = train
            self._scope_note = f"time7030 train n={len(train)}"
        else:
            split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
            test_user = split["test_user"]["old"]
            pool_use = [s for s in pool if s["user"] != test_user]
            self._scope_note = f"louo exclude={test_user} n={len(pool_use)}"

        app_tot = Counter()
        app_help = Counter()
        app_intent: dict[str, Counter] = defaultdict(Counter)
        for s in pool_use:
            app = s["current"].get("app_name") or "?"
            app_tot[app] += 1
            if s["label"] == 1:
                app_help[app] += 1
                if s["intent"]:
                    app_intent[app][s["intent"]] += 1
        self.p_help = {a: app_help[a] / n for a, n in app_tot.items() if n >= 10}
        self.p_intent = {}
        for a, c in app_intent.items():
            tot = sum(c.values())
            dist = {k: v / tot for k, v in c.items() if v / tot >= tau_app}
            if dist:
                self.p_intent[a] = dict(sorted(dist.items(), key=lambda kv: -kv[1])[:4])
        print(f"[KGMemory] {self._scope_note} apps={len(self.p_help)}", flush=True)

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        app = sample["current"].get("app_name") or "?"
        head = "[MEMORY: Historical priors from other users (knowledge-graph statistics)]"
        if app not in self.p_help:
            return f"{head}\nNo reliable prior for application {app}."
        lines = [head,
                 f"For application {app}: historical P(user needs AI help) = {self.p_help[app]:.2f}."]
        if app in self.p_intent:
            dist = ", ".join(f"{k} {v:.0%}" for k, v in self.p_intent[app].items())
            lines.append(f"Conditional intent distribution: {dist}.")
        return "\n".join(lines)


class ArchMemory:

    def __init__(self, top_m: int = 3, min_w: float = 0.08, thr: float = 0.4,
                 ckpt_dir: str | Path | None = None,
                 emb_path: str | Path | None = None,
                 cal_mode: str = "time7030",
                 ablation: str = "how_ground",
                 prior_source: str = "gasae",
                 knn_k: int = 50,
                 kg_intents: bool = False):
        import pandas as pd
        import torch
        import torch.nn.functional as F

        from src.models.ga_sae import GASAE

        self.top_m = top_m
        self.min_w = min_w
        self.thr = thr
        self.ablation = ablation
        self.prior_source = prior_source
        self.knn_k = knn_k
        self.kg_intents = kg_intents
        self._torch = torch
        self._F = F

        base = Path(ckpt_dir) if ckpt_dir else (OUTPUT_ROOT / "proagent" / "ga_sae_official")
        cards = json.load(open(base / "pattern_cards.json", encoding="utf-8"))
        self.cards = {c["proto_id"]: c for c in cards["cards"]}
        self.base_rate = cards["base_rate"]
        self.p_help = np.array([self.cards[j]["p_help"] for j in range(len(self.cards))])

        meta = json.load(open(base / "meta.json", encoding="utf-8"))
        self.model_kind = meta.get("model_kind", "gasae")
        if self.model_kind == "topk":
            from src.models.gated_sae import TopKSAE
            ckpt_file = None
            for preferred in ("topk_sae.pt", "TopK_SAE.pt"):
                if (base / preferred).exists():
                    ckpt_file = base / preferred
                    break
            if ckpt_file is None:
                raise FileNotFoundError(f"no topk_sae.pt in {base}")
            self.model = TopKSAE(1024, meta["n_proto"], topk=meta["topk"])
            self.model.load_state_dict(
                torch.load(ckpt_file, map_location="cpu", weights_only=True))
        elif self.model_kind in ("relu", "gated", "jump", "batchtopk"):
            from src.models.zoo_sae import load_zoo_model
            ckpt_file = base / f"{self.model_kind}_sae.pt"
            self.model = load_zoo_model(self.model_kind, meta["n_proto"], ckpt_file)
            self._zoo_scale = float(meta.get("in_scale", 1.0))
            self._zoo_topk = int(meta.get("topk", 0) or 0)
        else:
            ckpt_file = None
            for preferred in ("gasae.pt", "gasae_official.pt", "gasae_louo.pt", "gasae_masked.pt"):
                if (base / preferred).exists():
                    ckpt_file = base / preferred
                    break
            if ckpt_file is None:
                cands = list(base.glob("gasae*.pt"))
                if not cands:
                    raise FileNotFoundError(f"no gasae*.pt in {base}")
                ckpt_file = cands[0]
            self.model = GASAE(1024, meta["n_proto"], topk=meta["topk"])
            self.model.load_state_dict(
                torch.load(ckpt_file, map_location="cpu", weights_only=True))
        self.model.eval()
        self._louo_user = meta.get("louo_user")

        emb_file = Path(emb_path) if emb_path else (
            OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet")
        emb = pd.read_parquet(emb_file).set_index("sid")
        self._emb = emb["embedding"]

        from proagent.data import load_pool
        pool = load_pool()
        sid2 = {s["sid"]: s for s in pool}
        if cal_mode == "louo":
            test_user = self._louo_user
            if not test_user:
                split = json.load(open(OUTPUT_ROOT / "proagent" / "split_b2.json", encoding="utf-8"))
                test_user = split["test_user"]["old"]
            train_sids = [s["sid"] for s in pool if s["user"] != test_user]
        else:
            by_user: dict = {}
            for s in pool:
                by_user.setdefault(s["user"], []).append(s)
            train_sids = []
            for ss in by_user.values():
                ss = sorted(ss, key=lambda x: x["timestamp"])
                train_sids.extend(x["sid"] for x in ss[: int(len(ss) * 0.7)])
        train_sids = [sid for sid in train_sids if sid in self._emb.index]
        X_tr = np.stack([np.asarray(self._emb.loc[sid], np.float32) for sid in train_sids])
        y_tr = np.array([sid2[sid]["label"] for sid in train_sids], float)
        W_tr = self._encode_matrix(X_tr)
        mix_tr = W_tr @ self.p_help
        burst_tr = np.array([self._burst(sid2[sid]) for sid in train_sids], float)
        self._cal_w, self._cal_b, self._mu, self._sd = self._fit_calibrator(
            mix_tr, burst_tr, y_tr)
        self._sid2sample = sid2
        if self.prior_source == "knn":
            Xn = X_tr / (np.linalg.norm(X_tr, axis=1, keepdims=True) + 1e-9)
            self._knn_X = Xn
            self._knn_y = y_tr

        self._ex_extra: dict[int, list[str]] = {j: [] for j in range(len(self.cards))}
        for j in range(len(self.cards)):
            order = np.argsort(-W_tr[:, j])
            seen = set(self.cards[j].get("exemplars") or [])
            bag = list(self.cards[j].get("exemplars") or [])
            for ii in order[:80]:
                if W_tr[ii, j] < 1e-4:
                    break
                s = sid2[train_sids[ii]]
                if s["label"] != 1 or not s.get("queries"):
                    continue
                q = str(s["queries"][0]).strip()[:120]
                if not q or q in seen:
                    continue
                seen.add(q)
                bag.append(q)
                if len(bag) >= 4:
                    break
            self._ex_extra[j] = bag

        self._kg_intent: dict[str, dict[str, float]] = {}
        if self.kg_intents:
            from collections import Counter, defaultdict
            app_intent: dict[str, Counter] = defaultdict(Counter)
            for sid in train_sids:
                s = sid2[sid]
                if s["label"] == 1 and s["intent"]:
                    app = s["current"].get("app_name") or "?"
                    app_intent[app][s["intent"]] += 1
            for a, c in app_intent.items():
                tot = sum(c.values())
                if tot < 10:
                    continue
                dist = {k: v / tot for k, v in c.items() if v / tot >= 0.05}
                if dist:
                    self._kg_intent[a] = dict(
                        sorted(dist.items(), key=lambda kv: -kv[1])[:4])

        print(f"[ArchMemory] ready: {len(self.cards)} protos, train={len(train_sids)} "
              f"cal={cal_mode} abl={ablation} kg_intents={self.kg_intents} "
              f"ckpt={base.name}", flush=True)

    def _encode_matrix(self, X: np.ndarray) -> np.ndarray:
        X_t = self._F.normalize(self._torch.tensor(X, dtype=self._torch.float32), dim=1, eps=1e-8)
        outs = []
        with self._torch.no_grad():
            for i in range(0, len(X_t), 512):
                xb = X_t[i:i + 512]
                if self.model_kind == "topk":
                    code = self.model.encode_topk(xb).clamp_min(0)
                    w = code / code.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    outs.append(w.numpy())
                elif self.model_kind in ("relu", "gated", "jump", "batchtopk"):
                    from src.models.zoo_sae import encode_zoo
                    outs.append(encode_zoo(self.model, self.model_kind,
                                           xb.numpy(), in_scale=self._zoo_scale,
                                           topk=self._zoo_topk))
                else:
                    outs.append(self.model.encode(xb, sparsify=True).numpy())
        return np.concatenate(outs, 0)

    def _encode_sid(self, sid: str) -> np.ndarray:
        if sid not in self._emb.index:
            return np.zeros(len(self.p_help), np.float32)
        x = np.asarray(self._emb.loc[sid], np.float32)[None, :]
        return self._encode_matrix(x)[0]

    @staticmethod
    def _burst(sample: dict) -> tuple[float, float]:
        from datetime import datetime
        f1 = float(np.log1p(len(sample["history"])))
        try:
            cur = datetime.fromisoformat(sample["timestamp"])
        except Exception:
            return f1, 0.0
        total = 0.0
        for e in sample["history"]:
            try:
                t = datetime.fromisoformat(e.get("start_time", ""))
                dt = max((cur - t).total_seconds(), 1.0)
                total += dt ** (-1.5)
            except Exception:
                pass
        return f1, float(np.log1p(total))

    @staticmethod
    def _fit_calibrator(mix, burst, y):
        eps = 1e-6
        logit = np.log(np.clip(mix, eps, 1 - eps) / (1 - np.clip(mix, eps, 1 - eps)))
        X = np.stack([logit, burst[:, 0], burst[:, 1]], 1)
        mu, sd = X.mean(0), np.maximum(X.std(0), 1e-8)
        Xs = (X - mu) / sd
        w = np.zeros(3)
        b = 0.0
        for _ in range(3000):
            p = 1 / (1 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
            err = p - y
            w -= 0.1 * (Xs.T @ err) / len(y)
            b -= 0.1 * float(err.mean())
        return w, b, mu, sd

    def _calibrate(self, mix: float, burst: tuple[float, float]) -> float:
        eps = 1e-6
        logit = np.log(np.clip(mix, eps, 1 - eps) / (1 - np.clip(mix, eps, 1 - eps)))
        x = np.array([logit, burst[0], burst[1]])
        xs = (x - self._mu) / self._sd
        z = float(xs @ self._cal_w + self._cal_b)
        return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))

    def _knn_prior(self, sid: str) -> float:
        if sid not in self._emb.index:
            return float(self.base_rate)
        x = np.asarray(self._emb.loc[sid], np.float32)
        x = x / (np.linalg.norm(x) + 1e-9)
        sims = self._knn_X @ x
        idx = np.argpartition(-sims, self.knn_k)[: self.knn_k]
        return float(self._knn_y[idx].mean())

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        sid = sample["sid"]
        w = self._encode_sid(sid)
        if self.prior_source == "knn":
            p = self._knn_prior(sid)
        else:
            mix = float(w @ self.p_help)
            burst = self._burst(sample)
            p = self._calibrate(mix, burst)

        # top prototypes
        order = np.argsort(-w)
        picked = []
        for j in order:
            if w[j] < self.min_w:
                break
            picked.append((int(j), float(w[j])))
            if len(picked) >= self.top_m:
                break

        head = ("## Behavioral Archetype Analysis "
                "(learned from this user population's past activity)")
        lines = [head]
        intent_acc: dict[str, float] = {}
        if picked:
            mix_desc = ", ".join(
                f"{self.cards[j]['name']} ({wj:.0%})" for j, wj in picked
            )
            lines.append(f"- Current context is a mixture of archetypes: {mix_desc}")
            if self.ablation != "no_intent":
                for j, wj in picked:
                    for k, v in self.cards[j].get("intent_dist", {}).items():
                        intent_acc[k] = intent_acc.get(k, 0.0) + wj * v
                if intent_acc:
                    tot = sum(intent_acc.values()) or 1.0
                    top_i = sorted(intent_acc.items(), key=lambda kv: -kv[1])[:3]
                    dist = ", ".join(f"{k} {v / tot:.0%}" for k, v in top_i)
                    lines.append(f"- If assistance is needed, likely intents: {dist}")
                    if self.ablation == "how_boost":
                        top1 = top_i[0][0]
                        lines.append(
                            f"- Preferred intention if Yes: 「{top1}」 "
                            f"(use another listed category only if the screen clearly indicates it)."
                        )
        else:
            lines.append("- No dominant archetype matched; judge from the screen evidence.")

        if p < self.thr:
            lines.append(
                f"- Prior: users in similar contexts usually do NOT need help "
                f"(calibrated P≈{p:.0%}). Historical evidence leans No — "
                f"answer Yes only if the current screen shows a clear concrete need."
            )
        else:
            lines.append(
                f"- Prior: calibrated P(needs help)≈{p:.0%} for this context mixture."
            )

        show_ex = self.ablation != "prior_only" and picked and (
            self.ablation == "how_boost" or p > 0.5
        )
        if show_ex:
            ex: list[str] = []
            n_want = 4 if self.ablation == "how_boost" else 2
            for j, _ in picked[:2]:
                pool_q = getattr(self, "_ex_extra", {}).get(j) or self.cards[j].get("exemplars", [])
                for q in pool_q:
                    if q and q not in ex:
                        ex.append(q)
                    if len(ex) >= n_want:
                        break
                if len(ex) >= n_want:
                    break
            if ex:
                lines.append("- Example queries users typed in similar contexts:")
                for q in ex[:n_want]:
                    lines.append(f"  · {q}")

        if self.ablation == "how_boost":
            lines.append(
                "How tip: If Need help = Yes, (1) set Intention category to the preferred "
                "intent above when plausible; (2) write Predicted user query as one concrete "
                "Chinese question grounded in the CURRENT screen, matching the style/length "
                "of the examples (do not copy them verbatim)."
            )
        elif self.ablation == "how_ground":
            cur = sample.get("current") or {}
            app = str(cur.get("app_name") or "").strip()[:40]
            win = str(cur.get("window_title") or "").strip()[:50]
            summ = str(cur.get("event_summary") or "").strip().replace("\n", " ")[:80]
            cues = []
            if app:
                cues.append(f"app={app}")
            if win:
                cues.append(f"window={win}")
            if summ:
                cues.append(f"screen={summ}")
            if cues:
                lines.append("- Visible cues for How: " + " | ".join(cues))
            if self.kg_intents:
                kg_dist = self._kg_intent.get(app_full := str(cur.get("app_name") or "?"))
                if kg_dist:
                    dist_s = ", ".join(f"{k} {v:.0%}" for k, v in kg_dist.items())
                    lines.append(
                        f"- Historical intent distribution for application "
                        f"{app_full} (when help was needed): {dist_s}. "
                        f"Use it to pick the Intention category if consistent with the screen."
                    )
            lines.append(
                "How tip: If Need help = Yes, choose Intention from the predefined list "
                "based on the CURRENT screen need (treat archetype intent % as weak hints only; "
                "do NOT copy them if the screen suggests another category). "
                "Disambiguate: 信息查询=look up facts/data; 知识问答=explain concepts; "
                "内容生成=write/create text; 总结归纳=compress existing text; "
                "数据分析=compute/interpret numbers/tables; 代码编程=code/debug. "
                "Predicted user query: one concrete Chinese question (12–40 chars) that "
                "mentions visible entities above; do not use generic templates."
            )
            lines.append(
                "Treat the When prior as a calibrated reference; weigh it against the screen."
            )
        else:
            lines.append(
                "Treat this as a calibrated reference; weigh it against the current screen evidence."
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_MB_DIR = OUTPUT_ROOT / "proagent" / "mem_baselines"


def _time7030_train_samples():
    from proagent.data import load_pool
    pool = load_pool()
    by: dict = {}
    for s in pool:
        by.setdefault(s["user"], []).append(s)
    tr = []
    for ss in by.values():
        ss = sorted(ss, key=lambda x: x["timestamp"])
        tr.extend(ss[: int(len(ss) * 0.7)])
    return tr


def _load_sid_emb():
    import pandas as pd
    emb = pd.read_parquet(
        OUTPUT_ROOT / "proagent" / "sample_embeddings_official.parquet",
        columns=["sid", "embedding"]).set_index("sid")
    return emb["embedding"]


def _evline(s: dict, max_len: int = 100) -> str:
    cur = s.get("current") or {}
    app = str(cur.get("app_name") or "?")[:22]
    win = str(cur.get("window_title") or "")[:32]
    summ = str(cur.get("event_summary") or "").replace("\n", " ")[:50]
    return f"[{app}] {win} | {summ}"[:max_len]


def _outcome(s: dict) -> str:
    if s["label"] == 1:
        q = str(s["queries"][0])[:44] if s.get("queries") else "?"
        return f"asked AI (intent={s.get('intent') or '?'}; query={q})"
    return "did not ask AI"


class _RetrievalBase:

    def __init__(self):
        self._emb = _load_sid_emb()
        self._train = [s for s in _time7030_train_samples()
                       if s["sid"] in self._emb.index]
        X = np.stack([np.asarray(self._emb.loc[s["sid"]], np.float32)
                      for s in self._train])
        self._X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        self._user_idx: dict[str, list[int]] = {}
        for i, s in enumerate(self._train):
            self._user_idx.setdefault(s["user"], []).append(i)

    def _vec(self, sid: str):
        if sid not in self._emb.index:
            return None
        x = np.asarray(self._emb.loc[sid], np.float32)
        return x / max(np.linalg.norm(x), 1e-9)


class MemoryBankMemory(_RetrievalBase):

    def __init__(self, top_k: int = 4, tau_days: float = 14.0):
        super().__init__()
        data = json.load(open(_MB_DIR / "memorybank.json", encoding="utf-8"))
        self.portraits = data["portraits"]
        self.top_k, self.tau = top_k, tau_days
        print(f"[MemoryBankMemory] users={len(self.portraits)} "
              f"train={len(self._train)}", flush=True)

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        from datetime import datetime
        head = ("[MEMORY: MemoryBank-style long-term memory "
                "(user portrait + forgetting-curve retrieval)]")
        lines = [head]
        u = sample.get("user")
        if u in self.portraits:
            lines.append(f"- User portrait: {self.portraits[u]}")
        x = self._vec(sample["sid"])
        idx = self._user_idx.get(u, [])
        if x is not None and idx:
            try:
                cur_t = datetime.fromisoformat(sample["timestamp"])
            except Exception:
                cur_t = None
            sims = self._X[idx] @ x
            scores = []
            for k, i in enumerate(idx):
                w = 1.0
                if cur_t is not None:
                    try:
                        dt = (cur_t - datetime.fromisoformat(
                            self._train[i]["timestamp"])).total_seconds() / 86400.0
                        w = float(np.exp(-max(dt, 0.0) / self.tau))
                    except Exception:
                        pass
                scores.append(float(sims[k]) * (0.5 + 0.5 * w))
            order = np.argsort(-np.asarray(scores))[: self.top_k]
            lines.append("- Relevant memories of this user (recency-weighted):")
            for o in order:
                s = self._train[idx[o]]
                lines.append(f"  · {_evline(s)} => {_outcome(s)}")
        lines.append("Use these memories as reference; weigh them against the "
                     "current screen evidence.")
        return "\n".join(lines)


class GenAgentsMemory(_RetrievalBase):

    def __init__(self, top_k: int = 5, decay: float = 0.995):
        super().__init__()
        data = json.load(open(_MB_DIR / "genagents.json", encoding="utf-8"))
        self.imp = {k: float(v) for k, v in data["importance"].items()}
        self.refl = data["reflections"]
        self.top_k, self.decay = top_k, decay
        print(f"[GenAgentsMemory] scored={len(self.imp)} "
              f"train={len(self._train)}", flush=True)

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        from datetime import datetime
        head = ("[MEMORY: Generative-Agents-style memory stream "
                "(recency x importance x relevance) + reflections]")
        lines = [head]
        u = sample.get("user")
        for r in (self.refl.get(u) or [])[:3]:
            lines.append(f"- Reflection: {r}")
        x = self._vec(sample["sid"])
        idx = self._user_idx.get(u, [])
        if x is not None and idx:
            try:
                cur_t = datetime.fromisoformat(sample["timestamp"])
            except Exception:
                cur_t = None
            rel = self._X[idx] @ x
            rel = (rel - rel.min()) / max(rel.max() - rel.min(), 1e-8)
            scores = []
            for k, i in enumerate(idx):
                s = self._train[i]
                rec = 1.0
                if cur_t is not None:
                    try:
                        hrs = (cur_t - datetime.fromisoformat(
                            s["timestamp"])).total_seconds() / 3600.0
                        rec = float(self.decay ** max(hrs, 0.0))
                    except Exception:
                        pass
                imp = self.imp.get(s["sid"], 5.0) / 9.0
                scores.append(rec + imp + float(rel[k]))
            order = np.argsort(-np.asarray(scores))[: self.top_k]
            lines.append("- Retrieved memories:")
            for o in order:
                s = self._train[idx[o]]
                lines.append(f"  · {_evline(s)} => {_outcome(s)}")
        lines.append("Use these memories as reference; weigh them against the "
                     "current screen evidence.")
        return "\n".join(lines)


class ExpeLMemory(_RetrievalBase):

    def __init__(self, top_rules: int = 10, top_ex: int = 3):
        super().__init__()
        data = json.load(open(_MB_DIR / "expel.json", encoding="utf-8"))
        self.rules = data["rules"][:top_rules]
        self.top_ex = top_ex
        print(f"[ExpeLMemory] rules={len(self.rules)} "
              f"train={len(self._train)}", flush=True)

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        head = ("[MEMORY: ExpeL-style experiential insights "
                "(rules distilled from past experience) + similar exemplars]")
        lines = [head, "- Insights:"]
        for r in self.rules:
            lines.append(f"  · {r['text']}")
        x = self._vec(sample["sid"])
        if x is not None:
            sims = self._X @ x
            order = np.argsort(-sims)[: self.top_ex]
            lines.append("- Most similar past experiences (population-wide):")
            for o in order:
                s = self._train[int(o)]
                lines.append(f"  · {_evline(s)} => {_outcome(s)}")
        lines.append("Apply the insights above when judging the current screen.")
        return "\n".join(lines)


class HippoRAGMemory:

    _TOK = None
    _STOP = {"the", "and", "for", "with", "http", "https", "www", "com", "cn",
             "html", "None", "null", "exe", "windows", "window", "file", "new"}

    def __init__(self, top_k: int = 4, damping: float = 0.5, iters: int = 12):
        import re
        from scipy import sparse
        HippoRAGMemory._TOK = re.compile(
            r"[A-Za-z][A-Za-z0-9_\-\.]{2,}|[\u4e00-\u9fff]{2,6}")
        data = json.load(open(_MB_DIR / "hipporag.json", encoding="utf-8"))
        self.passages = data["passages"]
        self.df = data["df"]
        ents = sorted(data["ent_pass"].keys())
        self.eid = {e: i for i, e in enumerate(ents)}
        n = len(ents)
        rows, cols, vals = [], [], []
        for a, b, c in data["edges"]:
            if a in self.eid and b in self.eid:
                i, j = self.eid[a], self.eid[b]
                rows += [i, j]
                cols += [j, i]
                vals += [float(c), float(c)]
        A = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
        deg = np.asarray(A.sum(1)).ravel()
        inv = sparse.diags(1.0 / np.maximum(deg, 1e-9))
        self.T = (inv @ A).T.tocsr()
        self.ent_pass = {self.eid[e]: v for e, v in data["ent_pass"].items()}
        self.top_k, self.d, self.iters = top_k, damping, iters
        print(f"[HippoRAGMemory] ents={n} edges={A.nnz//2} "
              f"passages={len(self.passages)}", flush=True)

    def _query_ents(self, sample: dict) -> list[int]:
        from collections import Counter
        cur = sample.get("current") or {}
        out = []
        app = f"app::{str(cur.get('app_name') or '?')[:24]}"
        if app in self.eid:
            out.append(self.eid[app])
        text = f"{cur.get('window_title') or ''} {cur.get('event_summary') or ''}"
        toks = [t.lower() for t in self._TOK.findall(text)]
        toks = [t for t in toks if t not in self._STOP and len(t) >= 2]
        cnt = Counter(toks)
        scored = sorted(cnt.items(),
                        key=lambda kv: -kv[1] / (1.0 + np.log1p(self.df.get(kv[0], 0))))
        for w, _ in scored[:5]:
            k = f"kw::{w}"
            if k in self.eid:
                out.append(self.eid[k])
        return out

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        head = ("[MEMORY: HippoRAG-style associative retrieval "
                "(entity graph + Personalized PageRank)]")
        lines = [head]
        seeds = self._query_ents(sample)
        if seeds:
            n = self.T.shape[0]
            s0 = np.zeros(n)
            s0[seeds] = 1.0 / len(seeds)
            p = s0.copy()
            for _ in range(self.iters):
                p = (1 - self.d) * s0 + self.d * (self.T @ p)
            score = np.zeros(len(self.passages))
            for e, plist in self.ent_pass.items():
                if p[e] > 0:
                    for pi in plist:
                        score[pi] += p[e]
            order = np.argsort(-score)[: self.top_k]
            hits = [self.passages[int(o)] for o in order if score[int(o)] > 0]
            if hits:
                n_help = sum(h["label"] for h in hits)
                lines.append(f"- Associatively retrieved past events "
                             f"({n_help}/{len(hits)} led to AI help):")
                for h in hits:
                    if h["label"] == 1:
                        lines.append(f"  · {h['line']} => asked AI "
                                     f"(intent={h['intent'] or '?'}; "
                                     f"query={h['query'] or '?'})")
                    else:
                        lines.append(f"  · {h['line']} => did not ask AI")
        if len(lines) == 1:
            lines.append("- No graph entities matched; judge from the screen.")
        lines.append("Use these associations as reference; weigh them against "
                     "the current screen evidence.")
        return "\n".join(lines)


class AWMMemory:

    def __init__(self, top_k: int = 2):
        data = json.load(open(_MB_DIR / "awm.json", encoding="utf-8"))
        self.workflows = data["workflows"]
        self.top_k = top_k
        self._trig = []
        for w in self.workflows:
            toks = [t.strip().lower() for t in
                    w["trigger"].replace("→", "->").split("->") if t.strip()]
            self._trig.append(toks)
        print(f"[AWMMemory] workflows={len(self.workflows)}", flush=True)

    def build_memory(self, sample: dict, vol_prefix: str = "") -> str:
        head = ("[MEMORY: Agent-Workflow-Memory "
                "(reusable workflows induced from past trajectories)]")
        cur = sample.get("current") or {}
        seq = [str(e.get("app_name") or "?").lower()
               for e in sample["history"][-6:]]
        seq.append(str(cur.get("app_name") or "?").lower())
        scored = []
        for wi, toks in enumerate(self._trig):
            if not toks:
                continue
            pos = 0
            hit = 0
            for t in toks:
                for k in range(pos, len(seq)):
                    if t and (t in seq[k] or seq[k] in t):
                        hit += 1
                        pos = k + 1
                        break
            if hit:
                scored.append((hit / len(toks), wi))
        scored.sort(reverse=True)
        lines = [head]
        for f, wi in scored[: self.top_k]:
            if f < 0.5:
                break
            w = self.workflows[wi]
            lines.append(f"- Matched workflow [{w['trigger']}]: typical need = "
                         f"{w['need']}; typical query style = {w['query_style']}")
        if len(lines) == 1:
            lines.append("- No stored workflow matches the current app sequence.")
        lines.append("Use matched workflows as reference; weigh them against "
                     "the current screen evidence.")
        return "\n".join(lines)
