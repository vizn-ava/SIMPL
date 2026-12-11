#!/usr/bin/env python3
"""Translates the 256 fine-prototype names in hierarchy.json into English (names_en.json)."""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DASHSCOPE_BASE_URL, OUTPUT_ROOT  # noqa: E402

SRC = OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "hierarchy.json"
DST = OUTPUT_ROOT / "proagent" / "ga_sae_28k" / "names_en.json"
BATCH = 16


def load_env_key() -> str:
    key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if key:
        return key
    for p in (ROOT / ".env", ROOT / ".env.example"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                m = re.match(r"\s*DASHSCOPE_API_KEY\s*=\s*(\S+)", line)
                if m:
                    return m.group(1)
    raise RuntimeError("DASHSCOPE_API_KEY not found")


PROMPT = """Translate each numbered Chinese behavioral-pattern name into concise English.
Rules: <= 10 words each; sentence case; no trailing period; keep app names (WPS, Excel, Gemini, VC...) as-is; describe the behavior, not a literal word-by-word gloss.
Return ONLY a JSON object mapping the id string to the English name, e.g. {"12": "...", "13": "..."}.

"""


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    names_en = json.load(open(DST, encoding="utf-8")) if DST.exists() else {}

    todo = [f for f in data["fine"] if str(f["id"]) not in names_en]
    print(f"to translate: {len(todo)}/256")
    if not todo:
        print("nothing to do")
        return

    from openai import OpenAI
    client = OpenAI(api_key=load_env_key(),
                    base_url=os.getenv("DASHSCOPE_BASE_URL", DASHSCOPE_BASE_URL),
                    http_client=httpx.Client(trust_env=False, timeout=120))

    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        listing = "\n".join(f'{f["id"]}: {f["name"]}' for f in chunk)
        for attempt in range(6):
            try:
                r = client.chat.completions.create(
                    model="qwen3-max-2025-09-23",
                    messages=[{"role": "user", "content": PROMPT + listing}],
                    max_tokens=1200, temperature=0.0,
                )
                text = (r.choices[0].message.content or "").strip()
                m = re.search(r"\{.*\}", text, re.S)
                got = json.loads(m.group(0))
                for f in chunk:
                    v = str(got.get(str(f["id"]), "")).strip().rstrip(".")
                    if v:
                        names_en[str(f["id"])] = v
                break
            except Exception as e:
                print(f"  batch {i//BATCH} attempt {attempt}: {e}", flush=True)
                time.sleep(3 * (attempt + 1))
        json.dump(names_en, open(DST, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  done {min(i+BATCH, len(todo))}/{len(todo)}", flush=True)

    missing = [f["id"] for f in data["fine"] if str(f["id"]) not in names_en]
    print(f"saved {DST}  missing={missing}")


if __name__ == "__main__":
    main()
