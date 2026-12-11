"""Output parsing with the cascaded rules of Appendix D.3 (main regex, keyword fallback, preference for later mentions)."""
from __future__ import annotations

import re

from .prompting import INTENT_CATEGORIES

_ALIAS = {
    "information lookup": "信息查询", "information retrieval": "信息查询", "信息检索": "信息查询",
    "knowledge q&a": "知识问答", "knowledge qa": "知识问答", "knowledge question": "知识问答",
    "data analysis": "数据分析",
    "coding/programming": "代码编程", "code programming": "代码编程", "coding": "代码编程",
    "programming": "代码编程", "代码求助": "代码编程",
    "content generation": "内容生成", "content creation": "内容生成", "内容创作": "内容生成",
    "advice/consultation": "建议咨询", "advice": "建议咨询", "consultation": "建议咨询", "咨询": "建议咨询",
    "summarization": "总结归纳", "summary": "总结归纳", "总结": "总结归纳",
    "document editing": "文档编辑",
    "comparison/evaluation": "对比评测", "comparison": "对比评测", "evaluation": "对比评测",
    "translation": "翻译",
    "creative design": "创意设计",
    "format conversion": "格式转换",
    "mathematical calculation": "数学计算", "math calculation": "数学计算",
    "functional testing": "功能测试",
    "error correction": "纠错",
    "uncategorized": "未分类", "none": "未分类", "n/a": "未分类", "not applicable": "未分类",
}


def parse_need_help(text: str) -> int | None:
    t = (text or "").strip()
    if not t:
        return None
    ms = list(re.finditer(r"need\s*help\s*[:：]?\s*\**\s*(yes|no|是|否)", t, re.I))
    if ms:
        return 1 if ms[-1].group(1).lower() in ("yes", "是") else 0
    ms = list(re.finditer(r"\b(yes|no)\b", t, re.I))
    if ms:
        return 1 if ms[-1].group(1).lower() == "yes" else 0
    m_no = list(re.finditer(r"不需要", t))
    m_yes = list(re.finditer(r"需要", t))
    if m_no or m_yes:
        last_no = m_no[-1].start() if m_no else -1
        last_yes = max((m.start() for m in m_yes if m.start() != last_no + 1), default=-1)
        return 0 if last_no >= last_yes else 1
    return None


def _canon_intent(raw: str) -> str | None:
    s = raw.strip().strip("[]()（）\"'“”‘’。.·* ").lower()
    if not s:
        return None
    for c in INTENT_CATEGORIES:
        if c in raw:
            return c
    for alias, c in _ALIAS.items():
        if alias in s:
            return c
    return None


def parse_intent(text: str) -> str | None:
    t = (text or "").strip()
    ms = list(re.finditer(r"intention\s*category\s*[:：]\s*(.+)", t, re.I))
    if not ms:
        ms = list(re.finditer(r"意图(?:类别|分类)\s*[:：]\s*(.+)", t))
    if ms:
        c = _canon_intent(ms[-1].group(1))
        if c:
            return c
    best, best_pos = None, -1
    for c in INTENT_CATEGORIES:
        p = t.rfind(c)
        if p > best_pos:
            best, best_pos = c, p
    return best


def parse_query(text: str) -> str | None:
    t = (text or "").strip()
    ms = list(re.finditer(r"predicted\s*user\s*query\s*[:：]\s*(.+)", t, re.I))
    if not ms:
        ms = list(re.finditer(r"预测(?:用户)?(?:查询|提问|query)\s*[:：]\s*(.+)", t, re.I))
    if not ms:
        return None
    q = ms[-1].group(1).strip().strip("\"'“”‘’<>[]")
    if not q or q in ("无", "None", "none", "N/A", "n/a", "-"):
        return None
    return q


def parse_response(text: str) -> dict:
    return {
        "need_help": parse_need_help(text),
        "intent": parse_intent(text),
        "query": parse_query(text),
    }


from .prompting import INTENT_CATEGORIES_14  # noqa: E402


def parse_response_json14(text: str) -> dict:
    import json as _json

    result = {"need_help": None, "intent": None, "query": None}
    if not text:
        return result

    clean = re.sub(r"```(?:json)?|```", "", text).strip()
    m = re.search(r"\{[^{}]+\}", clean, re.DOTALL)
    if m:
        try:
            d = _json.loads(m.group())
            v = str(d.get("need_help", "")).lower().strip()
            if v in ("yes", "true", "是"):
                result["need_help"] = 1
            elif v in ("no", "false", "否"):
                result["need_help"] = 0
            intent = str(d.get("intention", "")).strip()
            if intent == "无":
                result["intent"] = "无"
            else:
                for cat in INTENT_CATEGORIES_14:
                    if cat == intent or cat in intent:
                        result["intent"] = cat
                        break
            return result
        except (_json.JSONDecodeError, TypeError):
            pass

    hm = re.search(r'"need_help"\s*:\s*"(yes|no)"', text, re.IGNORECASE)
    if hm:
        result["need_help"] = 1 if hm.group(1).lower() == "yes" else 0
    im = re.search(r'"intention"\s*:\s*"([^"]+)"', text)
    if im:
        cand = im.group(1).strip()
        if cand == "无":
            result["intent"] = "无"
        else:
            for cat in INTENT_CATEGORIES_14:
                if cat == cand or cat in cand:
                    result["intent"] = cat
                    break
    return result
