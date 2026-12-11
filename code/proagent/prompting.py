"""Prompt templates: zero-shot, CoT, and self-consistency, following Appendix D."""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an intelligent assistant responsible for monitoring user screen activity. "
    "Based on the user's current screen state and recent behavior, determine whether "
    "the user needs help from an AI assistant."
)

INTENT_CATEGORIES = [
    "信息查询", "知识问答", "数据分析", "代码编程", "内容生成", "建议咨询",
    "总结归纳", "文档编辑", "对比评测", "翻译", "创意设计", "格式转换",
    "数学计算", "功能测试", "纠错", "未分类",
]

_OUTPUT_FORMAT = (
    "Respond strictly in the following format (3 lines):\n"
    "Need help: Yes/No\n"
    f"Intention category: <one of: {', '.join(INTENT_CATEGORIES)}>\n"
    "Predicted user query: <if help is needed, the specific question the user would "
    "ask an AI assistant, written in Chinese; otherwise write 无>"
)

_ZEROSHOT_TASK = (
    "## Task\n"
    "Based on the context above, determine whether the user currently needs help "
    "from an AI assistant, and predict the user's intention.\n"
    + _OUTPUT_FORMAT
)

_COT_TASK = (
    "## Task\n"
    "Think step by step:\n"
    "1. Describe what the user is currently doing\n"
    "2. Analyze potential problems or needs the user may encounter\n"
    "3. Judge whether AI assistance is needed (yes/no)\n"
    "4. Classify the user's intention category from the predefined set\n\n"
    f"Predefined intention categories: {', '.join(INTENT_CATEGORIES)}\n\n"
    "After your reasoning, give the final answer.\n"
    + _OUTPUT_FORMAT
)


def build_messages(context: str, method: str, memory: str | None = None) -> list[dict]:
    task = _COT_TASK if method == "cot" else _ZEROSHOT_TASK
    body = f"{context}\n\n{memory}\n\n{task}" if memory else f"{context}\n\n{task}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": body},
    ]


INTENT_CATEGORIES_14 = [
    "未分类", "知识问答", "数据分析", "总结归纳", "对比评测",
    "信息查询", "代码编程", "数学计算", "内容生成", "建议咨询",
    "文档编辑", "创意设计", "格式转换", "翻译",
]
CATEGORIES_STR_14 = "、".join(INTENT_CATEGORIES_14)

JSON14_SYSTEM_PROMPT = (
    "你是一个智能助手的决策模块。根据用户行为摘要和当前状态，判断用户是否需要AI助手介入。\n\n"
    "判断规则（need_help = \"yes\" 需要有明确证据）：\n"
    "以下情况才判断为 yes：\n"
    "- 用户在搜索引擎中反复搜索同一个问题的不同表述（说明遇到困难）\n"
    "- 用户主动向AI助手提问（conversation中有user_queries）\n"
    "- 用户反复尝试操作但失败（如编辑→撤销→重新编辑的循环）\n"
    "- 用户长时间停顿在一个任务上（空闲时间异常长）\n"
    "- 摘要明确提到用户遇到错误、报错、或卡住\n\n"
    "以下情况判断为 no（常见误判，注意避免）：\n"
    "- 用户在浏览器中阅读文档、文章、教程 → 这是正常学习，不需要帮助\n"
    "- 用户在编辑器中正常编写代码或文档 → 正常工作\n"
    "- 用户在多个标签页之间切换 → 正常浏览行为\n"
    "- 重复使用同一个应用 → 这不代表遇到困难，可能只是在持续使用\n"
    "- 信息不足或不确定 → 默认 no\n\n"
    "意图识别：\n"
    f"- 意图类别：{CATEGORIES_STR_14}\n"
    "- 如果 need_help = \"no\"，intention 必须为 \"无\"\n\n"
    "输出要求：\n"
    "只输出一个JSON对象，不要任何解释。\n"
    "{\"need_help\": \"yes/no\", \"intention\": \"意图类别\"}"
)


def build_messages_json14(context: str) -> list[dict]:
    return [
        {"role": "system", "content": JSON14_SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\n请判断用户是否需要帮助。"},
    ]
