r"""Replace the raw activity strings embedded in atlas-browser pages with placeholders.

scripts/gen_hier_browser.py writes self-contained HTML pages whose inline `const DATA = {...};`
object carries, per fine prototype, the most frequent raw window titles (`top_windows`) and, in
the Chinese page, raw activity snippets used for theme naming (`themes[].name_ctx`). Those
strings come straight from the activity corpus (file names, chat titles, search queries, hosts,
account names, ...). Run this script on every generated page before it leaves your machine:

    python tools/sanitize_atlas_html.py outputs/html/atlas_browser_en.html outputs/html/atlas_browser_zh.html
    python tools/sanitize_atlas_html.py --dry-run PAGE.html          # only print the counts
    python tools/sanitize_atlas_html.py --rules my_rules.json PAGE.html

What changes:
  fine[].top_windows  every window title except the generic system / application titles in
                      GENERIC_TITLES becomes "<placeholder>[.ext] - <app>", e.g.
                      "⟨document⟩.docx - WPS Office", "⟨web page⟩ - Microsoft Edge", "⟨chat⟩";
  themes[].name_ctx   raw activity snippets are masked entirely;
  fine[].top_apps     optional regex renames from --rules (e.g. a niche tool -> a generic name);
  fine[].name         optional regex term generalizations from --rules.
Everything else in the page (theme names, prototype names, numbers) is left as is. The rules
file is a JSON object {"app_renames": [[regex, replacement], ...],
"name_terms": [[regex, replacement], ...]}; keep it private if its patterns are themselves
specific. The script holds only generic rules and is idempotent.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

MARK = "const DATA = "

GENERIC_TITLES = {
    "(untitled window)", "未知窗口", "Unknown", "Untitled", "?", "Task Switching", "任务切换",
    "Task View", "任务视图", "Program Manager", "Search", "搜索栏", "Snap Assist", "贴靠助手",
    "Save As", "另存为", "Open", "Open File", "打开", "选择文件夹", "保存路径", "重命名",
    "File Explorer", "此电脑", "Downloads", "Downloads - File Explorer", "下载 - 文件资源管理器",
    "Notepad", "Untitled - Notepad", "Microsoft Excel", "Microsoft Word", "WPS 表格",
    "正在打开 -", "正在打开 - Excel", "正在打开 - PowerPoint", "正在打开 - Word",
    "Visual Studio Code", "Cursor", "Google Chrome", "Mozilla Firefox", "新标签页 - Google Chrome",
    "无标题 - Google Chrome", "New chat - Google Chrome", "Google 搜索 - Google Chrome",
    "下载记录 - Google Chrome", "Google Gemini - Google Chrome", "gemini.google.com - Google Chrome",
    "ChatGPT - Google Chrome", "ChatGPT — Mozilla Firefox", "DeepSeek — Mozilla Firefox",
    "PDF.js viewer — Mozilla Firefox", "Print — Mozilla Firefox", "新对话 - 豆包",
    "Anaconda PowerShell Prompt (conda)", "Feishu", "飞书", "微信", "QQ", "腾讯会议", "PixPin",
    "PowerToys Settings", "PowerToys 设置", "Sticky Notes", "Windows Shell Experience Host",
    "Windows Shell Experience 主机", "Windows 安全中心", "Windows 默认锁屏界面", "系统托盘溢出窗口。",
    "通知中心", "快速设置", "计算器", "照片", "截图工具覆盖", "Confirm access", "Progress",
    "查找", "查找和替换", "替换", "插入超链接", "设置单元格格式", "编辑数据系列", "更改图表类型",
    "是否保存文档？", "提示", "信息", "选项", "离开此网站？", "继续阅读", "近期的下载记录", "任务列表",
    "新建项目",
}

EXT = {"doc": "document", "docx": "document", "wps": "document", "pdf": "document",
       "md": "document", "txt": "note", "ppt": "slide deck", "pptx": "slide deck",
       "xls": "spreadsheet", "xlsx": "spreadsheet", "csv": "spreadsheet", "py": "code file",
       "ipynb": "notebook", "json": "data file", "jsonl": "data file", "html": "web page",
       "svg": "image", "png": "image", "jpg": "image", "jpeg": "image", "mkv": "video",
       "mp4": "video"}
EXT_RE = re.compile(r"\.(" + "|".join(sorted(EXT, key=len, reverse=True)) + r")(?![A-Za-z0-9])", re.I)

# (pattern on the raw title, canonical app name); first match wins. Titles are often cut at
# about 70 characters, so the suffix patterns also accept truncated forms.
APPS = [
    (r"Xshell", "Xshell"),
    (r"\[SSH:|Visual Studi|Visual Stu|- Visual S", "Visual Studio Code"),
    (r"- Cur(?:sor)?$", "Cursor"),
    (r"Microsoft E|- Micr?o?s?o?f?t?$|- Mic$|- Mi$|和另外 \d+ 个页|and \d+ more pag|- 个人 - |- Personal - ",
     "Microsoft Edge"),
    (r"Mozilla|— Mozilla Firef", "Mozilla Firefox"),
    (r"Google Chrome|- Google Chr|- Goo$|- Google Sear|Google 搜索|Google 表格|- Google Search", "Google Chrome"),
    (r"WPS Off|WPS Office|WPS图片", "WPS Office"),
    (r"- Excel$", "Excel"), (r"- PowerPoint$", "PowerPoint"), (r"- Word$", "Word"),
    (r"- Notepad$", "Notepad"), (r"- 记事本$", "记事本"),
    (r"- File Explorer$|^.+ - File Explorer", "File Explorer"),
    (r"- 文件资源管理器$", "文件资源管理器"),
    (r"- Zotero$", "Zotero"), (r"- 豆包$", "豆包"),
]
# Lower-case top-level domains only: stock codes such as "(1234.HK)" are not URLs.
URL_RE = re.compile(r"https?:|www\d?\.|\b[\w-]+(?:\.[\w-]+)*\.(?:com|cn|hk|net|org|io)(?:/|\b)")
PATH_RE = re.compile(r"(?:^|\s)(?:[A-Za-z]:\\|/Users/|/home/|~/)")
HOST_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\w+@[\w.-]+")
CHAT_RE = re.compile(r" - (?:DeepSeek|Kimi|豆包|ChatGPT|Gemini)\b|^Grok - |- 豆包$")
SEARCH_RE = re.compile(r" - Google 搜索| - Google Search| - 搜索\b|_百度搜索")

CTX_MASK = "⟨context snippet masked⟩"


def app_of(title):
    for pat, app in APPS:
        if re.search(pat, title):
            return app
    return None


def content_of(title, app):
    """Placeholder for the part of the title that is not the application name."""
    if app == "Xshell" or HOST_RE.search(title):
        return "⟨server session⟩"
    if URL_RE.search(title):
        return "⟨URL⟩"
    m = EXT_RE.search(title)
    if m:
        kind = f"⟨{EXT[m.group(1).lower()]}⟩.{m.group(1)}"
        if app in ("Visual Studio Code", "Cursor"):
            return kind + (" - ⟨remote project⟩" if "[SSH:" in title else " - ⟨project⟩")
        return kind
    if PATH_RE.search(title):
        return "⟨local path⟩"
    if CHAT_RE.search(title):
        return "⟨chat⟩"
    if SEARCH_RE.search(title):
        return "⟨search query⟩"
    if app in ("Visual Studio Code", "Cursor"):
        return "⟨project⟩"
    return {"Excel": "⟨spreadsheet⟩", "PowerPoint": "⟨slide deck⟩", "Word": "⟨document⟩",
            "Notepad": "⟨note⟩", "记事本": "⟨note⟩", "File Explorer": "⟨folder⟩",
            "文件资源管理器": "⟨folder⟩", "Zotero": "⟨paper⟩",
            "Microsoft Edge": "⟨web page⟩", "Mozilla Firefox": "⟨web page⟩",
            "Google Chrome": "⟨web page⟩"}.get(app, "⟨window title⟩")


def clean_title(title):
    if title in GENERIC_TITLES or "⟨" in title:
        return title
    app = app_of(title)
    body = content_of(title, app)
    if app is None:
        return body
    return f"{body} — {app}" if app == "Mozilla Firefox" else f"{body} - {app}"


def load_rules(path):
    if path is None:
        return [], []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    apps = [(re.compile(p, re.I), r) for p, r in raw.get("app_renames", [])]
    terms = [(re.compile(p), r) for p, r in raw.get("name_terms", [])]
    return apps, terms


def sanitize(data, counts, app_rules, term_rules):
    def clean_app(a):
        for pat, new in app_rules:
            if pat.search(a):
                return new
        return a

    def clean_name(s):
        for pat, new in term_rules:
            s = pat.sub(new, s)
        return s

    for f in data["fine"]:
        for key, fn in (("top_windows", clean_title), ("top_apps", clean_app), ("name", clean_name)):
            if key not in f:
                continue
            vals = f[key] if isinstance(f[key], list) else [f[key]]
            new = [fn(v) for v in vals]
            counts[key] += sum(a != b for a, b in zip(vals, new))
            f[key] = new if isinstance(f[key], list) else new[0]
    for t in data.get("themes", []):
        if "name_ctx" in t:
            counts["name_ctx"] += sum(c != CTX_MASK for c in t["name_ctx"])
            t["name_ctx"] = [CTX_MASK for _ in t["name_ctx"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pages", nargs="+", type=Path, help="HTML pages written by gen_hier_browser.py")
    ap.add_argument("--rules", default=None, help="optional JSON with app_renames / name_terms")
    ap.add_argument("--dry-run", action="store_true", help="only print the counts")
    args = ap.parse_args()
    app_rules, term_rules = load_rules(args.rules)
    for page in args.pages:
        text = page.read_bytes().decode("utf-8")
        if text.count(MARK) != 1:
            sys.exit(f"{page.name}: expected one '{MARK}'")
        start = text.index(MARK) + len(MARK)
        data, end = json.JSONDecoder().raw_decode(text, start)
        if json.dumps(data, ensure_ascii=False) != text[start:end]:
            sys.exit(f"{page.name}: DATA does not round-trip through json.dumps; not touching it")
        counts = Counter()
        sanitize(data, counts, app_rules, term_rules)
        out = text[:start] + json.dumps(data, ensure_ascii=False) + text[end:]
        left = [w for f in data["fine"] for w in f.get("top_windows", [])
                if w not in GENERIC_TITLES and "⟨" not in w]
        if left:
            sys.exit(f"{page.name}: titles neither generic nor masked: {len(left)}")
        print(f"{page.name}: replaced {dict(counts) or 'nothing (already clean)'}")
        if not args.dry_run and out != text:
            page.write_bytes(out.encode("utf-8"))


if __name__ == "__main__":
    main()
