# -*- coding: utf-8 -*-
"""把 docs/REPORT.md 转成自包含的 HTML（图片用相对路径，样式内联）。

只支持报告里实际用到的语法：标题、表格、列表、引用、代码块、行内粗体/代码、图片。
不追求通用，够用即可 —— 目的是让报告能直接带图阅读。

产出：docs/REPORT.html
"""
import html
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "REPORT.md"
OUT = ROOT / "docs" / "REPORT.html"

CSS = """
:root{--fg:#1f2328;--muted:#59636e;--line:#d1d9e0;--bg:#fff;--code:#f6f8fa;--accent:#2f6feb}
*{box-sizing:border-box}
body{margin:0;padding:48px 20px 96px;background:var(--bg);color:var(--fg);
 font:16px/1.75 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:980px;margin:0 auto}
h1{font-size:30px;margin:0 0 8px;letter-spacing:-.4px}
h2{font-size:23px;margin:44px 0 14px;padding-bottom:8px;border-bottom:1px solid var(--line)}
h3{font-size:18px;margin:28px 0 10px}
p{margin:10px 0}
ul,ol{margin:10px 0;padding-left:26px}
li{margin:5px 0}
code{background:var(--code);padding:1.5px 5px;border-radius:4px;font-size:13.5px;
 font-family:ui-monospace,Consolas,monospace}
pre{background:var(--code);padding:14px 16px;border-radius:8px;overflow:auto}
pre code{background:none;padding:0}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14.5px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:8px 12px;text-align:left;vertical-align:top}
th{background:#f6f8fa;font-weight:600;white-space:nowrap}
tr:nth-child(even) td{background:#fcfcfd}
blockquote{margin:16px 0;padding:12px 18px;border-left:4px solid var(--accent);
 background:#f7f9fc;color:#33404d;border-radius:0 6px 6px 0}
blockquote p{margin:6px 0}
img{max-width:100%;height:auto;display:block;margin:18px auto;border:1px solid var(--line);border-radius:8px}
hr{border:none;border-top:1px solid var(--line);margin:36px 0}
a{color:var(--accent)}
strong{font-weight:650}
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    # 行内代码先占位，避免里面的 * 被当成粗体
    codes = []

    def keep(m):
        codes.append(m.group(1))
        return "\x00%d\x00" % (len(codes) - 1)

    s = re.sub(r"`([^`]+)`", keep, s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)([^*]+?)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    for i, c in enumerate(codes):
        s = s.replace("\x00%d\x00" % i, "<code>%s</code>" % html.escape(c, quote=False))
    return s


def split_row(line: str):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_sep(line: str) -> bool:
    return bool(re.match(r"^\|?[\s:\-\|]+\|?$", line.strip())) and "-" in line


def convert(md: str) -> str:
    lines = md.splitlines()
    out, i = [], 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.strip()

        # 代码块
        if s.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>%s</code></pre>" % html.escape("\n".join(buf)))
            continue

        # 表格
        if s.startswith("|") and i + 1 < n and is_sep(lines[i + 1]):
            head = split_row(line)
            i += 2
            body = []
            while i < n and lines[i].strip().startswith("|"):
                body.append(split_row(lines[i]))
                i += 1
            t = ['<table><thead><tr>']
            t += ["<th>%s</th>" % inline(c) for c in head]
            t.append("</tr></thead><tbody>")
            for r in body:
                cells = (r + [""] * len(head))[:len(head)]
                t.append("<tr>" + "".join("<td>%s</td>" % inline(c) for c in cells) + "</tr>")
            t.append("</tbody></table>")
            out.append("".join(t))
            continue

        # 标题
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            lv = len(m.group(1))
            out.append("<h%d>%s</h%d>" % (lv, inline(m.group(2)), lv))
            i += 1
            continue

        # 分割线
        if s in ("---", "***", "___"):
            out.append("<hr>")
            i += 1
            continue

        # 图片
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m:
            out.append('<img src="%s" alt="%s">' % (html.escape(m.group(2)), html.escape(m.group(1))))
            i += 1
            continue

        # 引用（连续）
        if s.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            inner = convert("\n".join(buf))
            out.append("<blockquote>%s</blockquote>" % inner)
            continue

        # 无序 / 有序列表
        if re.match(r"^\s*[-*+]\s+", line) or re.match(r"^\s*\d+\.\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            items = []
            while i < n:
                cur = lines[i]
                m2 = re.match(r"^\s*(?:[-*+]|\d+\.)\s+(.*)$", cur)
                if not m2:
                    break
                items.append(m2.group(1))
                i += 1
            out.append("<%s>%s</%s>" % (tag, "".join("<li>%s</li>" % inline(x) for x in items), tag))
            continue

        # 空行
        if not s:
            i += 1
            continue

        # 段落（连续非空行）
        buf = [line]
        i += 1
        while i < n and lines[i].strip() and not re.match(
                r"^\s*(#{1,6}\s|\||>|```|!\[|(?:[-*+]|\d+\.)\s|---)", lines[i]):
            buf.append(lines[i])
            i += 1
        out.append("<p>%s</p>" % inline(" ".join(x.strip() for x in buf)))

    return "\n".join(out)


def main():
    md = MD.read_text(encoding="utf-8")
    body = convert(md)
    doc = ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
           "<title>P² 复现报告</title><style>%s</style></head><body><main>%s</main></body></html>"
           % (CSS, body))
    OUT.write_text(doc, encoding="utf-8")
    print("saved:", OUT, len(doc), "chars")


if __name__ == "__main__":
    main()
