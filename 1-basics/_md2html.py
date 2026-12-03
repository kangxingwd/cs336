import re, html

src = open("_handout_zh.md", encoding="utf-8").read()
lines = src.split("\n")

out = []
i = 0
in_code = False
code_buf = []
para = []

def flush_para():
    global para
    if para:
        t = "<p>" + " ".join(para) + "</p>"
        out.append(t)
        para = []

def esc(s):
    return html.escape(s, quote=False)

def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return s

while i < len(lines):
    ln = lines[i]
    if ln.strip().startswith("```"):
        flush_para()
        if in_code:
            out.append("<pre><code>" + esc("\n".join(code_buf)) + "</code></pre>")
            code_buf = []
            in_code = False
        else:
            in_code = True
        i += 1
        continue
    if in_code:
        code_buf.append(ln)
        i += 1
        continue
    m = re.match(r"^(#{1,6})\s+(.*)$", ln)
    if m:
        flush_para()
        level = len(m.group(1))
        out.append("<h%d>%s</h%d>" % (level, inline(m.group(2)), level))
        i += 1
        continue
    if re.match(r"^\s*[-*]\s+", ln):
        flush_para()
        items = []
        while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
            items.append("<li>" + inline(re.sub(r"^\s*[-*]\s+", "", lines[i])) + "</li>")
            i += 1
        out.append("<ul>" + "".join(items) + "</ul>")
        continue
    if re.match(r"^\s*\d+\.\s+", ln):
        flush_para()
        items = []
        while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
            items.append("<li>" + inline(re.sub(r"^\s*\d+\.\s+", "", lines[i])) + "</li>")
            i += 1
        out.append("<ol>" + "".join(items) + "</ol>")
        continue
    if ln.strip() == "":
        flush_para()
        i += 1
        continue
    para.append(inline(ln))
    i += 1

flush_para()

body = "\n".join(out)

css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", "Microsoft YaHei", sans-serif; font-size: 11pt; line-height: 1.5; color:#111; }
h1 { font-size: 20pt; border-bottom:2px solid #333; padding-bottom:6px; margin-top:18px; }
h2 { font-size: 16pt; border-bottom:1px solid #999; padding-bottom:4px; margin-top:16px; page-break-after: avoid; }
h3 { font-size: 13pt; margin-top:14px; page-break-after: avoid; }
h4 { font-size: 12pt; margin-top:12px; }
p { margin: 6px 0; }
pre { background:#f4f4f4; border:1px solid #ddd; border-radius:4px; padding:10px; font-family: Consolas, monospace; font-size: 9.5pt; white-space: pre-wrap; }
code { font-family: Consolas, monospace; background:#f0f0f0; padding:1px 4px; border-radius:3px; font-size:10pt; }
pre code { background:none; padding:0; }
strong { font-weight: bold; }
ul, ol { margin: 6px 0 6px 20px; }
li { margin: 2px 0; }
"""

html_doc = "<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + css + "</style></head><body>" + body + "</body></html>"
open("_handout_zh.html", "w", encoding="utf-8").write(html_doc)
print("html written", len(html_doc))
