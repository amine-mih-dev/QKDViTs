"""Make a clean manuscript source (no mark-up) from the highlighted one.

    python make_clean_tex.py highlighted.tex clean.tex

Removes \\rev{...} (keeping its content), the revpar environment, \\color{blue} and \\textcolor{blue}{...},
and the definitions of the mark-up commands.
"""
import sys, re


def strip_cmd(s, cmd):
    """replace every  cmd{...}  by its content (brace-aware)"""
    out, i = [], 0
    while True:
        j = s.find(cmd + "{", i)
        if j < 0:
            out.append(s[i:]); break
        out.append(s[i:j])
        k = j + len(cmd) + 1; depth = 1
        while depth:
            c = s[k]
            if c == "\\":
                k += 2; continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            k += 1
        inner = s[j + len(cmd) + 1:k - 1]
        out.append(inner)
        i = k
    return "".join(out)


src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
# mark-up definitions and their comment block
s = re.sub(r"% --- mark-up -+\n(?:%.*\n)*", "", s)
s = s.replace("\\newcommand{\\rev}[1]{{\\color{blue}#1}}\n", "")
s = s.replace("\\newenvironment{revpar}{\\par\\color{blue}}{\\par}\n", "")
for _ in range(5):                       # nested \rev{\rev{..}} etc.
    s = strip_cmd(s, "\\rev")
s = strip_cmd(s, "\\textcolor{blue}")
s = s.replace("\\begin{revpar}\n", "").replace("\\end{revpar}\n", "")
s = s.replace("\\begin{revpar}", "").replace("\\end{revpar}", "")
s = s.replace("\\color{blue}\\footnotesize", "\\footnotesize")
s = re.sub(r"^\\color\{blue\}\s*\n", "", s, flags=re.M)
s = s.replace("\\color{blue}", "")
left = [x for x in ("\\rev", "revpar", "blue") if x in s]
if left:
    sys.exit(f"mark-up left: {left}")
open(dst, "w", encoding="utf-8").write(s)
print("clean source written:", dst)
