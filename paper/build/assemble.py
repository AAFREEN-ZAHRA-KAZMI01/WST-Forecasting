import re
s = open("/home/claude/phase4/main_src.tex").read()
s = re.sub(r"\\input\{(tables/[^}]+)\}", lambda m: open("/home/claude/phase4/paper/" + m.group(1)).read().rstrip(), s)
open("/home/claude/phase4/paper/main.tex", "w").write(s)
