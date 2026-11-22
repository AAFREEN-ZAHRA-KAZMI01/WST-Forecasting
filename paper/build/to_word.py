"""Pre-process main.tex into a pandoc-friendly LaTeX file (resolve \ref via main.aux, number captions/theorems, flatten IEEE macros)."""
import re
P = "/home/claude/phase4/paper/"
s = open(P + "main.tex").read(); aux = open(P + "main.aux").read()
def braced(t, i):           # t[i] == '{' -> return (content, end index)
    d = 0
    for j in range(i, len(t)):
        if t[j] == "{": d += 1
        elif t[j] == "}":
            d -= 1
            if d == 0: return t[i + 1:j], j + 1
    raise ValueError
lab = {}
for m in re.finditer(r"\\newlabel\{([^}]+)\}\{", aux):
    inner, _ = braced(aux, m.end() - 1)          # {{num}{page}...}
    num, _ = braced(inner, 0)
    lab[m.group(1)] = re.sub(r"\\mbox\s*\{([^}]*)\}", r"\1", num).strip()
# captions: prefix with numbers taken from the labels that follow them
out, i = [], 0
while True:
    k = s.find("\\caption{", i)
    if k < 0: out.append(s[i:]); break
    cap, e = braced(s, k + 8)
    m = re.match(r"\s*\\label\{([^}]+)\}", s[e:])
    pre = ""
    if m:
        L = m.group(1); n = lab.get(L, "?")
        pre = f"TABLE {n}. " if L.startswith("tab:") else (f"Fig. {n}. " if L.startswith("fig:") else (f"Algorithm {n}. " if L.startswith("alg:") else ""))
    out.append(s[i:k] + "\\caption{" + pre + cap + "}"); i = e
s = "".join(out)
# theorems / propositions
def thm(mo):
    kind, name, L = mo.group(1), mo.group(2), mo.group(3)
    return f"\\noindent\\textbf{{{kind.capitalize()} {lab.get(L,'?')} ({name}).}} "
s = re.sub(r"\\begin\{(theorem|proposition)\}\[([^\]]*)\]\\label\{([^}]+)\}", thm, s)
s = re.sub(r"\\end\{(theorem|proposition)\}", "", s)
# references
s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({lab.get(m.group(1),'?')})", s)
s = re.sub(r"\\ref\{([^}]+)\}", lambda m: lab.get(m.group(1), "?"), s)
# IEEE specifics
s = s.replace("\\IEEEPARstart{L}{ong}", "Long")
s = re.sub(r"\\markboth\{.*?\}\{.*?\}\n", "", s)
s = s.replace("\\begin{IEEEkeywords}", "\\noindent\\textbf{Index Terms---}").replace("\\end{IEEEkeywords}", "")
a0 = s.index("\\author{"); a1 = s.index("\\maketitle")
s = s[:a0] + "\\author{Aafreen Zahra Kazmi, [Co-author 2], and [Co-author 3]}\n\\date{Department of Artificial Intelligence, FAST National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad, Pakistan. Corresponding author: A. Z. Kazmi, e-mail: [email]. Mathematical Foundations for AI, research project, November 2026.}\n" + s[a1:]
s = s.replace("\\appendices", "")
for old, new in [("\\section{Proofs}", "\\section*{Appendix A: Proofs}"), ("\\section{Additional results}", "\\section*{Appendix B: Additional results}"),
                 ("\\section{Mechanism analysis}", "\\section*{Appendix C: Mechanism analysis}"), ("\\section{Reproducibility checklist}", "\\section*{Appendix D: Reproducibility checklist}")]:
    s = s.replace(old, new)
# algorithm -> numbered steps
a0 = s.index("\\begin{algorithm}"); a1 = s.index("\\end{algorithm}") + len("\\end{algorithm}")
alg = r"""\noindent\textbf{Algorithm 1. Training with the WST-AR($p$) loss.} \emph{Input:} training windows $\{(x_i,y_i)\}$, forecaster $f_\beta$, order $p$, learning rates $\eta_\beta,\eta_\theta$.
\begin{enumerate}
\item Initialise $\beta$; for each channel $c$: $\theta_c\gets0$ ($\kappa=0$), $v_{0,c}\gets1$, $\nu\gets10$.
\item For epoch $=1,\dots,E_{\max}$ and for each mini-batch $\mathcal B$:
\begin{enumerate}
\item $\hat y\gets f_\beta(x)$, $r\gets y-\hat y$ (per channel);
\item $\kappa\gets0.999\tanh(\theta)$; compute $\phi^{(m)},v_m$ by (3);
\item $z\gets$ innovations (4); $\frac12\log|\Sigma|\gets\frac12\sum_t\log v_{m_t}$;
\item $\ell\gets$ mean over $\mathcal B$ and channels of (1);
\item update $\beta$ with Adam$(\nabla_\beta\ell,\eta_\beta)$ and $\{\theta,v_0,\eta\}$ with Adam$(\nabla\ell,\eta_\theta)$.
\end{enumerate}
\item After each epoch evaluate validation MSE; stop if there is no improvement for 3 epochs.
\item Return $f_\beta$ (and optionally $\kappa,v_0,\nu$ for the predictive distribution).
\end{enumerate}"""
s = s[:a0] + alg + s[a1:]
s = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", "", s)
s = s.replace("\\newcolumntype{P}[1]{>{\\raggedright\\arraybackslash}p{#1}}", "")

s = re.sub(r"P\{([0-9.]+)cm\}", r"p{\1cm}", s)
s = s.replace("\\bibliographystyle{IEEEtran}\n\\bibliography{refs}", "\\section*{References}\n")
s = s.replace("\\frac{d\\beta_\\epsilon}{d\\epsilon}\\big|_{0}", "\\dot\\beta_\\epsilon(0)").replace("For epoch $=1,\\dots,E_{\\max}$", "For epochs $e=1,\\dots,E_{\\max}$")
s = s.replace(r"|\Sigma|^{1/2}}", r"\det(\Sigma)^{1/2}}").replace(r"\frac{d\beta_\epsilon}{d\epsilon}\Big|_0", r"\dot\beta_\epsilon(0)").replace(r"\Big\|", r"\|").replace(r"|_{\Sigma_0}", r"\vert_{\Sigma_0}").replace(r"\big\vert_{\Sigma_0}", r"\vert_{\Sigma_0}")
def _split_alignstar(m):
    raw = [x.replace("&", "").replace("\\quad", "").replace("\\qquad", "").strip() for x in re.split(r"\\\\(?:\[[^\]]*\])?", m.group(1)) if x.strip()]
    parts = []
    for x in raw:
        if parts and not x.startswith("="):
            parts[-1] = parts[-1] + " " + x
        else:
            parts.append(x)
    if len(parts) > 1 and "=" not in parts[0]:
        parts = [parts[0] + " " + parts[1]] + parts[2:]
    lhs = parts[0].split("=")[0].strip()
    out = []
    for y in parts:
        if y.startswith("=") and lhs:
            y = lhs + y
        out.append("\\begin{equation*}" + y + "\\end{equation*}")
    return "\n".join(out)
s = re.sub(r"\\begin\{align\*\}(.*?)\\end\{align\*\}", _split_alignstar, s, flags=re.S)
for a, b in [("\\Big[", "["), ("\\Big]", "]"), ("\\Big(", "("), ("\\Big)", ")"), ("\\big(", "("), ("\\big)", ")"), ("\\big[", "["), ("\\big]", "]"), ("\\tfrac", "\\frac"), ("\\!", ""), ("\\mathrm{softplus}", "\\operatorname{softplus}"), ("\\mathrm{rFFT}", "\\operatorname{rFFT}"), ("\\mathrm{Gamma}", "\\operatorname{Gamma}"), ("\\textstyle", ""), ("\\big|", "|"), ("\\;", " "), ("$+$", "+"), ("\\FloatBarrier", ""), ("\\onecolumn", ""), ("\\clearpage", "")]:
    s = s.replace(a, b)
s = re.sub(r"\{\\tiny\$\\pm\$\.(\d+)\}", lambda m: " ± 0." + m.group(1), s)
s = re.sub(r"\\cmidrule\(lr\)\{[^}]*\}", "", s)
for a, b in [("$^\\S$", "§"), ("$^\\ast$", "*"), ("$^\\dagger$", "†"), ("$^\\ddagger$", "‡"), ("$^*$", "*"), ("$<$", "<"), ("$_{\\pm\\text{sd}}$", " ± sd")]:
    s = s.replace(a, b)
s = s.replace("{table*}", "{table}").replace("{figure*}", "{figure}")
s = re.sub(r"\\label\{(eq:[^}]+)\}(?=\s*(\\\\|\n\\end\{align\}))", lambda m: "\\qquad (" + lab.get(m.group(1), "?") + ")", s)
s = s.replace("\\nonumber", "")
def split_align(mo):
    body = re.sub(r"\\\\\s*&\\qquad\\quad", " ", mo.group(1))          # join continuation lines
    lines = [x.strip() for x in re.split(r"\\\\", body) if x.strip()]
    return "\n".join("\\begin{equation}" + x.replace("&", "") + "\\end{equation}" for x in lines)
s = re.sub(r"\\begin\{align\}(.*?)\\end\{align\}", split_align, s, flags=re.S)
def flat(mo):
    body = mo.group(2).replace("\\begin{aligned}", "").replace("\\end{aligned}", "").replace("&", "")
    body = re.sub(r"\\\\\s*", lambda _m: " \\quad ", body)
    tag = ""
    if mo.group(1):
        L = re.search(r"\{([^}]+)\}", mo.group(1)).group(1); tag = "\\qquad (" + lab.get(L, "?") + ")"
    return "\\begin{equation}" + body.rstrip().rstrip(".,") + tag + "\\end{equation}"
s = re.sub(r"\\begin\{equation\}\s*(\\label\{[^}]+\})?(.*?)\\end\{equation\}", flat, s, flags=re.S)
s = s.replace(r'\xrightarrow[\nu\to\infty]{}', r'\underset{\nu\to\infty}{\longrightarrow}').replace(r'\hfill$\blacksquare$', ' ∎').replace(r'\\[2pt]', r'\\')
s = re.sub(r"\\(FloatBarrier|onecolumn|clearpage)", "", s)
s = re.sub(r"\$-\$", "−", s); s = re.sub(r"\$\+\$", "+", s)
s = re.sub(r"\$([+-])(\d+(?:\.\d+)?)\$", lambda m: ("−" if m.group(1) == "-" else "+") + m.group(2), s)
open("/home/claude/phase4/word/word.tex", "w").write(s)
print("ok", s.count("?"))
