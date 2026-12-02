r"""Answer extractor (answer_points scripts/extract_v2.py + the Step 1 helpers it uses, copied unchanged).

  1. the row's requested format found -> answer = that span, format_ok = True
  2. else \boxed{} or <final_answer>...</final_answer> (only these two; if both, the one that ends later)
     -> answer = that span, format_ok = False (format penalty)
  3. else no answer (reward 0)
Every format, the fallback included: take the LAST opening marker; if it does not close properly there is no match
for that format (never an earlier match). ((X)) also accepts whitespace between the two parentheses: "( (X) )".
Run it on clean(response) (precheck.clean).
"""
import re

FORMATS = ("boxed", "final_answer_tag", "final_answer_paren", "answer_paren", "answer_sq", "answer_is_sq", "pipes",
           "angle", "dparen", "bold")
FALLBACK = ["boxed", "final_answer_tag"]


def escaped(s, i):
    """True if s[i] is preceded by an odd number of backslashes (LaTeX \\{ \\( \\[ ...)."""
    n = 0
    while i - 1 - n >= 0 and s[i - 1 - n] == "\\":
        n += 1
    return n % 2 == 1


def match_close(s, i, open_ch, close_ch):
    """s[i] == open_ch. Index of its matching close_ch (escaped brackets are ignored), or None."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c not in (open_ch, close_ch) or escaped(s, j):
            continue
        depth += 1 if c == open_ch else -1
        if depth == 0:
            return j
    return None


BRACKET_PREFIX = {  # format -> (prefix, open char, close char); the prefix starts or ends with the open char
    "boxed": ("\\boxed{", "{", "}"),
    "final_answer_paren": ("(Final Answer:", "(", ")"),
    "answer_paren": ("(Answer:", "(", ")"),
    "answer_sq": ("[Answer:", "[", "]"),
    "answer_is_sq": ("Answer is [", "[", "]"),
}


def last_bracket(s, prefix, open_ch, close_ch):
    open_at = 0 if prefix[0] == open_ch else len(prefix) - 1
    ms = [m for m in re.finditer(re.escape(prefix), s) if not escaped(s, m.start() + open_at)]
    if not ms:
        return None
    m = ms[-1]
    j = match_close(s, m.start() + open_at, open_ch, close_ch)
    if j is None or j < m.end():
        return None
    return s[m.end():j], j + 1


def last_dparen(s):
    """((X)): the outer ( must close directly after the inner ( closes."""
    ms = [m for m in re.finditer(r"\(\(", s) if not escaped(s, m.start())]
    if not ms:
        return None
    i = ms[-1].start()
    j = match_close(s, i, "(", ")")
    k = match_close(s, i + 1, "(", ")")
    if j is None or k != j - 1:
        return None
    return s[i + 2:k], j + 1


def last_angle(s):
    """<<X>>, nested << >> balanced."""
    i = s.rfind("<<")
    if i == -1:
        return None
    depth, p = 0, i
    while p < len(s):
        if s.startswith("<<", p):
            depth, p = depth + 1, p + 2
        elif s.startswith(">>", p):
            depth, p = depth - 1, p + 2
            if depth == 0:
                return s[i + 2:p - 2], p
        else:
            p += 1
    return None


def last_until(s, open_re, close_tok):
    """Last opening (regex), closed by the next close_tok (<final_answer>, Final Answer: ||X||)."""
    ms = list(re.finditer(open_re, s))
    if not ms:
        return None
    e = s.find(close_tok, ms[-1].end())
    if e == -1:
        return None
    return s[ms[-1].end():e], e + len(close_tok)


def last_bold(s):
    """** opens and closes alike: paired left to right; an odd count means the last ** is unclosed."""
    pos = [m.start() for m in re.finditer(r"\*\*", s)]
    if not pos or len(pos) % 2:
        return None
    a, b = pos[-2], pos[-1]
    return s[a + 2:b], b + 2


def stray_close(s, open_ch, close_ch):
    """True if s has a close_ch with no matching open_ch (escaped ones ignored)."""
    depth = 0
    for j, c in enumerate(s):
        if c in (open_ch, close_ch) and not escaped(s, j):
            depth += 1 if c == open_ch else -1
            if depth < 0:
                return True
    return False


def last_match(fmt, s):
    if fmt == "boxed":
        # also not closed properly: a stray } after the box means the model meant the box to end there
        m = last_bracket(s, *BRACKET_PREFIX[fmt])
        return None if m is None or stray_close(s[m[1]:], "{", "}") else m
    if fmt in BRACKET_PREFIX:
        return last_bracket(s, *BRACKET_PREFIX[fmt])
    if fmt == "final_answer_tag":
        return last_until(s, r"<final_answer>", "</final_answer>")
    if fmt == "pipes":
        # anchored on the keyword every pipes instruction contains ("Final Answer: ||X||")
        return last_until(s, r"Final Answer:\s*\|\|", "||")
    if fmt == "angle":
        return last_angle(s)
    if fmt == "dparen":
        return last_dparen(s)
    if fmt == "bold":
        return last_bold(s)
    raise ValueError(fmt)


def last_dparen_ws(s):
    """((X)) with optional whitespace between the parentheses: "( (X) )". Last opening "(\\s*(" only."""
    ms = [m for m in re.finditer(r"\((\s*)\(", s) if not escaped(s, m.start())]
    if not ms:
        return None
    m = ms[-1]
    i, k0 = m.start(), m.end() - 1          # outer "(", inner "("
    j = match_close(s, i, "(", ")")
    k = match_close(s, k0, "(", ")")
    if j is None or k is None or s[k + 1:j].strip():
        return None
    return s[k0 + 1:k], j + 1


def find(fmt, s):
    """-> (answer, end) or (None, None), with the whitespace-tolerant ((X))."""
    m = last_dparen_ws(s) if fmt == "dparen" else last_match(fmt, s)
    if m is None or not m[0].strip():
        return None, None
    return m[0].strip(), m[1]


def extract(fmt, s):
    """-> dict(answer, format_ok, matched_format, end). A requested format outside FORMATS (e.g. "none") is not
    searched: only the fallback can match, with format_ok = False (export addition; every kept row has a known
    format)."""
    if fmt in FORMATS:
        ans, end = find(fmt, s)
        if ans is not None:
            return {"answer": ans, "format_ok": True, "matched_format": fmt, "end": end}
    hits = [(f, *find(f, s)) for f in FALLBACK if f != fmt]
    hits = [h for h in hits if h[1] is not None]
    if hits:
        f, ans, end = max(hits, key=lambda h: h[2])
        return {"answer": ans, "format_ok": False, "matched_format": f, "end": end}
    return {"answer": None, "format_ok": False, "matched_format": None, "end": None}
