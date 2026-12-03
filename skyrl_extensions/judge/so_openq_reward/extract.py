r"""Answer extractor (answer_points scripts/extract_v2.py + the Step 1 helpers it uses, copied unchanged).

  1. the row's requested format found -> answer = that span, format_ok = True
  2. else \boxed{} or <final_answer>...</final_answer> (only these two; if both, the one that ends later)
     -> answer = that span, format_ok = False (format penalty)
  3. else no answer (reward 0)
Every format, the fallback included: take the LAST opening marker; if it does not close properly there is no match
for that format (never an earlier match). ((X)) also accepts whitespace between the two parentheses: "( (X) )".
Run it on clean(response) (precheck.clean).

Five changes, each off by default (RewardSettings; harbor-setup additions, not in the export):
  dparen_final        ((X)) that the rule above misses (X has unbalanced parentheses, or text between the two closing
                      parentheses): the last "((" to the final "))" after it, only if nothing but whitespace and closing
                      markup (* _ ~ ` and punctuation) follows that "))". Requested format, format_ok = True.
  answer_is_any_case  answer_is_sq: "answer is [" in any case ("The correct answer is [X]"). Requested format.
  placeholders        the answer, after a leading "Answer:" / "Final answer:", is X, answer, your answer here or final
                      answer (case ignored): no answer (reward 0, no judge call). Applied to whatever was extracted.
  bold_at_end         requested bold: the last bold span is the answer only if nothing but whitespace, markup or
                      punctuation follows it; otherwise the bold rule gives no answer and the fallbacks apply
  near_miss           bold with an odd number of "**": the markers are paired from the end of the response (the last
                      two are the last span) instead of no match. Requested format, format_ok = True, rule
                      bold_from_end. And three more fallbacks (format_ok = False), tried only when neither the requested
                      format nor \boxed{} / <final_answer> gives an answer:
                      bold_label       requested bold and the last bold span is a label ending in ":" (that span is then
                                       not the answer): the text after it to the end of its paragraph
                      paren_paragraph  requested ((X)) not found and the last non-empty paragraph (or else its last
                                       line), without surrounding markup (* _ `), is one pair of single parentheses:
                                       its content
                      bracket_paragraph  requested "Answer is [X]" not found and the last non-empty paragraph (or else
                                       its last line), without surrounding markup, is one bare [...]: its content
Every result carries "rule": requested, bold_from_end, dparen_final, fallback, bold_label, paren_paragraph,
bracket_paragraph, placeholder (answer dropped) or None (no answer).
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


def last_bracket(s, prefix, open_ch, close_ch, flags=0):
    open_at = 0 if prefix[0] == open_ch else len(prefix) - 1
    ms = [m for m in re.finditer(re.escape(prefix), s, flags) if not escaped(s, m.start() + open_at)]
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


def last_bold(s, from_end=False):
    """** opens and closes alike: paired left to right; an odd count means the last ** is unclosed (no match).
    from_end (near_miss): paired from the end instead, so an odd count leaves the first ** unpaired."""
    pos = [m.start() for m in re.finditer(r"\*\*", s)]
    if len(pos) < 2 or (len(pos) % 2 and not from_end):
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


def last_dparen_final(s):
    """dparen_final: the last "((" ("( (" too, as last_dparen_ws) to the final "))" (") )" too) after it. Single
    parentheses in between are part of the answer, balanced or not."""
    ms = [m for m in re.finditer(r"\((\s*)\(", s) if not escaped(s, m.start())]
    if not ms:
        return None
    k0 = ms[-1].end() - 1                                          # inner "("
    cs = [m for m in re.finditer(r"(?=\)(\s*)\))", s)                # overlapping: the final pair of a ")))" run
          if m.start() > k0 and not escaped(s, m.start()) and not escaped(s, m.start() + 1 + len(m.group(1)))]
    if not cs:
        return None
    k = cs[-1].start()                                             # inner ")"
    end = k + 2 + len(cs[-1].group(1))
    if not re.fullmatch(TRAILING_MARKUP, s[end:]):
        return None                                                # more text after it: not the answer
    return s[k0 + 1:k], end


# what may follow the final "))" of dparen_final: whitespace and closing markup (bold, italics, code, punctuation)
TRAILING_MARKUP = r"[\s*_~`.,;:!?'\"’”…]*"
# what may follow the last bold span with bold_at_end: the same, and closing brackets
BOLD_TRAILING = r"[\s*_~`.,;:!?'\"’”…)\]}]*"


PARAGRAPH_BREAK = r"\n[ \t]*\n"


def bold_label(s):
    """near_miss, bold: the last bold span (paired from the end) ends in ":" -> the text after it to the end of its
    paragraph."""
    m = last_bold(s, from_end=True)
    if m is None or not m[0].strip().endswith(":"):
        return None
    brk = re.search(PARAGRAPH_BREAK, s[m[1]:])
    stop = m[1] + brk.start() if brk else len(s)
    return s[m[1]:stop], stop


def enclosed_paragraph(s, open_ch, close_ch):
    """The last non-empty paragraph, or else its last line, without surrounding markup (whitespace, * _ `), is
    entirely one open_ch ... close_ch pair -> (its content, end)."""
    starts = [0] + [m.end() for m in re.finditer(PARAGRAPH_BREAK, s)]
    ends = [m.start() for m in re.finditer(PARAGRAPH_BREAK, s)] + [len(s)]
    for a, b in reversed(list(zip(starts, ends))):
        if not s[a:b].strip(MARKUP):
            continue
        line = s.rfind("\n", a, a + len(s[a:b].rstrip())) + 1
        for a2 in dict.fromkeys((a, max(a, line))):        # the paragraph, then its last line ("  \n" breaks)
            p = s[a2:b].strip(MARKUP)
            if p and p[0] == open_ch and match_close(p, 0, open_ch, close_ch) == len(p) - 1:
                return p[1:-1], s.rindex(close_ch, a2, b) + 1
        return None
    return None


MARKUP = " \t\n\r*_`"                                    # stripped around the last paragraph


def paren_paragraph(s):
    """near_miss, dparen: the last non-empty paragraph is entirely one pair of single parentheses -> its content."""
    return enclosed_paragraph(s, "(", ")")


def bracket_paragraph(s):
    """near_miss, answer_is_sq: the last non-empty paragraph is entirely one bare [...] -> its content."""
    return enclosed_paragraph(s, "[", "]")


NEAR_MISS = {"bold": [("bold_label", bold_label)], "dparen": [("paren_paragraph", paren_paragraph)],
             "answer_is_sq": [("bracket_paragraph", bracket_paragraph)]}
PLACEHOLDERS = {"x", "answer", "your answer here", "final answer"}


def is_placeholder(answer):
    rest = re.sub(r"^(final\s+answer|answer)\s*:", "", answer.strip(), count=1, flags=re.I)
    return rest.strip().lower() in PLACEHOLDERS


def _span(m):
    """(text, end) -> (stripped text, end), or (None, None) when there is no match or it is empty."""
    return (m[0].strip(), m[1]) if m is not None and m[0].strip() else (None, None)


def extract(fmt, s, dparen_final=False, placeholders=False, near_miss=False, answer_is_any_case=False,
            bold_at_end=False):
    """-> dict(answer, format_ok, matched_format, end, rule). A requested format outside FORMATS (e.g. "none") is not
    searched: only the fallback can match, with format_ok = False (export addition; every kept row has a known
    format). The keyword switches: see the module docstring."""
    e = _extract(fmt, s, dparen_final, near_miss, answer_is_any_case, bold_at_end)
    if placeholders and e["answer"] is not None and is_placeholder(e["answer"]):
        return {**e, "answer": None, "format_ok": False, "rule": "placeholder"}
    return e


def _extract(fmt, s, dparen_final, near_miss, answer_is_any_case, bold_at_end):
    rule = "requested"
    if fmt in FORMATS:
        if answer_is_any_case and fmt == "answer_is_sq":
            ans, end = _span(last_bracket(s, *BRACKET_PREFIX[fmt], flags=re.I))
        elif near_miss and fmt == "bold":
            ans, end = _span(last_bold(s, from_end=True))
            if ans is not None and last_bold(s) is None:
                rule = "bold_from_end"                             # an odd number of "**"
        else:
            ans, end = find(fmt, s)
        if ans is not None and bold_at_end and fmt == "bold" and not re.fullmatch(BOLD_TRAILING, s[end:]):
            ans = None                                             # text after the last bold span: not the answer
        if ans is not None and near_miss and fmt == "bold" and ans.endswith(":"):
            ans = None                                             # a label: bold_label below takes what follows
        if ans is None and dparen_final and fmt == "dparen":
            ans, end = _span(last_dparen_final(s))
            if ans is not None:
                return {"answer": ans, "format_ok": True, "matched_format": fmt, "end": end, "rule": "dparen_final"}
        if ans is not None:
            return {"answer": ans, "format_ok": True, "matched_format": fmt, "end": end, "rule": rule}
    hits = [h for h in ((f, *find(f, s), "fallback") for f in FALLBACK if f != fmt) if h[1] is not None]
    if not hits and near_miss:                                     # near misses only when no fallback matches
        hits = [h for h in ((name, *_span(fn(s)), name) for name, fn in NEAR_MISS.get(fmt, [])) if h[1] is not None]
    if hits:
        f, ans, end, rule = max(hits, key=lambda h: h[2])
        return {"answer": ans, "format_ok": False, "matched_format": f, "end": end, "rule": rule}
    return {"answer": None, "format_ok": False, "matched_format": None, "end": None, "rule": None}
