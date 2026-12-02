"""Evidence check (science_v3c, copied unchanged) and evidence location (for merging overlapping issues).

evidence_found: letters and digits only (NFKC, casefold, everything else dropped) on both sides; the evidence is
split on "..." / "…" and every piece must be found in order; if that fails, it is accepted when >= 80% of the
evidence's word tokens occur in the text.
locate: where in the text the evidence is (answer_points scripts/chunks_window.py, unchanged): the same
letters/digits match; an issue valid only by the 80% fallback is placed at the first occurrence of its longest word.
"""
import re
import unicodedata

TOKEN_SHARE = 0.8


def alnum(s):
    """Letters and digits only: NFKC, casefold, everything else dropped."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def tokens(s):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold())


def evidence_found(evidence, answer):
    """None if the evidence is found in the text, else why not."""
    ans = alnum(answer)
    pieces = [p for p in (alnum(x) for x in re.split(r"\.\.\.|…", evidence)) if p]
    if not pieces:
        return "empty evidence"
    pos = 0
    for p in pieces:
        pos = ans.find(p, pos)
        if pos < 0:
            break
        pos += len(p)
    else:
        return None
    ev, have = tokens(evidence), set(tokens(answer))
    share = sum(t in have for t in ev) / len(ev) if ev else 0.0
    return None if share >= TOKEN_SHARE else f"evidence not found in the answer ({share:.0%} of its tokens)"


def alnum_map(text):
    """(letters/digits-only casefolded string, index in text of each of its chars)."""
    s, idx = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if c.isalnum():
                s.append(c)
                idx.append(i)
    return "".join(s), idx


def locate(evidence, text, amap=None):
    """(start, end) character span of the evidence in text."""
    a, idx = amap or alnum_map(text)
    pieces = [p for p in (alnum(x) for x in re.split(r"\.\.\.|…", evidence)) if p]
    pos, first, last = 0, None, None
    for p in pieces:
        k = a.find(p, pos)
        if k < 0:
            break
        first = k if first is None else first
        last = k + len(p) - 1
        pos = k + len(p)
    else:
        if first is not None:
            return idx[first], idx[last] + 1
    words = sorted(re.findall(r"\w+", unicodedata.normalize("NFKC", evidence).casefold()), key=len, reverse=True)
    for w in words:
        k = a.find(alnum(w))
        if k >= 0:
            return idx[k], idx[k + len(alnum(w)) - 1] + 1
    return 0, 1
