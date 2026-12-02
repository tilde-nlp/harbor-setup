"""Precheck (science_v2 rule, no judge): a 1-10 character pattern repeated back to back over >= 200 characters
-> reward 0 and no judge calls. Measured on the response with trailing special tokens stripped (clean)."""
import functools
import re

STRIP_SUFFIXES = ("<|endoftext|>", "<|assistant|>")


def clean(text):
    """Strip trailing special tokens and whitespace (as science_v2 / the Step 1 extractor)."""
    text = text.rstrip()
    changed = True
    while changed:
        changed = False
        for suf in STRIP_SUFFIXES:
            if text.endswith(suf):
                text = text[: -len(suf)].rstrip()
                changed = True
    return text


@functools.lru_cache(maxsize=None)
def _repeat_re(unit_chars):
    return re.compile(r"(.{1,%d}?)\1{9,}" % unit_chars, re.S)  # a unit and >= 9 more copies of it


def precheck(response, unit_chars=10, min_repeat_chars=200):
    """{"fired", "repeat_chars", "repeat_unit"}: the longest back-to-back repeat in the cleaned response."""
    best = max(_repeat_re(unit_chars).finditer(clean(response)), key=lambda m: len(m.group(0)), default=None)
    n = len(best.group(0)) if best else 0
    return {"fired": n >= min_repeat_chars, "repeat_chars": n, "repeat_unit": best.group(1) if best else ""}
