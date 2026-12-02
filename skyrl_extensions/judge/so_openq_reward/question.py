"""The question the judges see: the row's last user message without its instruction paragraphs (format
instruction, "Solve the following problem step by step.", ...), as the Step 1 split.

An instruction paragraph is a paragraph used by >= 17 rows of the dataset (Step 1 rule). The set found on
data/so_openq.step2v4.all.jsonl is stored in instruction_templates.json; build_templates() recomputes it for
another dataset. A row that carries "question" is used as is.
"""
import collections
import json
import re
from pathlib import Path

TEMPLATE_MIN_COUNT = 17
_TEMPLATES = None


def paragraphs(s):
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", s) if p.strip()]


def split_prompt(text, templates):
    """-> (instruction paragraphs, question text)."""
    ps = paragraphs(text)
    return [p for p in ps if p in templates], "\n\n".join(p for p in ps if p not in templates)


def last_user_message(row):
    p = row["prompt"]
    if isinstance(p, str):
        return p
    return next(m["content"] for m in reversed(p) if m.get("role") == "user")


def build_templates(rows):
    freq = collections.Counter(p for r in rows for p in set(paragraphs(last_user_message(r))))
    return {p for p, n in freq.items() if n >= TEMPLATE_MIN_COUNT}


def templates():
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = set(json.loads((Path(__file__).parent / "instruction_templates.json").read_text("utf-8")))
    return _TEMPLATES


def question_of(row):
    if row.get("question"):
        return row["question"]
    return split_prompt(last_user_message(row), templates())[1]
