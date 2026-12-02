"""n and the bins.

Issue merging: valid major issues are located in the text (evidence.locate); issues whose evidence spans overlap are
merged and counted once (answer_points scripts/chunks_window.py, window_n).
n, per chunk (window off, default): the largest number of merged major issues in one chunk.
n, window of W chars: the largest number of merged major issues whose evidence starts inside any window of W
characters of the whole response (chunks joined in order; windows may cross chunk boundaries).
"""
from .evidence import alnum_map, locate


def merge(spans):
    """Overlapping (start, end) spans merged -> sorted [start, end] clusters."""
    merged = []
    for s, e in sorted(spans):
        if merged and s < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def window_count(spans, window):
    """Largest number of merged clusters whose start lies in a window of `window` chars (None: no limit)."""
    starts = [s for s, _ in merge(spans)]
    if window is None:
        return len(starts)
    return max((sum(st <= x < st + window for x in starts) for st in starts), default=0)


def major_spans(chunk, issues, major_kinds):
    amap = alnum_map(chunk)
    return [locate(x["evidence"], chunk, amap) for x in issues if x["kind"] in major_kinds]


def compute_n(chunks, valid_per_chunk, major_kinds, window=None):
    """chunks: chunk texts; valid_per_chunk: valid issues of each chunk. -> (n, n of each chunk)."""
    per_chunk = [window_count(major_spans(c, v, major_kinds), None) for c, v in zip(chunks, valid_per_chunk)]
    if window is None:
        return max(per_chunk, default=0), per_chunk
    spans, off = [], 0
    for c, v in zip(chunks, valid_per_chunk):
        spans += [(off + s, off + e) for s, e in major_spans(c, v, major_kinds)]
        off += len(c)
    return window_count(spans, window), per_chunk


def bin_of(n, bins):
    """-> (label, value) of the bin that holds n."""
    for lo, hi, value in bins:
        if n >= lo and (hi is None or n <= hi):
            return (f"{lo}+" if hi is None else str(lo) if hi == lo else f"{lo}-{hi}"), value
    raise ValueError(f"n = {n} is in no bin")
