"""Extractor regression on saved smoke rollouts: a fixed sample (tests/data/smoke_extract.jsonl.gz) of the two smoke
runs 20261203-093556 (extractor switches all off) and 20261203-114401 (switches on), run through the extractor with the
switches of configs/single_step/so_openq_points.yaml and so_openq_points_smoke.yaml.

  reward > 0   32 rollouts that had a reward above 0: the extracted answer and format_ok must be the stored ones
               (every format and both runs; every dparen fallback rollout, where the near-miss precedence matters)
  named cases  the extractor fixes of 2026-12-03, with the expected answer and rule. bold_at_end is false in the
               configs (3:5141:4 of the second run, reward 1.0, would lose its answer): tested here switched on

The full replay (every rollout of both runs) was run once when the fixes were made; this sample keeps it in the tests.

    python -m unittest -v checks.tests.so_openq_reward.test_smoke_extract      (from the repo root)
"""
import dataclasses
import gzip
import json
import unittest
from pathlib import Path

from skyrl_extensions.judge.judges import SoOpenQ
from skyrl_extensions.judge.so_openq_reward.reward import extract_answer

try:
    import yaml
except ImportError:                       # pragma: no cover
    yaml = None

HERE = Path(__file__).resolve().parent
CONFIGS = [HERE.parents[2] / "configs/single_step" / n for n in ("so_openq_points.yaml", "so_openq_points_smoke.yaml")]


def load():
    with gzip.open(HERE / "data/smoke_extract.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def config_settings(path):
    """The config's extractor switches (judge.reward) as RewardSettings."""
    reward = yaml.safe_load(path.read_text())["judge"]["reward"]
    return SoOpenQ.parse_reward({k: v for k, v in reward.items() if k in SoOpenQ.EXTRACT_KEYS})[0]


@unittest.skipIf(yaml is None, "needs pyyaml")
class SmokeExtract(unittest.TestCase):
    def test_configs(self):
        for path in CONFIGS:
            s = config_settings(path)
            self.assertEqual((s.near_miss_fallbacks, s.bold_at_end), (True, False), path.name)

    def test_sample(self):
        rows = load()
        self.assertEqual(len(rows), 38)
        self.assertEqual(sum(r["why"].startswith("reward > 0") for r in rows), 32)
        for path in CONFIGS:
            s = config_settings(path)
            for r in rows:
                with self.subTest(config=path.name, id=r["id"], why=r["why"]):
                    e = extract_answer(r["answer_format"], r["response"], s)
                    self.assertEqual((e["answer"], e["format_ok"], e["rule"]),
                                     (r["expect"]["answer"], r["expect"]["format_ok"], r["expect"]["rule"]))
                    if r["why"].startswith("reward > 0"):
                        self.assertGreater(r["stored"]["reward"], 0)
                        self.assertEqual((e["answer"], e["format_ok"]), (r["stored"]["answer"], r["stored"]["format_ok"]))

    def test_named(self):
        rows = {r["id"][9:15] + ":" + r["id"].split(":", 1)[1]: r for r in load()}     # "093556:4:3286:3"
        want = {"093556:4:3286:3": ("\\Delta m = \\frac{E}{c^2}", "fallback"),
                "093556:3:3394:4": ("\\Delta E_{\\pm} = \\pm\\,\\frac{V_{G}}{E^{0}}", "fallback"),
                "114401:3:1213:6": ("Logarithmic", "bold_from_end"),
                "114401:1:2306:7": ("and", "requested"),
                "114401:1:3515:0": ("S", "requested")}
        for k, v in want.items():
            with self.subTest(k):
                self.assertEqual((rows[k]["expect"]["answer"], rows[k]["expect"]["rule"]), v)
        on = dataclasses.replace(config_settings(CONFIGS[0]), bold_at_end=True)
        for k in ("114401:1:2306:7", "114401:1:3515:0", "114401:3:5141:4"):     # bold_at_end on: no answer
            with self.subTest(k, bold_at_end=True):
                e = extract_answer(rows[k]["answer_format"], rows[k]["response"], on)
                self.assertEqual((e["answer"], e["rule"]), (None, None))
        e = rows["114401:2:4630:7"]["expect"]
        self.assertEqual(e["rule"], "paren_paragraph")
        self.assertTrue(e["answer"].startswith("Local gauge symmetry in QED ensures"))


if __name__ == "__main__":
    unittest.main()
