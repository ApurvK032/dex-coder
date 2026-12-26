"""Offline checks for the public data, example choice, and reproducible charts."""

import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import plot_robustness as plots
import robustness as study


class RobustnessCharts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controllers, cls.paired = study.load_data()
        cls.rows = [row for group in cls.paired.values() for row in group.values()]

    def test_main_result_and_sensitivity(self):
        self.assertEqual(study.group_means(self.controllers, study.EXAM),
                         {"normal": 81.16, "warned": 69.94, "chaos": 78.32})
        four = study.group_means(self.controllers, study.EXAM[:-1])
        self.assertAlmostEqual(four["warned"] - four["normal"], 2.275)

    def test_warning_by_task_matches_the_raw_episodes(self):
        """The new breakdown, computed from the compact table and again from every scored episode."""
        scores = json.loads((study.DATA / "scores/study.json").read_text(encoding="utf-8"))["scores"]
        expected = {("sort", "normal"): (92.24, 91.20), ("sort", "warned"): (69.16, 82.10),
                    ("stack", "normal"): (70.08, 65.95), ("stack", "warned"): (70.72, 79.60)}
        for fields, column in [(study.EXAM, 0), (study.EXAM[:-1], 1), *(((f,), None) for f in study.EXAM)]:
            means = study.task_means(self.controllers, fields)
            for (task, group), values in expected.items():
                runs = [r for name, r in scores.items() if task in name.split("_") and group in name.split("_")]
                self.assertEqual(len(runs), 10)
                raw = [e["outcome"] == "success" for r in runs for f in fields for e in r[{"soft_elbow": "weak_elbow"}.get(f, f)]["episodes"]]
                self.assertEqual(len(raw), 500 * len(fields))
                self.assertAlmostEqual(means[task, group], 100 * sum(raw) / len(raw))
                if column is not None:
                    self.assertAlmostEqual(means[task, group], values[column])

    def test_selected_case(self):
        self.assertEqual((study.DEMO, study.LAYOUT), ("p29", 320006))
        demo = self.paired[study.DEMO]
        self.assertAlmostEqual(demo[study.LAYOUT]["soft_max_deg"], 12.61)
        self.assertEqual(study.rates(demo.values(), "healthy"), (100, 100, 0))
        self.assertEqual(study.rates(demo.values(), "soft"), (0, 96, 96))
        self.assertEqual(study.rates(demo.values(), "shoulder"), (88, 56, -32))
        selected = sorted(s for s, row in demo.items() if study.full_reversal(row))
        self.assertEqual(len(selected), 16)
        shoulder = study.demo_probes(demo)["shoulder"]
        self.assertEqual(next(s for s in selected if shoulder[s]["really_touching"]), study.LAYOUT)
        self.assertEqual(shoulder[study.LAYOUT]["guess_deg"][0], -8.0)

    def test_first_probe_measurements(self):
        probes = study.demo_probes(self.paired[study.DEMO])
        for key, expected in [("healthy", 50), ("soft", 0), ("shoulder", 46)]:
            self.assertEqual(len(probes[key]), 50)
            self.assertEqual(sum(p["really_touching"] for p in probes[key].values()), expected)
        soft = probes["soft"]
        self.assertAlmostEqual(median(p["hand_height_mm"] for p in soft.values()), 51.15)
        self.assertEqual(soft[study.LAYOUT]["hand_height_mm"], 52.4)
        self.assertEqual({p["guess_deg"][0] for p in soft.values()}, {-12.61})

    def test_earlier_study_audit(self):
        with (study.ROOT / "results/exposure_audit.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({r["run"] for r in rows}), 33)
        self.assertEqual(Counter(r["level"] for r in rows),
                         {"attributes": 19, "practised": 11, "code": 3})
        practised = {r["run"] for r in rows if r["practised"]}
        self.assertEqual(practised, {r["run"] for r in rows if r["level"] == "practised"})
        self.assertIn("stack_opus_3", practised)
        self.assertEqual({run for run in practised if run.startswith("sort_")},
                         {"sort_fable_1", "sort_opus_1", "sort_opus_2", "sort_opus_3",
                          "sort_sonnet_1", "sort_sonnet_3"})
        self.assertTrue(all(r["test_layouts_used"] == "none found" for r in rows))

    def test_full_reversal_requires_healthy_success(self):
        full = [r for r in self.rows if study.full_reversal(r)]
        self.assertEqual((len(full), len({r["controller"] for r in full})), (130, 19))
        for case in [self.paired["p14"][320012], self.paired["p27"][320015]]:
            self.assertFalse(study.full_reversal(case))
            self.assertTrue(study.full_reversal(dict(case, healthy_on=1, healthy_off=1)))
        deltas = study.changes(self.paired)
        self.assertEqual(sum(a > 0 and b < 0 for a, b in deltas.values()), 22)

    def test_paired_counts_and_unrounded_changes(self):
        counts = Counter((r["soft_on"], r["soft_off"]) for r in self.rows)
        self.assertEqual(counts, {(0, 1): 599, (1, 0): 5, (1, 1): 519, (0, 0): 577})
        for key, expected in [("soft", (30.8, 65.8, 34.9)),
                              ("shoulder", (95.1, 70.9, -24.2)),
                              ("healthy", (96.1, 96.2, 0.1))]:
            self.assertEqual(tuple(round(x, 1) for x in study.rates(self.rows, key)), expected)

    def test_generated_charts_and_same_sign_bars(self):
        charts = plots.figures(self.controllers, self.paired)
        for name, root in charts.items():
            svg = plots.render(root)
            ET.fromstring(svg)
            self.assertEqual(svg, (plots.MEDIA / name).read_bytes(), name)
        bars = [b for b in charts["controller-tradeoffs.svg"].findall("rect")
                if b.findtext("title", "").startswith("p38 ")]
        self.assertEqual([b.findtext("title") for b in bars], ["p38 +30 pp", "p38 +4 pp"])
        self.assertLess(float(bars[0].get("x")) + float(bars[0].get("width")),
                        float(bars[1].get("x")))

    def test_invalid_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "controllers.csv").write_bytes((study.DATA / "controllers.csv").read_bytes())
            with (study.DATA / "correction.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            flipped = str(1 - int(rows[0]["shoulder_on"]))
            for message, bad in [
                ("duplicate", rows + [rows[0]]),
                ("missing layout", rows[1:]),
                ("disagrees", [dict(rows[0], shoulder_on=flipped), *rows[1:]]),
                ("invalid soft_off", [dict(rows[0], soft_off="2"), *rows[1:]]),
                ("invalid healthy_max_deg", [dict(rows[0], healthy_max_deg="nan"), *rows[1:]]),
            ]:
                with self.subTest(message=message):
                    with (data / "correction.csv").open("w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(bad)
                    with self.assertRaisesRegex(ValueError, message):
                        study.load_data(data)


if __name__ == "__main__":
    unittest.main()
