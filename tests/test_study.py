"""Check the study contrasts against unrounded records."""

import hashlib
import unittest

from inference.generate import CONFIG
from interventions import score as patching
from jlens import analyze
from reproduce import verify
from reservoir import score


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flow, cls.windows = score.analyze(score.ROOT / "results/flow.csv")
        cls.lens, cls.profiles = analyze.analyze()

    def test_snapshot(self):
        verify()
        self.assertEqual(
            {r["case"] for r in score.records("results/proposals.csv")}, set("ABCX")
        )
        roster = score.records("inference/prompts.csv")
        self.assertCountEqual(
            [(r["task"], r["case"]) for r in roster],
            [("edit", c) for c in "ABCX"] + [("spatial", c) for c in "BC"],
        )
        self.assertEqual(len(CONFIG["pairs"]), 10)

    def test_proposal_text(self):
        for r in score.records("results/proposals.csv"):
            answer = r["answer"].replace(" | ", "\n").encode()
            self.assertEqual(hashlib.sha256(answer).hexdigest(), r["answer_sha256"])

    def test_locations(self):
        self.assertEqual(len(self.windows), 198)
        self.assertEqual(self.flow["ranks"], {"B": [5, 7], "C": [7, 7]})
        group = self.flow["dual_improvement"]
        self.assertEqual(group["B"], group["C"])
        self.assertEqual(len(group["B"]), 10)
        self.assertIn((4, 5), group["B"])

    def test_spatial(self):
        self.assertCountEqual(self.flow["choices"], ["B", "C"])
        for key, row in [("B", 5), ("C", 6)]:
            choice = self.flow["choices"][key]
            self.assertEqual(choice["oracle"], row)
            self.assertEqual(choice["answer"], row)
            self.assertEqual(choice["status"], "natural_end")
        self.assertEqual(self.flow["wc_day200"]["slide_B_04_6"], 3.133818)

    def test_spatial_prompts(self):
        base = score.ROOT / "experiments/02_spatial_counterfactual"
        self.assertCountEqual([p.stem for p in base.glob("*.in")], ["B", "C"])
        runs = score.load_runs(score.ROOT / "results/flow.csv")
        self.assertEqual(len(score.records("results/choices.csv")), 2)
        for key, choice in self.flow["choices"].items():
            s = (base / f"{key}.in").read_text(encoding="utf8")
            first, second = choice["candidate_rows"]
            self.assertIn(
                f"First edit: row {first}, columns 4-6. Second edit: row {second}, columns 4-6.",
                s,
            )
            self.assertIn("by 1.8", s)
            self.assertNotIn("pressure", s.lower())
            self.assertNotIn("bhp", s.lower())
            for run, heading in [
                ("initial", "Unedited WC (%)"),
                (f"target_{key}", "Target WC (%) on the same eight days"),
            ]:
                values = [
                    f"{score.wc(v):.3f}"
                    for t, v in sorted(runs[run].items())
                    if t >= 20
                ]
                self.assertIn(heading + ": " + ", ".join(values), s)

    def test_cross(self):
        m = self.flow["matrix_wc_pp_bhp_bar"]
        self.assertEqual(m["C"]["B"], [12.667837, 10.01396])
        for target, other, i in [
            ("B", "X", 0),
            ("X", "B", 0),
            ("X", "C", 1),
            ("C", "X", 1),
        ]:
            self.assertLess(m[target][target][i], m[target]["initial"][i])
            self.assertLess(m[target]["initial"][i], m[target][other][i])
        self.assertEqual(self.flow["X_isolated"]["100"], [3.14651, 2.437444])
        self.assertEqual(self.flow["X_isolated"]["010"], [9.397215, 1.444524])

    def test_static_and_target(self):
        for pair in self.lens["spatial_contrasts"].values():
            (b, d), (c, e) = pair["B"], pair["C"]
            self.assertTrue(b > 0 and c > 0 and d > 0 and e < 0)
        m = self.lens["mentions"]
        self.assertAlmostEqual(m["B/target"][2], 66.96, places=2)
        self.assertAlmostEqual(m["C/target"][2], 28.43, places=2)
        self.assertNotIn("C/row4", m)
        self.assertEqual(
            {p["case"] for p in self.profiles if p["task"] == "spatial"}, {"B", "C"}
        )
        self.assertEqual([m[key + "/target"][0] for key in "BC"], [107, 130])
        self.assertEqual([m[key + "/row5"][0] for key in "BC"], [153, 66])
        self.assertEqual([m[key + "/row6"][0] for key in "BC"], [86, 60])
        self.assertEqual(len(score.records("results/selected_positions.csv")), 22)

    def test_observations(self):
        m = self.lens["mentions"]
        self.assertEqual([m[k + "/I1"][0] for k in "BXC"], [58, 114, 248])
        self.assertEqual([m[k + "/water_cut"][0] for k in "BXC"], [5, 38, 37])
        self.assertEqual(self.lens["aligned_by_layer"][29:], [7] * 11)

    def test_intervention(self):
        results = patching.analyze()
        self.assertEqual(results["full"], {"n": 16, "reversals": 7, "exact": 4})
        self.assertEqual(results["random"]["n"], 48)
        self.assertEqual(results["random"]["reversals"], 0)
        self.assertEqual(results["visible"]["reversals"], 3)
        self.assertEqual(results["physics"]["reversals"], 0)


if __name__ == "__main__":
    unittest.main()
