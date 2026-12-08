import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/track_a_analysis"))
from check_results import audit
from analyze_cooldown import analyze, factor


class ResultsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folders = []
        fixture = json.loads((ROOT / "tests/fixtures/track_a_pilot_excerpt.json").read_text())
        for name, records in fixture["runs"].items():
            folder = Path(self.tmp.name) / name
            folder.mkdir()
            (folder / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
            self.folders.append(folder)

    def change(self, mutate):
        path = self.folders[0] / "metrics.jsonl"
        records = [json.loads(s) for s in path.read_text().splitlines()]
        mutate(records)
        path.write_text("\n".join(json.dumps(r) for r in records) + "\n")

    def test_real_pilot_and_delta_sign(self):
        report = audit(self.folders, "pilot")
        rows = {r["role"]: r for r in report["runs"]}
        self.assertAlmostEqual(report["resume_gap"], 0.00001533329486846924)
        self.assertAlmostEqual(rows["branch_0.5"]["delta_control_minus_run"], -0.01095292717218399)

    def test_rejects_bad_evidence(self):
        original = (self.folders[0] / "metrics.jsonl").read_bytes()
        cases = {
            "incomplete": lambda r: r.pop(),
            "wrong_tokens": lambda r: r[-1].update(tokens=1),
            "wrong_seed": lambda r: r[0]["args"].update(seed=1338),
            "wrong_data": lambda r: r[0]["schedule"].update(data_fingerprint="different"),
            "wrong_checkpoint": lambda r: (r[0].update(resume="other.pt"), r[0]["args"].update(resume="other.pt")),
            "wrong_scope": lambda r: [v.update(full_vocabulary=False) for v in r if v.get("event") == "validation"],
            "nonfinite": lambda r: [v.update(loss=float("nan")) for v in r if v.get("event") == "validation"],
            "wrong_batch": lambda r: r[0]["args"].update(micro_batch=10),
            "wrong_mix": lambda r: r[0]["schedule"].update(mix_start_steps=1),
            "duplicate_start": lambda r: r.insert(1, copy.deepcopy(r[0])),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name):
                (self.folders[0] / "metrics.jsonl").write_bytes(original)
                self.change(mutate)
                with self.assertRaises(ValueError):
                    audit(self.folders, "pilot")

    def test_pilot_cannot_pass_as_full(self):
        with self.assertRaisesRegex(ValueError, "18310"):
            audit(self.folders, "full")

    def test_full_configuration_and_exact_budget(self):
        for folder in self.folders:
            path = folder / "metrics.jsonl"
            r = [json.loads(s) for s in path.read_text().splitlines()]
            s = r[0]
            s["step"] = 12817 if s["resume"] else 0
            s["total_steps"] = 18310
            for key in ("stage1_tokens", "decay_tokens", "mix_start_tokens", "warmup_tokens"):
                s["args"][key] *= 10
            s["schedule"].update(total_steps=18310, stage1_steps=12817, decay_steps=5493,
                                 tokens_per_step=163840, total_scheduled_tokens=2999910400,
                                 stage1_scheduled_tokens=2099937280, decay_scheduled_tokens=899973120,
                                 mix_start_steps=9155, warmup_steps=62)
            for row in (r[-2], r[-1]):
                row.update(step=18310, tokens=2999910400)
            path.write_text("\n".join(json.dumps(x) for x in r) + "\n")
        report = audit(self.folders, "full")
        self.assertTrue(all(r["tokens"] == 2999910400 for r in report["runs"]))

    def test_mechanism_and_logged_schedules(self):
        result = analyze(self.folders, "pilot", Path(self.tmp.name) / "analysis")
        self.assertGreater(result["logged_optimizer_lr_checks"], 0)
        self.assertGreater(result["timeline"][0]["delta_linear_minus_a0_5"], 0)
        self.assertLess(result["timeline"][1]["delta_linear_minus_a0_5"], 0)
        a = {r["exponent"]: r for r in result["lr_exposure"]}
        self.assertAlmostEqual(a[1.0]["relative_to_linear"], 1)
        self.assertAlmostEqual(a[0.5]["relative_to_linear"], 2 / 3, places=2)

    def test_schedule_mismatch_detected(self):
        self.change(lambda r: next(x for x in r if x.get("event") == "train").update(muon_lr=99))
        with self.assertRaisesRegex(ValueError, "muon_lr"):
            analyze(self.folders, "pilot", Path(self.tmp.name) / "bad")

    def test_schedule_endpoints(self):
        for exponent in (1, .7, .5):
            self.assertEqual(factor(0, 549, exponent), 1)
            self.assertEqual(factor(548, 549, exponent), 0)


if __name__ == "__main__":
    unittest.main()
