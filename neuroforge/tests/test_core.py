from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path
import shutil
from neuroforge.core import ExperimentError, audit_events, compile_plan, run, stream, validate_cohort

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.inputs = self.root / "inputs"
        shutil.copytree(EXAMPLES, self.inputs)
        self.manifest = self.inputs / "experiment.json"
        self.output = self.root / "outputs"

    def modify(self, fn):
        doc = json.loads(self.manifest.read_text())
        fn(doc)
        self.manifest.write_text(json.dumps(doc))

    def test_known_contrast_interaction(self):
        rows = list(stream(compile_plan(self.manifest)))
        self.assertEqual(rows[2][2]["interaction"], (3.0, 3.0))
        self.assertEqual(rows[0][2]["visual_contribution"], (3.0, 1.0))
        self.assertEqual(len(rows), 4)

    def test_atomic_and_deterministic_bundle(self):
        one = run(self.manifest, self.output)
        other = run(self.manifest, self.root / "other")
        self.assertEqual(one, other)
        self.assertEqual((self.output / "report.json").read_bytes(), (self.root / "other" / "report.json").read_bytes())
        self.assertEqual(one["samples"], 4)
        with self.assertRaises(ExperimentError): run(self.manifest, self.output)

    def test_hash_deduplication_and_cancellation(self):
        self.modify(lambda d: d["conditions"].update(copy={"predictions": "control.csv"}))
        self.modify(lambda d: d["contrasts"].update(cancel={"control": 1, "copy": -1}))
        plan = compile_plan(self.manifest)
        self.assertEqual(len(plan.sources), 4)
        self.assertEqual(list(stream(plan))[0][2]["cancel"], (0.0, 0.0))

    def test_changed_input_changes_plan(self):
        one = compile_plan(self.manifest).plan_id
        p = self.inputs / "control.csv"
        p.write_text(p.read_text().replace("0,1,1", "0,2,1"))
        self.assertNotEqual(one, compile_plan(self.manifest).plan_id)

    def test_unaligned_rejected_without_artifact(self):
        p = self.inputs / "control.csv"
        p.write_text(p.read_text().replace("1,1,1", "1.5,1,1"))
        with self.assertRaisesRegex(ExperimentError, "Unaligned"): run(self.manifest, self.output)
        self.assertFalse(self.output.exists())

    def test_length_mismatch(self):
        p = self.inputs / "control.csv"
        p.write_text(p.read_text().replace("3,1,1\n", ""))
        with self.assertRaisesRegex(ExperimentError, "Unequal"): run(self.manifest, self.output)
        self.assertFalse(self.output.exists())

    def test_invalid_number_and_order(self):
        p = self.inputs / "control.csv"
        p.write_text("time,visual,auditory\n0,nan,1\n")
        with self.assertRaises(ExperimentError): run(self.manifest, self.output)
        p.write_text("time,visual,auditory\n0,1,1\n0,1,1\n")
        with self.assertRaisesRegex(ExperimentError, "strictly increase"): run(self.manifest, self.output)

    def test_roi_order_mismatch(self):
        p = self.inputs / "control.csv"
        p.write_text(p.read_text().replace("visual,auditory", "auditory,visual"))
        with self.assertRaisesRegex(ExperimentError, "ROI columns"): run(self.manifest, self.output)

    def test_audit_detects_word_duplicates_and_overrun(self):
        p = self.inputs / "events.csv"
        p.write_text(p.read_text() + "Word,0.5,0.5,run,example\nWord,7,1,run,ghost\n")
        result = audit_events(p, 4)
        self.assertEqual({x["code"] for x in result["findings"]}, {"duplicate_word", "out_of_bounds"})
        with self.assertRaisesRegex(ExperimentError, "audit failed"): compile_plan(self.manifest)

    def test_weights_and_path_constraints(self):
        self.modify(lambda d: d["contrasts"].update(bad={"control": 1, "audio_only": 1}))
        with self.assertRaisesRegex(ExperimentError, "summing to zero"): compile_plan(self.manifest)
        self.modify(lambda d: d["conditions"]["audio_only"].update(predictions="../outside.csv"))
        with self.assertRaisesRegex(ExperimentError, "outside"): compile_plan(self.manifest)

    def test_mutating_source_after_compile_fails(self):
        plan = compile_plan(self.manifest)
        p = self.inputs / "control.csv"
        p.write_text(p.read_text().replace("0,1,1", "0,2,1"))
        with self.assertRaisesRegex(ExperimentError, "Input changed"): list(stream(plan))

    def test_cohort_averaging_and_constant_regions(self):
        pred = self.root / "pred.csv"; a = self.root / "a.csv"; b = self.root / "b.csv"
        pred.write_text("time,roi,constant\n0,1,3\n1,2,3\n2,3,3\n")
        a.write_text("time,roi,constant\n0,0,1\n1,3,2\n2,2,3\n")
        b.write_text("time,roi,constant\n0,2,1\n1,1,2\n2,4,3\n")
        report = validate_cohort(pred, [a,b])
        self.assertAlmostEqual(report["pearson_against_cohort_mean"]["roi"],1.)
        self.assertIsNone(report["pearson_against_cohort_mean"]["constant"])
        with self.assertRaises(ExperimentError): validate_cohort(pred,[a,a])
        b.write_text(b.read_text().replace("2,4,3","3,4,3"))
        with self.assertRaisesRegex(ExperimentError,"Unaligned"): validate_cohort(pred,[a,b])

    def test_duplicate_json_key(self):
        self.manifest.write_text('{"version":1,"version":1}')
        with self.assertRaisesRegex(ExperimentError, "Duplicate JSON key"): compile_plan(self.manifest)

    def test_malformed_input(self):
        p = self.inputs / "control.csv"
        p.write_text("time,visual,auditory\n0,1\n")
        with self.assertRaisesRegex(ExperimentError, "row length"): run(self.manifest, self.output)

class OptionalBridgeTests(unittest.TestCase):
    def test_export_numeric_npy_without_pickle(self):
        try: import numpy as np
        except ImportError: self.skipTest("NumPy not installed")
        from neuroforge.tribe import export_npy
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); p = root / "preds.npy"; out = root / "roi.csv"
            np.save(p, np.array([[1,3,5],[2,6,9]]))
            (root / "time.csv").write_text("time\n0\n1\n")
            (root / "roi.json").write_text('{"r":[0,1],"s":[2]}')
            result = export_npy(p, root / "time.csv", root / "roi.json", out)
            self.assertEqual(result["rows"], 2)
            with out.open() as h: self.assertEqual(list(csv.reader(h)), [["time","r","s"],["0","2.0","5.0"],["1","4.0","9.0"]])
            (root / "time.csv").write_text("time\n0\n")
            with self.assertRaises(ExperimentError): export_npy(p, root / "time.csv", root / "roi.json", root / "bad.csv")
            self.assertFalse((root / "bad.csv").exists())

    def test_event_ablation_is_nonmutating(self):
        try: import pandas as pd
        except ImportError: self.skipTest("pandas not installed")
        from neuroforge.tribe import ablate_events
        source = pd.DataFrame({"type":["Video","Audio","Word","Text"],"start":[0,0,0.5,0.5]})
        self.assertEqual(ablate_events(source,"audio").type.tolist(),["Video"])
        self.assertEqual(ablate_events(source,"language").type.tolist(),["Video","Audio"])
        self.assertEqual(len(source),4)
        with self.assertRaises(ExperimentError): ablate_events(source.iloc[1:],"audio")

if __name__ == "__main__": unittest.main()
