import json
import tempfile
import unittest
from pathlib import Path

from fetusagents.specific.parsers import load_vqa_dataset


DATASET = Path(__file__).resolve().parents[1] / "FetUS-VQA" / "vqa_plane_multi.json"


class PlaneMultiTests(unittest.TestCase):
    def test_published_questions_are_strings(self):
        rows = json.loads(DATASET.read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 233)
        samples = load_vqa_dataset(str(DATASET), "", "plane_classification")
        self.assertEqual(len(samples), len(rows))
        for row, sample in zip(rows, samples):
            with self.subTest(image_id=row["image_id"]):
                self.assertIsInstance(row["question"], str)
                self.assertTrue(row["question"].strip())
                self.assertEqual(sample.question, row["question"])
                self.assertEqual(sample.options, row["options"])
                self.assertEqual(sample.answer, row["answer"])

    def test_legacy_stems_use_the_published_option_order(self):
        row = {"image_id": "example", "options": ["(A) Abdomen", "(B) Femur"], "answer": "B"}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.json"
            for key in ("question", "query", "text"):
                with self.subTest(key=key):
                    row["question"] = {key: "Which plane?", "options": {"B": "Femur", "A": "Abdomen"}}
                    path.write_text(json.dumps([row]), encoding="utf-8")
                    sample, = load_vqa_dataset(str(path), "", "plane_classification")
                    self.assertEqual(sample.question, "Which plane? (A) Abdomen, (B) Femur")
                    self.assertEqual(sample.answer, "B")

            row["question"] = {"type": "Multi-choice"}
            path.write_text(json.dumps([row]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "example"):
                load_vqa_dataset(str(path), "", "plane_classification")
