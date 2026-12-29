"""Offline regressions for the single-image API and the released question sets."""
import csv
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from fetusagents import cli
from fetusagents.coordinator import Coordinator
from fetusagents.specific import TASK_SPECS, VQASample, load_vqa_dataset
from fetusagents.specific import tools_for_sample
from fetusagents.vqa_inputs import ga_pixel_size
from fetusagents.workflows.specific_vqa import run_single


DATA = Path(__file__).resolve().parents[1] / "FetUS-VQA"
FIGURE_GA = (
    "The pixel size of this fetal ultrasound image is 0.1192 mm/pixel. "
    "Based on the image, which range contains the estimated gestational age? "
    "(A) 20–26 completed weeks (20 ≤ GA < 27) "
    "(B) 27–32 completed weeks (27 ≤ GA < 33) (C) 33–38 weeks (33 ≤ GA < 39)"
)


@contextmanager
def offline_models(predict, response="Final answer: A"):
    """Keep real workflow and tool adapters, replacing inference and retrieval."""
    agents = dict.fromkeys(["analyst", "checker", "report_generator"] +
                           [f"voter_{i}" for i in range(1, 6)])
    with (tempfile.TemporaryDirectory() as tmp,
          patch("fetusagents.specific.build_model_client"),
          patch("fetusagents.specific.build_agents", return_value=agents),
          patch("fetusagents.specific.pipeline.run_text_agent", return_value=response),
          patch("fetusagents.specific.knowledge._try_get_rag", return_value=None),
          patch("fetusagents.core.tool_runners.run_tool_subprocess", side_effect=predict)):
        image = Path(tmp) / "scan,1.png"
        Image.new("RGB", (8, 8)).save(image)
        yield image


class SingleVQATests(unittest.TestCase):
    def test_brain_defaults_match_dataset_and_parser(self):
        result = run_single(image_path="scan.png", question="Which brain subplane?",
                            task_name="brain_subplane", dry_run=True)
        expected = {"A": "Trans-cerebellum", "B": "Trans-thalamic", "C": "Trans-ventricular"}
        self.assertEqual(result.options, expected)
        self.assertEqual(result.final_option_text, expected["A"])
        spec = TASK_SPECS["brain_subplane"]
        self.assertEqual(spec.option_to_text, expected)
        for letter, name in expected.items():
            self.assertEqual(spec.answer_parser(name), letter)
        for row in json.loads((DATA / "vqa_brain_subplane_multi.json").read_text()):
            self.assertEqual(row["options"], [f"({k}) {v}" for k, v in expected.items()])

    def test_brain_labels_agree_across_tools_votes_and_final_answer(self):
        def predict(**kwargs):
            return {"ok": True, "stdout": "scan,1.png: Trans-thalamic", "stderr": ""}

        reordered = "(A) Trans-thalamic, (B) Trans-cerebellar, (C) Trans-ventricular."
        for options, letter, response in (("", "B", "Trans-thalamic"),
                                          (reordered, "A", "Trans-thalamic"),
                                          (reordered, "A", "Final answer: A")):
            with self.subTest(options=options, response=response), offline_models(predict, response) as image:
                result = run_single(image_path=str(image), question=f"Which brain subplane? {options}",
                                    task_name="brain_subplane")
                self.assertEqual(result.final_answer, letter)
                self.assertEqual(result.final_option_text, "Trans-thalamic")
                self.assertEqual(result.tool_outputs["tool_answer_letter"], letter)
                self.assertEqual(result.tool_outputs["tool_answer_text"], "Trans-thalamic")
                self.assertEqual([v["answer_letter"] for v in result.voters], [letter] * 5)
                self.assertEqual([v["answer_text"] for v in result.voters], ["Trans-thalamic"] * 5)

    def test_released_ga_routing_and_batch_spacing(self):
        coordinator = Coordinator()
        for filename, task in (("vqa_GA_multi.json", "ga_range_multi"),
                               ("vqa_GA_binary.json", "ga_trimester_binary")):
            path = DATA / filename
            rows = json.loads(path.read_text())
            samples = load_vqa_dataset(str(path), "", task)
            self.assertEqual(len(samples), 511)
            for row, sample in zip(rows, samples):
                self.assertEqual(sample.pixel_size, row["pixel_size"])
                prompt = f"Pixel size: {sample.pixel_size}. {sample.question} " + " ".join(sample.options)
                decision = coordinator.route(prompt, routing_strategy="rules")
                self.assertEqual(decision.task_type.value, task)
                self.assertEqual(list(decision.parsed_options.values()), [s[4:] for s in sample.options])
                if task == "ga_range_multi":
                    spec = TASK_SPECS[task]
                    self.assertEqual(spec.option_to_text, decision.parsed_options)
                    self.assertEqual(spec.answer_parser(spec.option_to_text[sample.answer]), sample.answer)

    def test_pixel_size_validation(self):
        self.assertEqual(ga_pixel_size("Pixel size: 0.1192 (A) 20–26 weeks", None), 0.1192)
        self.assertEqual(ga_pixel_size("Pixel spacing = 0.15 mm/px.", 0.15), 0.15)
        for value in (None, 0, -1, True, "NaN", "inf", "unknown"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "pixel_size"):
                run_single(image_path="scan.png", task_name="ga_range_multi",
                           question="20–26 weeks? HC 128.2 mm", metadata={"pixel_size": value})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            run_single(image_path="scan.png", question=FIGURE_GA, task_name="ga_range_multi",
                       metadata={"pixel_size": 0.15}, dry_run=True)

    def test_ga_binary_and_brain_binary_keep_yes_no_labels(self):
        for filename, task in (("vqa_brain_subplane_binary.json", "brain_subplane_binary"),
                               ("vqa_GA_binary.json", "ga_trimester_binary")):
            rows = json.loads((DATA / filename).read_text())
            for row in rows:
                query = row["question"] + " " + " ".join(row["options"])
                result = Coordinator().route(query, routing_strategy="rules")
                self.assertEqual(result.task_type.value, task)
                self.assertTrue(result.parsed_options["A"].startswith("Yes"))
                self.assertTrue(result.parsed_options["B"].startswith("No"))

    def test_batch_ga_cannot_silently_default_to_015(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ga.json"
            path.write_text(json.dumps([{"image_id": "missing.png", "question": "Which GA range?",
                                         "answer": "A"}]))
            with self.assertRaisesRegex(ValueError, "missing.png.*pixel_size"):
                load_vqa_dataset(str(path), tmp, "ga_range_multi")

    def test_ga_range_boundaries_and_legacy_trimester(self):
        sample = VQASample("scan.png", "Which GA range?", [], "", "", "ga_range_multi", 0.1192)
        cases = [(None, None), (19.99, None), (20, "A"), (26.99, "A"), (27, "B"),
                 (32.99, "B"), (33, "C"), (38.99, "C"), (39, None)]
        for weeks, expected in cases:
            with self.subTest(weeks=weeks), patch.object(
                tools_for_sample, "_ga_estimate", return_value={"recommended_total_weeks": weeks}
            ):
                decision = TASK_SPECS["ga_range_multi"].expert.run(sample)
                self.assertEqual(decision.tool_answer_letter, expected)
                self.assertNotIn("predicted_trimester", decision.tool_detail)
                if weeks == 20:
                    legacy = TASK_SPECS["ga_trimester_multi"].expert.run(sample)
                    self.assertEqual(legacy.tool_answer_letter, "B")

    def test_cli_spacing_reaches_each_tool_csv(self):
        # Keep the real CLI, sample, pipeline, case directory and tool wrappers.
        # Only model calls and retrieval are offline.
        seen = []

        def predict(*, args, log_prefix, **kwargs):
            path = Path(args[args.index("--pixel_csv") + 1])
            with path.open(newline="", encoding="utf-8") as f:
                row, = csv.DictReader(f)
            seen.append((log_prefix, row["filename"], float(row["pixel size(mm)"])))
            output = ("[scan,1.png] Predicted GA ≈ 21 weeks + 2 days (21.2857 weeks)"
                      if log_prefix == "GA-FetalCLIP" else "scan,1.png: 21.3")
            return {"ok": True, "stdout": output, "stderr": ""}

        with offline_models(predict) as image:
            for task, query, flags, spacing, letter in (
                ("ga_range_multi", FIGURE_GA, [], 0.1192, "A"),
                ("ga_range_multi", "Which gestational-age range?", ["--pixel_size", "0.125"], 0.125, "A"),
                ("ga_trimester_multi", "Which trimester?", ["--pixel-size", "0.121"], 0.121, "B"),
                ("ga_trimester_binary", "Is this the third trimester?", ["--pixel_size", "0.2216"], 0.2216, "B"),
            ):
                seen.clear()
                argv = ["--router", "rules", "--input", str(image), "--query", query, *flags]
                if flags and task != "ga_range_multi":
                    argv.extend(["--task_name", task])
                result = cli._dispatch(cli.build_arg_parser().parse_args(argv))
                self.assertEqual(result.task_type.value, task)
                self.assertEqual(seen, [(name, image.name, spacing) for name in
                                        ("GA-RadImageNet", "GA-FetalCLIP", "GA-ConvNeXt")])
                self.assertEqual(result.tool_outputs["tool_answer_letter"], letter)
                self.assertEqual(result.tool_outputs["tool_detail"]["pixel_size_mm"], spacing)
