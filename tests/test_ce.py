import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rsi_ocr.ce import assess_ce, replay_ce
from rsi_ocr.config import load_config
from rsi_ocr.mining import mine, stored_selection
from rsi_ocr.store import read_rows, write_rows


class CEScreeningTests(TestCase):
    def setUp(self):
        self.config = load_config("configs/default.yaml")
        self.policy = self.config["mining"]
        self.row = {"task": "text", "target_alias": "paddle", "models": {
            "paddle": self.candidate("Invoice total: $120", "ernie", 0.70),
            "oxr": self.candidate("Invoice total: $150", "oxr", 0.98),
            "ovis": self.candidate("Invoice total: $150", "qwen3.5", 0.98),
        }}

    @staticmethod
    def candidate(label, family, score):
        return {"status": "ok", "label": label, "family": family,
                "judge": {"status": "scored", "prob_yes": score}}

    def test_paddle_participates_in_ce_but_does_not_supply_a_label_vote(self):
        result = assess_ce(self.row, self.policy)
        ce = result["ce"]
        self.assertEqual(ce["status"], "accepted")
        self.assertEqual(set(ce["model_ce"]), {"paddle", "oxr", "ovis"})
        self.assertGreater(ce["model_ce"]["paddle"], ce["model_ce"]["oxr"])
        self.assertEqual(set(ce["supporting_aliases"]), {"oxr", "ovis"})

        self.row["models"]["ovis"]["family"] = "oxr"
        result = assess_ce(self.row, self.policy)
        self.assertTrue(result["hard_case"])
        self.assertEqual(result["ce"]["status"], "needs_review")
        self.assertIn("teacher_consensus_missing", result["ce"]["blocked"])

    def test_low_distance_critical_conflict_can_be_resolved_by_a_third_family(self):
        prefix = "Payment details and invoice reference " * 8
        self.row["models"]["oxr"]["label"] = prefix + "150公斤"
        self.row["models"]["ovis"] = self.candidate(prefix + "150千克", "qwen3.5", 0.85)
        ce = assess_ce(self.row, self.policy)["ce"]
        disagreement = next(pair for pair in ce["pairs"] if pair["left"] == "oxr" and pair["right"] == "ovis")
        self.assertLess(disagreement["content"], 0.02)
        self.assertTrue(disagreement["critical_conflict"])
        self.assertEqual(ce["status"], "needs_review")

        self.row["models"]["extra"] = self.candidate(prefix + "150公斤", "third", 0.98)
        ce = assess_ce(self.row, self.policy)["ce"]
        self.assertEqual(ce["status"], "accepted")
        self.assertEqual(set(ce["supporting_aliases"]), {"oxr", "extra"})

    def test_score_failure_and_incomplete_target_never_supply_error_evidence(self):
        self.row["models"]["paddle"]["judge"] = {"status": "render_error", "prob_yes": 0}
        ce = assess_ce(self.row, self.policy)["ce"]
        self.assertEqual(ce["status"], "needs_review")
        self.assertIn("judge_unavailable", ce["blocked"])

        self.row["models"]["paddle"] = {"status": "incomplete"}
        result = assess_ce(self.row, self.policy)
        self.assertFalse(result["hard_case"])
        self.assertEqual(result["ce"]["status"], "operational_error")

    def test_ce_mine_and_offline_replay_keep_production_choice_separate(self):
        self.policy.update(filter_mode="ce", strong_budget=1)
        self.config["models"]["internal_vlm"]["family"] = "third"
        with TemporaryDirectory() as directory, patch("rsi_ocr.mining.Service.read", autospec=True) as reader, \
                patch("rsi_ocr.mining.Service.score", autospec=True) as judge:
            root = Path(directory)
            image = root / "crop.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            manifest = root / "regions.jsonl"
            write_rows(manifest, [{"doc_id": "doc", "page_id": 0, "region_id": "region",
                                  "task": "text", "image": image.name}])
            labels = {"paddleocr-vl": "Invoice total: $120", "ovis-ocr3": "Invoice total: $130",
                      "oxr": "Invoice total: $150", "internal-vlm": "Invoice total: $150"}
            reader.side_effect = lambda service, *_: {
                "status": "ok", "raw": labels[service.config["model"]], "format": "text",
            }
            scores = {"Invoice total: $120": 0.70, "Invoice total: $130": 0.80,
                      "Invoice total: $150": 0.98}
            judge.side_effect = lambda _, task, image, candidates, **kwargs: [
                {"status": "scored", "prob_yes": scores[label]} for label in candidates
            ]
            result = mine(self.config, manifest, root / "ce")
            self.assertEqual(result["hard_gt"], 1)
            self.assertEqual(reader.call_count, 4)
            self.assertEqual(judge.call_count, 1)
            evidence = root / "ce/evidence.jsonl"
            row = next(read_rows(evidence))
            self.assertEqual(row["ce_only_teacher"], "internal_vlm")
            self.assertEqual(stored_selection(row, self.policy)["model_alias"], "oxr")
            record = next(read_rows(root / "ce/hard_gt.jsonl"))
            self.assertEqual(record["label"], "Invoice total: $150")
            replay_ce(evidence, root / "replay", self.policy)
            self.assertEqual(next(read_rows(root / "replay/hard_gt.jsonl")), record)

            self.policy.update(filter_mode="legacy", strong_budget=0)
            result = mine(self.config, manifest, root / "legacy")
            self.assertNotIn("hard_gt", result)
            chosen = json.loads((root / "legacy/selected.jsonl").read_text())
            self.assertEqual(chosen["model_alias"], "oxr")
