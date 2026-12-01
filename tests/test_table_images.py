import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from rsi_ocr.capture import Recorder, capture_plan, record_table_images, restore_page
from rsi_ocr.ce import assess_ce
from rsi_ocr.config import load_config
from rsi_ocr.mining import candidate, mine
from rsi_ocr.review_app import Decision, create_app
from rsi_ocr.service import Service, image_data
from rsi_ocr.store import digest, read_rows, write_rows
from rsi_ocr.table_images import figure_bytes, save_figure


class TableImageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.capture = self.root / "capture"
        self.crops = self.capture / "crops"
        self.config = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
        self.config["mining"].update(judge=None, teachers=["oxr"], audit_rate=1)
        self.target = self.config["models"]["paddle"]
        self.figures = {
            token: {"source": f"imgs/{color}.jpg", "sha256": save_figure(self.crops, Image.new("RGB", (8, 6), color))}
            for token, color in (("[F2]", "red"), ("[F7]", "blue"))
        }
        self.crop_key = save_figure(self.crops, Image.new("RGB", (80, 60), "white"))
        self.crop = self.crops / (self.crop_key + ".png")
        self.page = {"doc_id": "sheet", "page_id": "1", "image": str(self.crop)}
        self.row = {
            **self.page, "image": "crops/" + self.crop.name, "region_id": "0", "task": "table",
            "image_sha256": self.crop_key, "split": "mine", "table_images": self.figures,
            "target": {"format": "otsl", "status": "ok", "raw": "<fcel>A[F2]<lcel><nl><fcel>[F7]<ecel><nl>"},
        }

    def test_capture_binds_identical_requests_by_region(self):
        crops = [bytearray(b"same"), bytearray(b"same")]
        predictor = SimpleNamespace(_doc_vlm_genai_build_request_specs=lambda _, items: [(None, {}) for _ in items])
        entries = [(0, i, crop, "Table Recognition:", (), {"[F0]": asset["source"]})
                   for i, (crop, asset) in enumerate(zip(crops, self.figures.values(), strict=True))]
        inner = SimpleNamespace(vl_rec_model=predictor,
                                _paddleocr_vl_collect_page_vlm_entries_core=lambda *args: (entries, False, set()))
        rec = Recorder(self.target, self.capture)
        rec.page = self.page
        pictures = []
        for item in self.figures.values():
            with Image.open(self.crops / (item["sha256"] + ".png")) as pic:
                pictures.append({"path": item["source"], "img": pic.copy()})
        payload = {"model": "test", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Table Recognition:"},
            {"type": "image_url", "image_url": {"url": image_data(self.crop.read_bytes())}},
        ]}]}
        with record_table_images(inner, rec, original_geometry=True):
            inner._paddleocr_vl_collect_page_vlm_entries_core(
                0, [{"box": [0, 0, 80, 60]}, {"box": [0, 60, 80, 120]}], pictures, {})
            items = [{"image": crop} for crop in reversed(crops)]
            for _, opts in predictor._doc_vlm_genai_build_request_specs(None, items):
                rec.reserve(payload, opts["extra_headers"]["X-GlyphStack-Table"])
        self.assertEqual(rec.rows[0]["bbox"], [0, 60, 80, 120])
        self.assertEqual([r["table_images"]["[F0]"] for r in rec.rows], list(reversed(self.figures.values())))
        self.assertEqual(rec.rows[0]["image_sha256"], rec.rows[1]["image_sha256"])
        self.assertFalse(rec.table_regions)

    def test_restore_revalidates_files_and_recapture_repairs_corruption(self):
        pages = self.root / "pages.jsonl"
        write_rows(pages, [self.page])
        shard = capture_plan(self.config, pages, self.capture)[0].shard
        write_rows(shard, [self.row])
        dest = self.root / "other" / "capture_cache" / shard.name
        self.assertTrue(restore_page(shard, dest, self.crop))
        key = self.figures["[F2]"]["sha256"]
        self.assertEqual(figure_bytes(self.root / "other/crops", key), figure_bytes(self.crops, key))
        (self.crops / (key + ".png")).write_bytes(b"broken")
        self.assertFalse(capture_plan(self.config, pages, self.capture)[0].cached)
        self.assertFalse(restore_page(shard, dest, self.crop))
        self.assertEqual(save_figure(self.crops, Image.new("RGB", (8, 6), "red")), key)
        self.assertTrue(capture_plan(self.config, pages, self.capture)[0].cached)

    def test_selection_view_and_final_export_follow_each_models_cells(self):
        production = self.root / "production"
        manifest = self.capture / "regions.jsonl"
        write_rows(manifest, [self.row])
        html = '<table><tr><td colspan="2"><img src="imgs/blue.jpg"> B</td></tr><tr><td></td><td>[F2]</td></tr></table>'
        teacher = {"raw": html, "status": "ok", "format": "html"}
        with patch.object(Service, "read", return_value=teacher):
            mine(self.config, manifest, production)
        evidence, = read_rows(production / "evidence.jsonl")
        self.assertEqual(evidence["models"]["oxr"]["raw"], html)
        self.assertIn("[F7] B", evidence["models"]["oxr"]["label"])
        row, = read_rows(production / "selected.jsonl")
        self.assertEqual(row["model_alias"], "paddle")
        self.assertIn('colspan="2">A<img', row["rendered_html"])
        training, = read_rows(production / "training" / "sft_train.jsonl")
        self.assertEqual(training["text_info"][1]["text"], self.row["target"]["raw"])
        grpo, = read_rows(production / "training" / "grpo_train.jsonl")
        self.assertEqual(grpo["solution"], evidence["models"]["paddle"]["label"])
        manifest_entry, = read_rows(production / "training" / "training_manifest.jsonl")
        self.assertEqual(manifest_entry["table_images"], self.figures)
        endpoints = {route.name: route.endpoint for route in create_app(production=production).routes
                     if hasattr(route, "endpoint")}
        case = ("production", evidence["case_id"])
        for token, asset in self.figures.items():
            response = endpoints["case_figure"](*case, token)
            self.assertEqual(response.media_type, "image/png")
            self.assertEqual(digest(response.body), asset["sha256"])
        with self.assertRaises(HTTPException) as missing:
            endpoints["case_figure"](*case, "[F99]")
        self.assertEqual(missing.exception.status_code, 404)
        endpoints["record_decision"](*case, Decision(status="approved", model_alias="oxr"))
        with patch("rsi_ocr.review_app.StreamingResponse", side_effect=lambda records, **kwargs: list(records)):
            final, = map(json.loads, endpoints["export_selected"]("production", final=True))
        blue = base64.b64encode(figure_bytes(self.crops, self.figures["[F7]"]["sha256"])).decode()
        self.assertIn(f'colspan="2"><img src="data:image/png;base64,{blue}" alt="[F7]"> B', final["rendered_html"])
        self.assertEqual(final["label"], evidence["models"]["oxr"]["label"])

    def test_missing_or_duplicate_tokens_require_choice(self):
        self.row["target"]["raw"] = "<fcel>[F7][F7]<nl>"
        manifest = self.capture / "regions.jsonl"
        write_rows(manifest, [self.row])
        with patch.object(Service, "read", return_value={"raw": "<table><tr><td>[F2]</td></tr></table>",
                                                        "status": "ok", "format": "html"}):
            mine(self.config, manifest, self.root / "production")
        row, = read_rows(self.root / "production/evidence.jsonl")
        self.assertEqual(set(row["models"]["paddle"]["image_token_errors"]), set(self.figures))
        self.assertEqual(row["selection"]["reasons"], ["table_image_incomplete"])
        self.assertEqual(row["selection"]["status"], "needs_choice")
        self.assertEqual(row["proposals"], [])
        ce = assess_ce(row, self.config["mining"])
        self.assertIn("table_image_incomplete", ce["reasons"])
        self.assertIsNone(ce["ce"]["model_alias"])
        raw = '<table><tr><td><img src="https://example.invalid/x.png"></td></tr></table>'
        self.assertEqual(candidate({"raw": raw, "format": "html", "status": "ok"}, "table", self.figures)["status"],
                         "format_invalid")
