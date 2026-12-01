import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pypdfium2 as pdfium

from rsi_ocr.config import load_config
from rsi_ocr.importer import render_pages
from rsi_ocr.mining import mine
from rsi_ocr.pdf_tables import verify_table
from rsi_ocr.review_app import Decision, create_app
from rsi_ocr.service import Service
from rsi_ocr.store import digest, read_rows, write_rows


def native_pdf(path):
    # PDF points. The first row has two cells and the second row spans the full width.
    content = (b"1 w 5 5 190 80 re S 5 45 m 195 45 l S 100 45 m 100 85 l S "
               b"BT /F1 12 Tf 20 60 Td (A) Tj 100 0 Td (B) Tj -100 -40 Td (10) Tj ET")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>",
               b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 90] "
               b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream"]
    data = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = len(data)
    data.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        data.extend(b"%010d 00000 n \n" % offset)
    data.extend(b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref)
    path.write_bytes(data)


class PDFTableTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.pdf = self.base / "grid.pdf"
        native_pdf(self.pdf)
        self.crop = self.base / "crop.jpg"
        with pdfium.PdfDocument(self.pdf) as doc:
            page = doc[0]
            bitmap = page.render(scale=2)
            bitmap.to_pil().convert("RGB").save(self.crop)
            bitmap.close()
            page.close()
        self.html = "<table><tr><td>A</td><td>B</td></tr><tr><td>10</td></tr></table>"
        self.row = {"doc_id": "grid", "page_id": 1, "region_id": "1", "task": "table", "split": "mine",
                    "source_pdf": str(self.pdf), "bbox": [0, 0, 400, 180], "pdf_dpi": 144,
                    "image": str(self.crop), "image_sha256": digest(self.crop.read_bytes())}

    def test_pdf_provenance_and_mining_review_export(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/default.yaml")
        config["mining"].update(judge=None, teachers=["oxr"], audit_rate=1)
        pages = render_pages(self.pdf, self.base / "run" / "input", {"extensions": [".pdf"], "recursive": False,
                                                                    "dpi": 144, "output_root": str(self.base / "run")})
        page, = read_rows(pages)
        self.assertEqual((page["source_pdf"], page["pdf_dpi"]), (str(self.pdf), 144))
        manifest = self.base / "regions.jsonl"
        write_rows(manifest, [{**self.row, "target": {"raw": self.html.replace("10", "90"),
                                                      "format": "html", "status": "ok"}}])
        production = self.base / "production"
        with patch.object(Service, "read", return_value={"status": "ok", "format": "html", "raw": self.html}):
            mine(config, manifest, production)
        row, = read_rows(production / "evidence.jsonl")
        checked = row["pdf_verification"]
        self.assertTrue(row["hard_case"])
        self.assertEqual((checked["model_alias"], checked["moved_or_resized"]), ("oxr", 1))
        self.assertIn('<td colspan="2">10</td>', checked["label"])
        self.assertEqual(row["models"]["oxr"]["raw"], self.html)
        self.assertNotIn("native_pdf", row["models"])
        routes = {r.name: r.endpoint for r in create_app(production=production).routes if hasattr(r, "endpoint")}
        case = "production", row["case_id"]
        self.assertEqual(routes["case_data"](*case)["models"]["native_pdf"]["label"], checked["label"])
        routes["record_decision"](*case, Decision(status="approved", model_alias="native_pdf"))
        with patch("rsi_ocr.review_app.StreamingResponse", side_effect=lambda records, **kwargs: list(records)):
            final, = map(json.loads, routes["export_selected"]("production", final=True))
        self.assertEqual(final["label"], checked["label"])

    def test_mismatched_crop_and_disagreeing_text_stay_in_review(self):
        row = {**self.row, "models": {"oxr": {"label": self.html.replace("10", "90")}}}
        for box, reason in [([0, 0, 200, 90], "cell_text_mismatch"), ([1, 1, 190, 80], "crop_mismatch")]:
            result = verify_table(row, self.pdf, 1, box, self.base, 2)
            self.assertEqual(result, {"status": "needs_review", "reason": reason})
