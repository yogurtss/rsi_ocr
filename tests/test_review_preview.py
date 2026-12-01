from unittest import TestCase
from unittest.mock import Mock, patch

from rsi_ocr.formats import parse_otsl
from rsi_ocr.review_app import model_views, preview_labels, repaired_otsl_preview


class TablePreviewTests(TestCase):
    def setUp(self):
        repaired_otsl_preview.cache_clear()
        self.addCleanup(repaired_otsl_preview.cache_clear)
        self.raw = "<fcel>合并标题<lcel><nl><ucel><ucel><nl>"
        self.model = {"status": "format_invalid", "format": "otsl", "raw": self.raw}
        self.row = {"task": "table", "models": {"paddle": self.model}}

    def test_repaired_otsl_previews_without_changing_the_saved_output(self):
        with self.assertRaises(ValueError):
            parse_otsl(self.raw)
        convert = Mock(return_value='<table><tr><td rowspan="2" colspan="2">合并标题</td></tr><tr></tr></table>')
        with patch("rsi_ocr.review_app.paddle_table_converter", return_value=convert):
            labels, repaired = preview_labels(self.row)
            view = model_views(labels, repaired, labels["paddle"], "table")["paddle"]
        convert.assert_called_once_with(self.raw)
        self.assertTrue(view["repaired"])
        self.assertEqual(len(view["rows"]), 2)
        self.assertEqual(view["rows"][0][0]["width"], 2)
        self.assertEqual(self.model["raw"], self.raw)
        self.assertEqual(self.model["status"], "format_invalid")
        self.assertNotIn("label", self.model)

    def test_converter_failure_leaves_candidate_unavailable(self):
        for convert in (None, Mock(side_effect=ValueError), Mock(return_value="<table>")):
            with self.subTest(convert=convert), patch("rsi_ocr.review_app.paddle_table_converter", return_value=convert):
                repaired_otsl_preview.cache_clear()
                labels, repaired = preview_labels(self.row)
                self.assertIsNone(labels["paddle"])
                self.assertEqual(repaired, set())
