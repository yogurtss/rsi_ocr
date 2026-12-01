from io import BytesIO
from unittest import TestCase

from PIL import Image, ImageDraw

from rsi_ocr.formats import table_cells, table_otsl
from rsi_ocr.mining import candidate
from rsi_ocr.table_notes import Footer, ruled_footer


def ruled_crop(extra_line=None, outside=False):
    page = Image.new("RGB", (222, 181 if outside else 162), "white")
    pen = ImageDraw.Draw(page)
    pen.rectangle((3, 3, 218, 158), outline="black", width=2)
    for y in (34, 67, 98):
        pen.line((3, y, 218, y), fill="black", width=2)
    for x in (65, 140):
        pen.line((x, 3, x, 98), fill="black", width=2)
    for y in (104, 125):
        pen.text((10, y), "NOTE about timing", fill="black")
    if extra_line:
        pen.line(extra_line, fill="black", width=2)
    if outside:
        pen.text((10, 163), "NOTE below table", fill="black")
    with BytesIO() as out:
        page.save(out, format="PNG")
        return out.getvalue()


BODY = "<tr><td>x</td><td>y</td><td>z</td></tr>" * 3
NOTES = "<tr><td>NOTE 1</td><td>first</td><td></td></tr><tr><td colspan='3'>NOTE 2 second</td></tr>"


def parsed(raw, source="html", footer=None):
    return candidate({"status": "ok", "raw": raw, "format": source}, "table", footer=footer)


class TableNotesTests(TestCase):
    def test_split_note_cells_rejoin_in_reading_order_before_export(self):
        footer = ruled_footer(ruled_crop())
        self.assertEqual(footer, Footer(3, 3))
        html = "<table>" + BODY + NOTES + "</table>"
        for source, raw in (("html", html), ("otsl", table_otsl(table_cells(html)))):
            with self.subTest(source):
                result = parsed(raw, source, footer)
                self.assertEqual(result["raw"], raw)
                cells = table_cells(result["label"])
                self.assertEqual(cells[:-1], table_cells("<table>" + BODY + "</table>"))
                self.assertEqual(cells[-1].position, (3, 0, 1, 3))
                self.assertEqual(cells[-1].text.splitlines(), ["NOTE 1 first", "NOTE 2 second"])
                self.assertEqual(table_cells(table_otsl(cells)), cells)
                self.assertEqual(result["note_cell_repair"], {"row": 3, "colspan": 3})

    def test_external_plain_suffix_needs_matching_image_and_body(self):
        html = "<table>" + BODY + "</table>\n< Legend >\nNOTE 1 text"
        footer = ruled_footer(ruled_crop())
        self.assertIn("note_cell_repair", parsed(html, footer=footer))
        for raw, geom in ((html, None), (html, Footer(4, 3)),
                          (html + "<img src=x>", footer), (html.replace("< Legend >", "Caption"), footer)):
            self.assertEqual(parsed(raw, footer=geom)["status"], "format_invalid")

    def test_no_merge_when_bottom_area_is_divided_or_outside_text_present(self):
        for rule in ((3, 121, 218, 121), (65, 98, 65, 158), (65, 105, 65, 148),
                     (3, 120, 140, 120)):
            with self.subTest(rule=rule):
                self.assertIsNone(ruled_footer(ruled_crop(rule)))
        self.assertIsNone(ruled_footer(ruled_crop(outside=True)))

    def test_already_correct_note_and_non_note_suffix_are_unchanged(self):
        for row in ('<tr><td colspan="3">NOTE 1 one<br>NOTE 2 two</td></tr>',
                    "<tr><td>Subtotal</td><td>Note 1,2</td><td>30</td></tr>"):
            raw = "<table>" + BODY + row + "</table>"
            self.assertEqual(parsed(raw, footer=ruled_footer(ruled_crop())), parsed(raw))
