"""Corroborate table candidates with a native PDF grid, independently of family votes."""
from io import BytesIO
from itertools import groupby
from math import isfinite

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfraw
from PIL import Image

from .formats import Cell, normalize, table_cells, table_html
from .store import digest


def _anchors(rectangles, axis):
    # Adjacent cells may put opposite edges of the same thick rule a few pixels apart.
    groups = []
    for coord in sorted({rect[k] for rect in rectangles for k in (axis, axis + 2)}):
        if not groups or coord - groups[-1][0] > 5:
            groups.append([])
        groups[-1].append(coord)
    return {value: index for index, group in enumerate(groups) for value in group}


def _grid(ink, fraction):
    height, width = ink.shape
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(15, round(width * fraction))), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(20, round(min(height, width) * .05)), 1), np.uint8))
    contours, tree = cv2.findContours(horizontal | vertical, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for contour, node in zip(contours, tree[0] if tree is not None else []):
        x, y, w, h = cv2.boundingRect(contour)
        if node[3] < 0 or min(w, h) < 12:
            continue
        if cv2.contourArea(contour) < .88 * w * h:
            return []
        rects.append((x, y, x + w - 1, y + h - 1))
    if len(rects) < 2:
        return []
    xs, ys = _anchors(rects, 0), _anchors(rects, 1)
    shape = max(ys.values()), max(xs.values())
    if max(shape) > 512:
        return []
    occupied = np.zeros(shape, dtype=bool)
    grid = []
    for rect in rects:
        x, y, right, bottom = rect
        row, col, end_row, end_col = ys[y], xs[x], ys[bottom], xs[right]
        span = occupied[row:end_row, col:end_col]
        if not span.size or span.any():
            return []
        span[:] = True
        grid.append(((row, col, end_row - row, end_col - col), rect))
    return sorted(grid) if occupied.all() else []


def _mixed_glyph_sizes(text, height, box):
    """Notice small adjacent alphanumerics such as the subscript in a JEDEC bit value."""
    left, top, right, bottom = box
    previous = None
    for index in range(text.count_chars()):
        x0, y0, x1, y1 = text.get_charbox(index)
        char = chr(pdfraw.FPDFText_GetUnicode(text, index))
        if not (char.isalnum() and left <= (x0 + x1) / 2 <= right
                and top <= height - (y0 + y1) / 2 <= bottom):
            previous = None
            continue
        size = pdfraw.FPDFText_GetFontSize(text, index)
        if previous:
            old, old_x, old_y = previous
            larger = max(old, size)
            if (0 < min(old, size) < .8 * larger and abs(x0 - old_x) < .35 * larger
                    and abs(y0 - old_y) < .65 * larger):
                return True
        previous = size, x1, y0
    return False


def _row_text(cells):
    return [(row, [normalize(c.text) for c in group]) for row, group in groupby(cells, key=lambda c: c.row)]


def _corroborate(native, models):
    expected = _row_text(native)
    options = []
    for alias, model in models.items():
        if not model.get("label") or model.get("image_token_errors"):
            continue
        cells = table_cells(model["label"])
        if _row_text(cells) == expected:
            moved = sum(c.position != slot.position for c, slot in zip(cells, native, strict=True))
            options.append((moved, alias, cells))
    if not options:
        return {"status": "needs_review", "reason": "cell_text_mismatch"}
    moved, alias, cells = min(options)
    rebuilt = [Cell(*slot.position, c.text) for slot, c in zip(native, cells, strict=True)]
    return {"status": "source_supported_candidate", "source": "native_pdf", "model_alias": alias,
            "supporting_models": sorted(option[1] for option in options), "cells": len(native),
            "moved_or_resized": moved, "label": table_html(rebuilt)}


def _verify_page(page, box, data, models, scale):
    if len(box) != 4 or not all(isfinite(v) for v in box):
        return {"status": "needs_review", "reason": "invalid_bbox"}
    left, top, right, bottom = box
    height = page.get_height()
    if page.get_rotation() or not (0 <= left < right <= page.get_width() and 0 <= top < bottom <= height):
        return {"status": "needs_review", "reason": "unsupported_geometry"}
    with Image.open(BytesIO(data)) as crop:
        scale = scale or crop.width / (right - left)
        pixels = tuple(round(v * scale) for v in box)
        if (pixels[2] - pixels[0], pixels[3] - pixels[1]) != crop.size:
            return {"status": "needs_review", "reason": "crop_mismatch"}
        bitmap = page.render(scale=scale)
        try:
            region = bitmap.to_pil().crop(pixels).convert("RGB")
        finally:
            bitmap.close()
        if crop.format == "JPEG":
            # PaddleX encodes the original RGB crop with Pillow's default JPEG settings.
            encoded = BytesIO()
            region.save(encoded, format="JPEG")
            match = encoded.getvalue() == data
        else:
            match = np.array_equal(np.asarray(region), np.asarray(crop.convert("RGB")))
        if not match:
            return {"status": "needs_review", "reason": "crop_mismatch"}
    for obj in page.get_objects(filter=[pdfraw.FPDF_PAGEOBJ_IMAGE]):
        x0, y0, x1, y1 = obj.get_bounds()
        if max(x0, left) < min(x1, right) and max(height - y1, top) < min(height - y0, bottom):
            return {"status": "needs_review", "reason": "embedded_image"}
    gray = np.asarray(region.convert("L"))
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    grid = _grid(ink, .028)
    if not grid or [p for p, _ in grid] != [p for p, _ in _grid(ink, .04)]:
        return {"status": "needs_review", "reason": "unresolved_grid"}
    rects = [rect for _, rect in grid]
    x0, y0 = max(0, min(r[0] for r in rects) - 5), max(0, min(r[1] for r in rects) - 5)
    x1, y1 = max(r[2] for r in rects) + 6, max(r[3] for r in rects) + 6
    if ink[:y0].any() or ink[y1:].any() or ink[:, :x0].any() or ink[:, x1:].any():
        return {"status": "needs_review", "reason": "unresolved_grid"}
    text = page.get_textpage()
    try:
        if _mixed_glyph_sizes(text, height, box):
            return {"status": "needs_review", "reason": "possible_subscript_or_superscript"}
        cells = [Cell(*pos, text.get_text_bounded(left + (x + 1) / scale, height - top - (b - 1) / scale,
                                                  left + (r - 1) / scale, height - top - (y + 1) / scale))
                 for pos, (x, y, r, b) in grid]
    finally:
        text.close()
    if not any(c.text.strip() for c in cells):
        return {"status": "needs_review", "reason": "missing_text_layer"}
    return _corroborate(cells, models)


def verify_table(row, source, page_number, box, base, scale=None):
    """One-based PDF page and top-left PDF points. Invoke serially (PDFium)."""
    if row["task"] != "table" or row.get("table_images"):
        return {"status": "needs_review", "reason": "not_plain_table"}
    try:
        data = (base / row["image"]).read_bytes()
        if digest(data) != row["image_sha256"]:
            return {"status": "needs_review", "reason": "crop_hash_mismatch"}
        with pdfium.PdfDocument(source) as document:
            if not 1 <= page_number <= len(document):
                return {"status": "needs_review", "reason": "invalid_page"}
            page = document[page_number - 1]
            try:
                return _verify_page(page, box, data, row["models"], scale)
            finally:
                page.close()
    except (OSError, ValueError, pdfium.PdfiumError) as error:
        return {"status": "needs_review", "reason": "source_unavailable", "detail": str(error)}


def verify_captured_table(row, base):
    try:
        scale = float(row["pdf_dpi"]) / 72
        if not isfinite(scale) or scale <= 0:
            raise ValueError("invalid DPI")
        box = [float(value) / scale for value in row["bbox"]]
        page = int(row["page_id"])
    except (TypeError, ValueError, KeyError):
        return {"status": "needs_review", "reason": "missing_source_geometry"}
    return verify_table(row, base / row["source_pdf"], page, box, base, scale)
