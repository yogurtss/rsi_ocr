"""Recover one ruled footer cell from the OCR crop, keeping each model's own text."""
from dataclasses import dataclass
from html import unescape
from itertools import groupby
import re

from .formats import Cell, table_cells, unfence


NOTE = re.compile(r"(?:\bnotes?\b|\blegend\b|注释|备注|(?:^|[>\s])注\s*[：:\d])", re.I)
START = re.compile(r"^\s*(?:<?\s*legend\b|notes?\b|注释|备注|注\s*[：:\d])", re.I)


@dataclass(frozen=True)
class Footer:
    row: int
    columns: int


def ruled_footer(image):
    """Count the body rows and columns above a single, enclosed, undivided bottom band."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    gray = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None or min(gray.shape) < 16:
        return None
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    width = ink.shape[1]
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(12, width // 12)), np.uint8))

    def centers(mask):
        coords = np.flatnonzero(mask)
        groups = np.split(coords, np.where(np.diff(coords) > 3)[0] + 1)
        return [int((group[0] + group[-1]) // 2) for group in groups if len(group)]

    full = centers(horizontal.sum(axis=1) >= width * 0.72)
    if len(full) < 3:
        return None
    top, bottom = full[-2:]
    lower = np.flatnonzero(horizontal[bottom])
    if not len(lower) or lower[-1] - lower[0] < width * 0.72 or bottom - top < 8:
        return None
    left, right = lower[0], lower[-1]
    # The two full rules must bound the same outer frame, and the crop must end there.
    upper = np.flatnonzero(horizontal[top])
    tolerance = max(3, width // 300)
    if (not len(upper) or abs(upper[0]-left) > tolerance or abs(upper[-1]-right) > tolerance
            or ink[bottom + tolerance + 1:, left:right].any()):
        return None
    segment = horizontal[:, left:right+1].sum(axis=1)
    rules = centers(segment >= (right-left) * 0.10)
    rows = [y for y in rules if full[0]-2 <= y <= top+2]
    if len(rows) < 2 or any(top+2 < y < bottom-2 for y in rules):
        return None

    def dividers(y1, y2):
        band = ink[y1+1:y2, max(0, left-tolerance):min(width, right+tolerance+1)]
        offset = max(0, left-tolerance)
        return [x + offset for x in centers(band.mean(axis=0) >= 0.94)] if len(band) else []

    edges = dividers(top, bottom)
    if len(edges) != 2 or abs(edges[0]-left) > tolerance or abs(edges[-1]-right) > tolerance:
        return None
    inside = ink[top+3:bottom-2, left+tolerance+1:right-tolerance]
    if not inside.any():
        return None
    # Reject partial internal dividers as well, e.g. a split note beneath a merged line.
    if inside.shape[0] >= 12:
        vertical = cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((max(12, len(inside)//2), 1), np.uint8))
        if vertical.any():
            return None
    columns = np.zeros(width, dtype=bool)
    for y1, y2 in zip(rows, rows[1:]):
        if y2-y1 < 6:
            return None
        columns[dividers(y1, y2)] = True
    # If the preceding band is also full-width, individual note rows are ambiguous.
    if len(dividers(rows[-2], rows[-1])) < 3:
        return None
    count = len(centers(columns))-1
    return Footer(len(rows)-1, count) if 2 <= count <= 512 else None


def note_cells(raw, source, sources, footer):
    """Only reinterpret the suffix at the row boundary measured on the image."""
    text = unfence(raw)
    tail = ""
    if source != "otsl":
        end = re.search(r"</table\s*>", text, re.I)
        if end:
            tail = text[end.end():].strip()
            if tail:
                if not START.match(tail) or re.search(r"</?\w+(?:\s[^<>]*|/?)>", tail):
                    return table_cells(raw, source, sources), False
                text = text[:end.end()]
    cells = table_cells(text, source, sources)

    def unchanged():
        if tail:
            raise ValueError("trailing note does not match the ruled footer")
        return cells, False

    body = [c for c in cells if c.row < footer.row]
    notes = [c for c in cells if c.row >= footer.row]
    if not body or max(c.row+c.height for c in body) != footer.row:
        return unchanged()
    if any(c.row == footer.row - 1 and c.col == 0 and START.match(c.text) for c in body):
        return unchanged()
    parts = [" ".join(c.text for c in row) for _, row in groupby(
        (c for c in notes if c.text.strip()), key=lambda c: c.row)]
    if tail:
        parts.append(unescape(tail))
    if not parts or not START.match(parts[0]):
        return unchanged()
    merged = Cell(footer.row, 0, 1, footer.columns, "\n".join(parts))
    return [*body, merged], notes != [merged] or bool(tail)
