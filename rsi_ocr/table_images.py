"""Assets for the figure markers printed on PaddleX table recognition crops."""
import base64
from io import BytesIO
from pathlib import Path
import re

from .formats import table_cells, table_html
from .store import atomic_output, digest


FIGURE = re.compile(r"\[F[0-9]+\]")
SHA256 = re.compile(r"[0-9a-f]{64}")


def save_figure(directory, image):
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    data = buffer.getvalue()
    key = digest(data)
    path = directory / (key + ".png")
    if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
        with atomic_output(path) as temporary:
            temporary.write_bytes(data)
    return key


def figure_bytes(directory, key):
    if not isinstance(key, str) or not SHA256.fullmatch(key):
        raise ValueError("无效的表格图片标识")
    path = directory / (key + ".png")
    if path.is_symlink():
        raise ValueError("表格图片不能是符号链接")
    data = path.read_bytes()
    if digest(data) != key or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("表格图片与采集记录不符")
    return data


def rendered_table(row, label):
    """Add a portable HTML representation, keeping model/training labels intact."""
    figures = row.get("table_images")
    if not figures or not label:
        return {}
    html = table_html(table_cells(label))
    directory = Path(row["image"]).parent

    def image(match):
        token = match[0]
        if token not in figures:
            return token
        data = figure_bytes(directory, figures[token]["sha256"])
        src = base64.b64encode(data).decode("ascii")
        return f'<img src="data:image/png;base64,{src}" alt="{token}">'

    return {"rendered_html": FIGURE.sub(image, html)}
