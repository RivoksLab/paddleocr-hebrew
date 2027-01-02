"""PaddleOCR Hebrew v2: a page or a line picture to Hebrew text.

    from paddleocr_hebrew import PageReader
    ocr = PageReader("models")                      # line-det.onnx, rec.onnx, charset.txt
    for line in ocr.read("page.pdf", page=1)["lines"]:
        print(line["text"])
"""
import os
import re
from pathlib import Path

import cv2
import numpy as np

from .bidi import has_hebrew
from .line_finder import LineFinder, page_lines
from .line_reader import LineReader


def render_page(path, dpi=200, page=1):
    """Load an image, or render one PDF page, to a BGR numpy array."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        # pypdfium2 (Apache-2.0 / BSD-3-Clause), not PyMuPDF (AGPL), so the package stays
        # usable wherever Apache-2.0 is
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(path)
        try:
            if not 1 <= page <= len(pdf):
                raise RuntimeError(f"{path} has {len(pdf)} pages; page {page} requested")
            pil = pdf[page - 1].render(scale=dpi / 72).to_pil().convert("RGB")
        finally:
            pdf.close()
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    if ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        # not cv2.imread: on Windows it can't open a file with Hebrew letters in its name
        data = np.fromfile(path, np.uint8) if os.path.isfile(path) else np.empty(0, np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if img is None:
            raise RuntimeError(f"Cannot open image: {path}")
        return img
    raise RuntimeError(f"Unsupported input: {path}")


LONE_NUMBER = re.compile(r"\.\d{1,3}")
NEAR = 5.0                              # a clause number is at most this many times its height from its text
CLOSE = 2.0                             # and this close, a side heading on its right doesn't matter


def turn_lone_numbers(texts, boxes):
    """A clause number in a box of its own, printed with the dot on its left: ".4" becomes "4.".

    Only a line with Hebrew letters is turned into reading order, and such a number has none. It is
    turned if the nearest text on its left is Hebrew, and close by or nearer than anything on its right.
    """
    out = list(texts)
    for i, text in enumerate(texts):
        if not LONE_NUMBER.fullmatch(text):
            continue
        x0, y0, x1, y1 = boxes[i]
        left, right = [], []
        for j, (a0, b0, a1, b1) in enumerate(boxes):
            if j == i or not texts[j] or min(y1, b1) - max(y0, b0) < 0.5 * min(y1 - y0, b1 - b0):
                continue
            if a0 + a1 < x0 + x1:
                left.append((x0 - a1, j))
            else:
                right.append(a0 - x1)
        if left:
            gap, j = min(left)
            reach = min(NEAR * (y1 - y0), max(CLOSE * (y1 - y0), min(right, default=float("inf"))))
            if gap <= reach and has_hebrew(texts[j]):
                out[i] = text[1:] + "."
    return out


class PageReader:
    """Finds the lines of a page, reads each one, and returns them from top to bottom."""

    def __init__(self, models_dir, providers=None, threads=0,
                 finder="line-det.onnx", reader="rec.onnx", charset="charset.txt"):
        folder = Path(models_dir)               # a full path for one of the files also works
        self.finder = LineFinder(folder / finder, providers, threads)
        self.reader = LineReader(folder / reader, folder / charset, providers, threads)

    def read(self, path, page=1, dpi=200):
        """One picture, or one page of a PDF."""
        return self.read_array(render_page(str(path), dpi=dpi, page=page))

    def read_array(self, image):
        """A picture in memory (BGR). Text is in logical (Unicode) order, as Hebrew is typed."""
        found = page_lines(image, self.finder)
        texts = self.reader.read([line["picture"] for line in found])
        texts = turn_lone_numbers(texts, [line["bbox"] for line in found])
        lines = [{"text": text, "bbox": [round(v, 1) for v in line["bbox"]],
                  "quad": line["quad"].round(1).tolist(), "row": line["row"]}
                 for line, text in zip(found, texts) if text]
        return {"lines": lines, "text": "\n".join(line["text"] for line in lines)}

    def read_line(self, picture):
        """The text of a picture that holds a single line."""
        return self.reader.read([picture])[0]
