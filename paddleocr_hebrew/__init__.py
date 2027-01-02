"""PaddleOCR Hebrew v2: printed Hebrew, with English and numbers, from pages and pictures to text.

    from paddleocr_hebrew import PageReader
    ocr = PageReader("models")              # folder with line-det.onnx, rec.onnx and charset.txt
    print(ocr.read("page.pdf", page=1)["text"])
"""
from .page_reader import PageReader, render_page

__version__ = "2.0.0"
__all__ = ["PageReader", "render_page"]

_OLD = {"HebrewOCR", "PlanECascade", "post_process", "fix_geresh_yod_text", "fix_geresh_yod_token",
        "reading_order"}


def __getattr__(name):
    if name in _OLD:
        raise ImportError(
            f"{name} was part of paddleocr-hebrew 0.1 and is not in version 2. To keep using it: "
            "pip install \"paddleocr-hebrew<2\". In version 2: "
            "from paddleocr_hebrew import PageReader; PageReader(\"models\").read(\"page.pdf\")")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
