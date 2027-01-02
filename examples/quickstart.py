#!/usr/bin/env python3
"""Read a Hebrew page and print its text.

    python examples/quickstart.py page.pdf --models models --page 1

The models folder holds line-det.onnx, rec.onnx and charset.txt. The text is in logical
(Unicode) order; if your terminal shows Hebrew backwards, reorder it only for display.
"""
import argparse
import sys

from paddleocr_hebrew import PageReader

ap = argparse.ArgumentParser()
ap.add_argument("file", help="picture or PDF")
ap.add_argument("--models", default="models", help="folder with the three model files")
ap.add_argument("--page", type=int, default=1, help="page of a PDF")
args = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")      # Windows: Hebrew can't be saved to a file otherwise
print(PageReader(args.models).read(args.file, page=args.page)["text"])
