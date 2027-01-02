# Changelog

## 2.0.0 (2 January 2027)

- **New reader and new line finder**, both small enough for an ordinary processor. `PageReader`
  finds whole lines, reads them and returns them from top to bottom.
- **Faster:** on the nine pages of our benchmark it took about 0.4 seconds a page; v1 (package versions 0.1.x) took
  about 1.8 (Intel i7-10700T).
- **A larger dictionary:** 185 characters instead of 120, with accented letters, superscripts and
  subscripts, fractions, check boxes, arrows and more signs.
- **New interface.** `PageReader` returns lines. `HebrewOCR` and everything else of v1 is gone; to
  keep it, install `paddleocr-hebrew<2`.
- **Needs** Python 3.11 or later, numpy 2 and onnxruntime 1.27 or later (1.23.2 on
  a Mac with an Intel processor). pyclipper is no longer needed.
- **OpenCV 5 isn't supported yet:** with 5.1 a few letters change on some pages, so the package asks
  for OpenCV 4.13 or a later 4.x.

- **The model files** are in their own Hugging Face repository, `Rivok/paddleocr-hebrew-v2`, and in
  `models/` here. The v1 models stay at `Rivok/paddleocr-hebrew`.
- **Plugins:** if you use docling-hebrew-ocr or ocrmypdf-hebrew, update the plugin (0.1.2 and 0.1.3 or
  later) before you install v2. They keep using v1 until their v2 versions are out.
- **Pages about v1** (results, findings) moved to the [v1 branch](https://github.com/RivoksLab/paddleocr-hebrew/tree/v1).

Model files, SHA-256:

| File | SHA-256 |
|---|---|
| `rec.onnx` | `60a67cb37709b63bfdafb65dacfcada4123ad796b7cb59bbd0f4924f6b7dc69d` |
| `charset.txt` | `e7177c9ae3c87e07996527e56a10cd7d243684b8bae0713c3b9560aa9915a427` |
| `line-det.onnx` | `d5de5df358366210d16419b9636a2fc1efa5d7a20688f38a7869ec7b1a4f4f7d` |

`rec.onnx` carries its credit line and licence in its metadata.

## 0.1.2

- Long lines are cut in two before the second reader reads them.
- First unit tests.

Earlier versions, and the full notes on 0.1.2, are in the [v1 branch](https://github.com/RivoksLab/paddleocr-hebrew/blob/v1/CHANGELOG.md).
