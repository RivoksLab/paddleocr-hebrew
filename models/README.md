# PaddleOCR Hebrew v2: the model files

**Hebrew OCR with 7 MB of models: about 0.4 seconds a page on an ordinary office computer, no graphics card needed.**

PaddleOCR Hebrew reads printed Hebrew from PDFs, scans and phone photos: invoices, receipts, letters,
forms and reports, including lines that mix Hebrew with English and numbers. Compared with v1 (package
versions 0.1.x), v2 is about 4 times faster, its models are 25 times smaller, and it makes fewer mistakes on
our test lines of modern print: 0.1 wrong characters per 100 on plain Hebrew PDFs, where v1 had 1.9. It runs
on your own computer, so your documents stay with you.

The Python package `paddleocr-hebrew` (version 2) uses these three files and runs them with ONNX Runtime:

| File | What it does | Size | Licence |
|---|---|---:|---|
| `line-det.onnx` | Finds the lines of a page. PaddleOCR's PP-OCRv5 mobile detector, unchanged | 4.8 MB | Apache-2.0 |
| `rec.onnx` | Reads one line | 2.2 MB | CC BY 4.0 |
| `charset.txt` | The 185 characters `rec.onnx` can write | 1 KB | CC BY 4.0 |

`config.json` describes the input and output of `rec.onnx`. `SHA256SUMS` holds their hashes: `sha256sum -c SHA256SUMS`.

## Use

```bash
pip install "paddleocr-hebrew>=2,<3" huggingface_hub
hf download Rivok/paddleocr-hebrew-v2 --local-dir models
```

```python
from paddleocr_hebrew import PageReader

ocr = PageReader("models")
print(ocr.read("page.pdf", page=1)["text"])
```

v2 runs on the processor; no graphics card is needed. If you have `onnxruntime-gpu` installed, keep everything on the
processor with `PageReader("models", providers=["CPUExecutionProvider"])`; otherwise the reader may use the card, which
can be very slow.

Lines come out from top to bottom, columns from right to left. The text is in logical (Unicode)
order, the order in which Hebrew is typed.
Use the package rather than the files alone: it cuts long lines, sizes the pictures and turns
Hebrew lines from print order into logical order. `rec.onnx` by itself gives the
characters as they are printed, from left to right.

## What changed since v1: smaller, faster and more accurate

- **Smaller:** one 2.2 MB reader replaces v1's 177 MB pair.
- **Faster and more accurate:** see the tables below.
- **A larger dictionary:** 185 characters, against 120 in v1. New are accented letters (é, ü, ñ),
  superscripts and subscripts (m², H₂O), fractions (½), check boxes (☑, □), arrows, and signs such as
  °, ±, ≤, ©, ™ and £.

## How well it reads

Wrong characters per 100:

| Lines | v2 | v1 | Tesseract script/Hebrew | heb_rivok 2.2 (Tesseract, ours) |
|---|---:|---:|---:|---:|
| Modern PDFs, mixed Hebrew, English and numbers (237 lines) | 0.36 | 3.64 | 5.08 | 3.17 |
| Modern PDFs, plain Hebrew (362 lines) | 0.10 | 1.94 | 0.62 | 0.83 |
| Statistical PDFs, Hebrew with numbers (859 lines from 23 files) | 1.14 | 1.77 | 2.65 | 1.67 |
| Phone photos of our own printed pages (920 pictures of lines from 20 pages) | 0.65 | 4.80 | 10.55 | 8.32 |

The Tesseract models are Google's tessdata_best script/Hebrew and our own
[heb_rivok 2.2](https://github.com/RivoksLab/tesseract-heb-rivok), reading single lines (`--psm 7`). Each figure is the
better of two ways: the picture as it is, or enlarged with a margin. heb_rivok read the modern PDFs only as they are,
with Tesseract 5.5.5; the rest is 5.5.0. On the statistical PDFs, the gap between v2 and heb_rivok isn't certain.

Whole pages:

| Seven modern pages | Wrong characters per 100 | Words found |
|---|---:|---:|
| v2 | 0.35 | 98.6% |
| heb_rivok 2.2 (Tesseract, ours) | 1.06 | 96.9% |
| Tesseract, tessdata_best script/Hebrew | 2.31 | 94.8% |
| v1 | 9.52 | 88.1% |

All seven pages are our own text, made to look scanned, faxed, copied or photographed; none is a real scan. They come
from our public [Hebrew OCR benchmark](https://github.com/RivoksLab/hebrew-ocr-benchmark), which also has two real
old-book pages. Those are left out here because v2 isn't made for old books; on all nine pages, v2 and heb_rivok 2.2
are level at 1.0.

**Speed:** v2 takes 0.43 seconds a page, v1 1.8. That is the median of all nine pages, processor only (Intel
i7-10700T), with default settings and the models already loaded, measured on 1 January 2027.
Times for the other engines are in the [benchmark](https://github.com/RivoksLab/hebrew-ocr-benchmark).

**Bigger jobs:** v2's models can also run on an NVIDIA graphics card, which can increase the speed when you read many
pages. This needs its own set-up, which isn't in the package yet.

Sources of the test lines: the modern PDFs come from datasets on data.gov.il, the Israeli government's open-data
site. The statistical PDFs come from the Israel Central Bureau of Statistics (CBS), www.cbs.gov.il, used under its
[open licence](https://www.cbs.gov.il/en/Pages/Enduser-license.aspx); we took up to 40 lines from each file, about
half of them containing the letter ס. Neither endorses this project.

These are our own measurements. The first table is on lines that were already cut out; whole pages add mistakes in
finding and ordering lines. The PDFs are clean and modern; those in the first two rows come mostly from a few government
publishers. The line tests have no scans and no old print. We printed and photographed the phone pages ourselves, as we did with
other pages for v2's training, so other printers and phones
may give more mistakes.

We used none of the test pages or pictures to train v2.
In the first table, vowel points are removed before counting, look-alike signs, such as the kinds of quotation marks
and of dashes, count as one, and a raised digit counts as a plain one. The page table uses the benchmark's own scorer.

For tables, page layout and searchable PDFs, connect the reader to a tool made
for that, such as Docling or OCRmyPDF: [how](https://github.com/RivoksLab/paddleocr-hebrew#tables-page-layout-and-searchable-pdfs).

**Small enough to run on a phone:** the two models are 7.1 MB together. In a test page in an iPhone's browser they took 1.6 seconds for a 30-line sample page, after loading and with the line pictures prepared in advance. The Python package itself is for computers.

This is the free version. For a more accurate model, [contact us](https://rivoklabs.com/#contact).

## What it's for, and what it isn't

Made for modern print. Old books and old typefaces aren't supported; v1 stays available for them.
We don't plan to add them unless people ask for it.
Need that, or something else that's missing? We'd like to hear:
[open an issue](https://github.com/RivoksLab/paddleocr-hebrew/issues) or [get in touch](https://rivoklabs.com/#contact).

- Vowel points are dropped; the letters are read without them.
- Tables are read as rows of text, not as cells.
- Long rows of dots, as in a table of contents, can come out wrong.
- A single letter with a bracket, such as א), is sometimes misread.
- Handwriting, Rashi script and decorative lettering aren't supported.

## How it was made

`rec.onnx` started from PaddleOCR's PP-OCRv6 tiny recognizer, with a new output for 185 characters.
We then trained it on 375,634 newly made lines from our own private dataset, repeats included: lines we drew, and our
own photographs of our own printed pages. None of our lines comes from a scanned book or a user's document, and we
used no weights of v1. [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE) lists the sources of
our text.

## Licence

`rec.onnx` and `charset.txt`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Any use is
fine, commercial included. When you share them or a changed version, keep this credit line, link the
licence, say if you changed it, and keep NOTICE with the files:

```
PaddleOCR Hebrew v2, Rivok Labs, https://github.com/RivoksLab/paddleocr-hebrew, CC BY 4.0
```

If you use it or build on it, we'd appreciate a link to [our GitHub page](https://github.com/RivoksLab/paddleocr-hebrew) or to
[rivoklabs.com](https://rivoklabs.com).

Parts that come from PP-OCRv6 tiny, and all of `line-det.onnx`, remain under Apache-2.0.

Made by [Rivok Labs](https://rivoklabs.com). Code and questions:
[github.com/RivoksLab/paddleocr-hebrew](https://github.com/RivoksLab/paddleocr-hebrew).
