# paddleocr-hebrew

**Hebrew OCR with 7 MB of models: about 0.4 seconds a page on an ordinary office computer, no graphics card needed.**

paddleocr-hebrew reads printed Hebrew from PDFs, scans and phone photos: invoices, receipts, letters,
forms and reports, including lines that mix Hebrew with English and numbers. Compared with v1 (package
versions 0.1.x), v2 is about 4 times faster, its models are 25 times smaller, and it makes fewer mistakes on
our test lines of modern print: 0.1 wrong characters per 100 on plain Hebrew PDFs, where v1 had 1.9. It runs
on your own computer, so your documents stay with you.

## Use it

Install: `pip install paddleocr-hebrew`. It needs Python 3.11 or later, numpy 2 and OpenCV 4 (4.13 or
later; OpenCV 5 changes letters on some pages). Tested on Linux, Windows and Macs with
an Apple processor with Python 3.11 to 3.14, and on Macs with an Intel processor with 3.11 to 3.13.

The three model files (7 MB) are separate from the package. Download them from
[Hugging Face](https://huggingface.co/Rivok/paddleocr-hebrew-v2), or take the [models](https://github.com/RivoksLab/paddleocr-hebrew/tree/main/models) folder
of this repository:

```bash
pip install huggingface_hub
hf download Rivok/paddleocr-hebrew-v2 --local-dir models
```

```python
from paddleocr_hebrew import PageReader

ocr = PageReader("models")              # folder with line-det.onnx, rec.onnx and charset.txt
page = ocr.read("page.pdf", page=1)     # or a picture: "page.jpg"
print(page["text"])
```

`read` returns the whole text and a list of lines. Each line has its `text`, its box (`bbox`), its
four corners (`quad`) and its `row` on the page. For a picture that holds a single line, use
`ocr.read_line(picture)`.

v2 runs on the processor; no graphics card is needed. If you have `onnxruntime-gpu` installed, keep everything on the
processor with `PageReader("models", providers=["CPUExecutionProvider"])`; otherwise the reader may use the card, which
can be very slow.

Lines come out from top to bottom, columns from right to left. The text is in logical (Unicode)
order, the order in which Hebrew is typed.
Store and search the text as it is. If your terminal shows Hebrew backwards, reorder it only for display, for
example with `python-bidi`.

## What changed since v1: smaller, faster and more accurate

- **A new reader.** One 2.2 MB model replaces v1's 177 MB pair.
- **A new line finder.** v1 found single words. v2 finds whole lines with PaddleOCR's own
  detector, which loses far fewer lines on phone photos.
- **A larger dictionary.** v2 can write 185 characters, v1 could write 120. New are accented letters
  (é, ü, ñ), superscripts and subscripts (m², H₂O), fractions (½), check boxes (☑, □), arrows, and signs
  such as °, ±, ≤, ©, ™ and £.
- **A new interface.** `PageReader` returns lines, not words. v1's `HebrewOCR` is gone. To keep it:
  `pip install "paddleocr-hebrew<2"`.

The models of v1 stay at [Rivok/paddleocr-hebrew](https://huggingface.co/Rivok/paddleocr-hebrew);
our plugins for Docling and OCRmyPDF still use them, and we're preparing versions of both for v2. If you
have one of these plugins, update it before you install v2: the older plugin versions don't work with v2.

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

**Small enough to run on a phone:** the two models are 7.1 MB together. In a test page in an iPhone's browser
they took 1.6 seconds for a 30-line sample page, after loading and with the line pictures prepared in advance.
The Python package itself is for computers.

This is the free version. For a more accurate model, [contact us](https://rivoklabs.com/#contact).

What these numbers leave out:

- They are our own measurements. The first table is on lines that were already cut out; whole pages add mistakes in
  finding and ordering lines. For whole documents, see the next section.
- The PDFs are clean and modern. Those in the first two rows come mostly from a few government publishers. The
  line tests have no scans and no old print.
- The phone photos show pages we printed and photographed ourselves, as we did with other pages for v2's training.
  Other printers and phones may give more mistakes.
- We used none of the test pages or pictures to train v2.
- In the first table, vowel points are removed before counting, look-alike signs, such as the kinds of quotation marks
  and of dashes, count as one, and a raised digit counts as a plain one. The page table uses the benchmark's own scorer.

To test it yourself, use our public [Hebrew OCR benchmark](https://github.com/RivoksLab/hebrew-ocr-benchmark),
which has pictures, true texts and a scorer.

## Tables, page layout and searchable PDFs

paddleocr-hebrew gives you lines of text. For the rest of the document, connect it to a tool made for that:

- **[Docling](https://github.com/docling-project/docling)** turns documents into structured text, with headings
  and tables. Our plugin: [docling-hebrew-ocr](https://github.com/RivoksLab/docling-hebrew-ocr).
- **[OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF)** makes a scanned PDF searchable. Our plugin:
  [ocrmypdf-hebrew](https://github.com/RivoksLab/ocrmypdf-hebrew).
- **[HeOCR](https://github.com/HeOCR/heocr)** is a separate open Hebrew project that handles whole pages and
  ruled tables. We haven't tested v2 inside it yet.

Today both plugins run v1. Versions for v2 are in preparation.

## What it doesn't do well

Made for modern print. Old books and old typefaces aren't supported; v1 stays available for them.
We don't plan to add them unless people ask for it.
Need that, or something else that's missing? We'd like to hear:
[open an issue](https://github.com/RivoksLab/paddleocr-hebrew/issues) or [get in touch](https://rivoklabs.com/#contact).

- **Vowel points** are dropped; the letters are read without them.
- **Tables** are read as rows of text, not as cells.
- **Long rows of dots**, as in a table of contents, can come out wrong.
- **A single letter with a bracket**, such as א), is sometimes misread.
- **Handwriting, Rashi script and decorative lettering** aren't supported.

## More

[The model files](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/models/README.md) · [Try it in Colab](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/examples/colab_quickstart.ipynb) ·
[How it reads mixed lines](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md) ·
[Changes](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/CHANGELOG.md). The code and pages of v1 are in the
[v1 branch](https://github.com/RivoksLab/paddleocr-hebrew/tree/v1).

## Used by

These projects use the models of v1 (list checked on 27 December 2026).

- [ppu-paddle-ocr](https://github.com/PT-Perkasa-Pilar-Utama/ppu-paddle-ocr): a TypeScript toolkit that runs
  PaddleOCR in Node.js, browsers and React Native. Its Hebrew reader is one of them.
- [LumineCapture](https://github.com/Netflate/LumineCapture): a fast, lightweight Wayland screenshot
  tool that reads Hebrew with them.
- [pdf-to-csv-table-extractor](https://github.com/vitali84/pdf-to-csv-table-extactor): turns tables in
  PDFs and images into CSV files, on your own computer.
- [FullFileStudio](https://github.com/hlebkukleuski/FullFileStudio): an offline file reader for Android,
  with text recognition on the device.
- [Recalld](https://github.com/amir-jakoby/recalld): a local screen and audio memory for macOS, in English
  and Hebrew.
- [DeepSearch](https://github.com/Reefk/DeepSearch): one private search box for the documents, pictures and
  code on your PC, in Hebrew or English.
- [HebrewOcrNet](https://github.com/StasEdward/HebrewOcrNet): a C#/.NET port with no Python, on NuGet. It reads
  the Hebrew documents in [Domeniq](https://github.com/StasEdward/domeniq-releases), a household paperwork
  ledger that runs at home.
- [OpenEyes](https://github.com/office212/openeyes): an experimental reading aid for blind and low-vision
  people, in Hebrew and English. It finds and reads text with them.
- Our own plugins, [docling-hebrew-ocr](https://github.com/RivoksLab/docling-hebrew-ocr) and
  [ocrmypdf-hebrew](https://github.com/RivoksLab/ocrmypdf-hebrew).

Using paddleocr-hebrew in a project or product? We'd love to hear about it:
[ronen@rivoklabs.com](mailto:ronen@rivoklabs.com), or open an issue, and we'll add it here.

## Citing and linking

If you use it or build on it, we'd appreciate a link to [this page](https://github.com/RivoksLab/paddleocr-hebrew) or to
[rivoklabs.com](https://rivoklabs.com), and a citation in a paper. [CITATION.cff](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/CITATION.cff) has the details.

## Licence

- Code, and the Python package: Apache-2.0. The model files are separate and have their own licences:
- The Hebrew reader (`rec.onnx`, `charset.txt`): [CC BY 4.0](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/LICENSE-CC-BY-4.0). Any use is fine,
  commercial included. When you share it or a changed version, keep the credit line below, link
  the licence, say if you changed it, and keep NOTICE with the files. Parts that come from PaddleOCR's PP-OCRv6 tiny remain under
  Apache-2.0.
- The line finder (`line-det.onnx`): PaddleOCR's PP-OCRv5 mobile detector, unchanged, Apache-2.0.

Credit line:

```
PaddleOCR Hebrew v2, Rivok Labs, https://github.com/RivoksLab/paddleocr-hebrew, CC BY 4.0
```

Details are in [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE). Made by [Rivok Labs](https://rivoklabs.com).
