# paddleocr-hebrew

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22163990.svg)](https://doi.org/10.5281/zenodo.22163990)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RivoksLab/paddleocr-hebrew/blob/main/examples/colab_quickstart.ipynb)

paddleocr-hebrew reads Hebrew text from scanned pages, photos and PDFs. It was made for
the documents people actually deal with, such as receipts, menus, invoices and forms,
and for lines that mix Hebrew with English words and numbers.

It is for developers who need Hebrew text out of documents in their own software. It runs
on ONNX Runtime alone (CPU, CUDA or Jetson, no PaddlePaddle needed), and the code and
models are Apache-2.0, so you can use it in commercial work.

On 71 real Hebrew pages from our own test set, the default pipeline made about half the
character errors of Tesseract: 7.56% against 14.20%. These are our own measurements, not
independently verified ([full results](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/RESULTS.md)).

## Try it

Nothing to install: the [Colab notebook](https://colab.research.google.com/github/RivoksLab/paddleocr-hebrew/blob/main/examples/colab_quickstart.ipynb)
runs the whole pipeline on a free CPU runtime. Read the sample page, then upload your own.

Or from PyPI (Python 3.9 or later; developed and tested on 3.11):

```bash
pip install paddleocr-hebrew huggingface_hub
```

```python
from huggingface_hub import snapshot_download
from paddleocr_hebrew import HebrewOCR

models = snapshot_download("Rivok/paddleocr-hebrew",            # ~190 MB, cached after the first run
                           allow_patterns=["config.json", "charset_v2f.txt", "word-det/*", "server-svtrv2/*"])
ocr = HebrewOCR.word(models)
for line in ocr.read("page.png")["lines"]:     # image or PDF
    print(line["text"])                         # logical order (get_display() to show)
```

Made by [Rivok Labs](https://rivoklabs.com/?ref=readme-paddleocr). How the models were built and how they score:
[the Hebrew OCR article](https://rivoklabs.com/research/hebrew-ocr?ref=readme-paddleocr). How it compares with
10 other free engines: [the Hebrew OCR benchmark](https://rivoklabs.com/research/hebrew-ocr-benchmark?ref=readme-paddleocr). Questions or a page it
gets wrong: [ronen@rivoklabs.com](mailto:ronen@rivoklabs.com) or an issue on this repository.

## Three things to know before you start

**1. The text comes out in logical order.** The first character you read is the first
character in the string. That is what you want for storing, searching and scoring. Only
reorder it for display, at the moment you print it to a terminal, PDF or screen, with
`get_display()` from the `python-bidi` package. Applying it earlier corrupts the text, and it is the most common way people get
garbage out of Hebrew OCR. More in [docs/charset.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/charset.md).

```python
from bidi.algorithm import get_display
print(get_display(line["text"]))   # display ONLY — never before storage/scoring
```

**2. It does not read niqqud.** The 120-character charset has no vowel points and no
cantillation marks, so a vocalised page comes back as consonantal text with the marks
silently dropped. That is a deliberate choice. Most modern documents (forms, receipts,
invoices, signs, the press) are unaffected, but it rules out liturgical, Biblical, poetic
and children's material, and Yiddish and Ladino. If you score it against vocalised ground
truth, strip the marks on both sides first, or you measure the charset rather than the
reading. Numbers in [RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/RESULTS.md#niqqud-and-decorative-fonts).

**3. It reads document type, not decorative fonts.** The models were trained on receipts,
menus, invoices, forms, scans and print. Signs, packaging, posters and logos with striped,
hollow or heavy display faces are out of scope; use a general-purpose OCR or a VLM for
those. On a face it cannot read, it does not go quiet: it returns confident garbage,
sometimes Latin letters from Hebrew input, so check the script of the output if you feed
it unknown material.

## Install from source

```bash
git clone https://github.com/RivoksLab/paddleocr-hebrew
cd paddleocr-hebrew
pip install -e .            # installs the `paddleocr_hebrew` package (ONNX inference only)
pip install huggingface_hub # to auto-download the models from the Hub

python examples/quickstart.py examples/sample_images/sample_page.png
```

```python
from paddleocr_hebrew import HebrewOCR

ocr = HebrewOCR(models_dir="path/to/downloaded/models")   # HF snapshot dir
result = ocr.read("page.png")          # image or PDF
for line in result["lines"]:
    print(line["text"])                # logical order (get_display() to show)
```

- GPU (CUDA or Jetson): `pip install onnxruntime-gpu` instead of `onnxruntime`.
- On Jetson JetPack 6, run inside a CUDA Docker container; bare-metal onnxruntime falls
  back to CPU. PaddlePaddle has no aarch64 wheel, and nothing here needs it.

The models are on the Hugging Face Hub at
[Rivok/paddleocr-hebrew](https://huggingface.co/Rivok/paddleocr-hebrew) (~370 MB, ONNX,
with a card and md5sums per model). The small detectors and the mobile recognizer also
ship in this repository under [`models/`](https://github.com/RivoksLab/paddleocr-hebrew/tree/main/models/),
so you can start without a download.

## How it works

```
image / PDF page
   → word detector (mobile DBNet, Hebrew-finetuned)      models/word-det
   → word crops
   → SVTRv2 recognizer, script-gated CTC→NRTR cascade    server-svtrv2
       · fast single-pass CTC on every crop
       · fall back to the NRTR split-ONNX host loop only on crops with an
         embedded Latin/digit run or low CTC confidence (~10% of crops)
   → reading-order assembly (RTL rows) → Hebrew post-processing
   → {lines, words, meta}   (logical Unicode order)
```

A fast reader (CTC) handles every crop. When a crop has English or digits inside the
Hebrew, or the fast reader is unsure, a slower attention reader (NRTR) reads it again.
The fast reader on its own tends to drop English and number runs inside right-to-left
Hebrew; the attention reader keeps them. This gets close to the slower reader's quality
at nearly the fast reader's speed. The recognizer is in
[`plan_e_rec.py`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/paddleocr_hebrew/plan_e_rec.py),
the page pipeline in
[`pipeline.py`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/paddleocr_hebrew/pipeline.py).

### Word or line detector

```python
ocr = HebrewOCR.word(models_dir)   # default, flagship
ocr = HebrewOCR.line(models_dir)   # line detector
```

| pipeline | page-CER | s/page (Jetson) | use it when |
|---|---:|---:|---|
| `word` (default) | 7.56% | 4.95 | almost always: faster and more accurate |
| `line` | 10.36% | 6.33 | degraded scans, or dense hard layouts where word boxes break up |

`line` is not faster: it makes fewer recognizer calls, but each one is a wide line crop.
Its strength is robustness on hard layouts, and because it reads a whole line at once, it
keeps mixed Hebrew and English word order without reordering afterwards.
`quickstart.py` takes `--pipeline word|line`.

Long lines (since 0.1.2): NRTR was trained on lines of up to 80 characters and loses its
place on longer ones. The recognizer now cuts such crops at the emptiest column near the
middle, reads both halves and joins them. This only affects `line`; word crops are never
that long. To turn it off: `HebrewOCR.line(models_dir, split_long=0)`.

Unreleased (branch `layout-columns-orientation`):

- **Empty crops stay empty.** A crop the fast reader reads as nothing (a speck, a comma, a
  ruled line) is no longer sent to the attention reader, which used to make up text for it.
  `nrtr_on_empty=True` restores the old behaviour.
- **Columns, off by default.** `HebrewOCR.word(models_dir, columns=True)` splits the page
  into blocks along column gutters and wide gaps (right column first), and builds lines
  inside each block, so two columns at the same height are no longer read as one row.
- **Upside-down pages, off by default.** `orientation=True` turns a page 180 degrees
  before reading it when its words read clearly better that way.
- **Books: `HebrewOCR.word(models_dir, layout="book")`.** One switch for printed books and
  other column pages: column blocks, words merged into lines sized to the page's own word
  height, and a check that keeps a table of contents' dotted leaders from being taken for a
  column gutter. It does not check for upside-down pages; add `orientation=True` for that
  (about one extra recognizer pass over 24 word crops per page). Arguments you pass yourself
  win over the preset. Without `layout`, nothing changes: modern one-column pages and forms
  read best word by word.

How the decoder runs on ONNX alone (exporting the attention loop as two graphs and driving
it from Python) is written up in
[docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md).

## Models

All recognizers share one byte-identical 120-char charset
([`models/charset_v2f.txt`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/models/charset_v2f.txt)).
Split-ONNX pairs (encoder + decstep) are one logical model; the attention decode loop runs
on the host.

| model | role | arch | finetuned from | format / size |
|---|---|---|---|---|
| **server-svtrv2** | **flagship** server REC | SVTRv2 (CTC + NRTR heads) | SVTRv2, Chinese pretrain | `ctc.onnx` 77 MB (INT8 `ctc.int8.onnx` 20 MB) · NRTR split `enc 72 + dec 27 MB` |
| light-svtrv2small | edge / CPU REC (NRTR-only) | SVTRv2-small (KD student) | distilled from server-svtrv2 | split `enc 28 + dec 27 MB` |
| server-v5 | alt word-level server REC | PPHGNetV2-B4 (CTC) | PP-OCRv5 server rec | `rec.onnx` 73 MB |
| server-v6 | alt word-level server REC | PPLCNetV4-medium (CTC) | PP-OCRv6 | `rec.onnx` 60 MB |
| mobile-word | mobile word REC | PPLCNetV3 (KD student) | PP-OCRv5 mobile rec | `rec.onnx` 7.4 MB |
| word-det | **word detector** (flagship) | mobile DBNet PPLCNetV3 | PP-OCR mobile DBNet | `det.onnx` 4.6 MB |
| line-det | line detector (situational) | mobile DBNet PPLCNetV3 | PP-OCR mobile DBNet | `det.onnx` 4.6 MB |

Which recognizer? server-svtrv2 for the best quality on long and bilingual lines.
light-svtrv2small for a small NRTR model on x86 CPU or edge devices. mobile-word (7.4 MB)
for the smallest word-level footprint. server-v5 and server-v6 are CTC word-level
alternatives (v6 cannot read long lines with a sliding window; use SVTRv2 for that).
Details and numbers per model are in each `MODEL_CARD.md`.

A smaller CTC file: `server-svtrv2/ctc.int8.onnx` (20 MB) is an INT8 copy of the CTC head,
a quarter of the size with practically the same accuracy. It is a drop-in replacement:
`HebrewOCR(models_dir, ctc="server-svtrv2/ctc.int8.onnx")`.

Every model is a fine-tune of a PaddleOCR model (PaddleOCR v3.7.0, Apache-2.0), released
under the same licence; see [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE).
The release is the inference-ready ONNX models. The Paddle training weights (`.pdparams`)
and training configs are not published, so this is not a reproducible training pipeline.

## Results

In short, from our own test sets (all numbers and caveats in
[RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/RESULTS.md) and
[eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md)):

- Real pages (71): 7.56% character errors, against 14.20% for Tesseract.
- Real lines mixing Hebrew with English or digits (233 crops): 2.33%, against 16.14% for
  Tesseract, about 7 times fewer errors.
- Clean rendered Hebrew text: Tesseract is already good here (1.34%); our attention reader gets 0.35%.

Where it helps most is messy real documents. On thermal receipts and menus, Tesseract's
errors are around 26% and 12%, ours around 3%
([docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md)).

## Documentation

- [docs/charset.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/charset.md): the 120-char charset and the logical-order rule
- [docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md): split-ONNX host loop, CTC against attention, sliding window, the cascade
- [docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md): what we learned, including what didn't work
- [eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md) and [eval/run_eval.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/run_eval.md): the benchmark results and how the numbers were produced (the scripts and real test data are not published)

## Used by

- [docling-hebrew-ocr](https://github.com/RivoksLab/docling-hebrew-ocr) (ours): a Hebrew
  OCR engine for [Docling](https://github.com/docling-project/docling), for scanned Hebrew
  documents and PDFs with a broken Hebrew text layer. `pip install docling-hebrew-ocr`.
- [ocrmypdf-hebrew](https://github.com/RivoksLab/ocrmypdf-hebrew) (ours): an
  [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) plugin. With `-l heb`, OCRmyPDF reads scanned
  PDFs with these models in place of Tesseract and adds a searchable Hebrew text layer.
  `pip install ocrmypdf-hebrew`.
- [HebrewOcrNet](https://github.com/StasEdward/HebrewOcrNet) by Edward Stas: a C#/.NET
  port of the word pipeline on ONNX Runtime and SkiaSharp, with no Python, on NuGet as
  `HebrewOcrNet`. It reads the Hebrew documents in [Domeniq](https://www.domeniq.app), a
  household paperwork ledger that runs at home.
- [LumineCapture](https://github.com/Netflate/LumineCapture) by Netflate: a fast, lightweight
  Wayland screenshot tool. Since v0.5.0 (28 Nov 2026) it reads Hebrew with these models.

Using paddleocr-hebrew in a project or product? We'd love to hear about it:
[ronen@rivoklabs.com](mailto:ronen@rivoklabs.com), or open an issue, and we'll add it here.

## Fine-tuning and collaboration

ONNX is all you need to run the models, and it is not a compromise: on CPU it runs about
7 times faster than native PaddlePaddle, on Jetson it is the only option, and for TensorRT
speed you can point onnxruntime's TensorRT execution provider at the same `.onnx` files.

If you want to fine-tune on your own Hebrew data, adapt the charset or work with us, open
an issue or a discussion here, or write to [ronen@rivoklabs.com](mailto:ronen@rivoklabs.com).
We're happy to help.

## About Rivok Labs

[Rivok Labs](https://rivoklabs.com/?ref=readme-paddleocr) builds computational intelligence and automation tools,
with a focus on Hebrew and other right-to-left languages that mainstream tools handle badly.
We released this because there was no open-source Hebrew OCR with a commercial-friendly
licence that held up on real documents. If it is useful to you, or if it fails on your
documents, we would like to hear about it.

## Citing this work

```bibtex
@software{rivoklabs_paddleocr_hebrew,
  author  = {{Rivok Labs}},
  title   = {paddleocr-hebrew: production Hebrew OCR with a
             script-gated CTC/attention cascade},
  year    = {2026},
  doi     = {10.5281/zenodo.22163990},
  url     = {https://github.com/RivoksLab/paddleocr-hebrew}
}
```

That DOI always resolves to the latest release. To cite this exact version, use
`10.5281/zenodo.22163991`. GitHub's "Cite this repository" button reads
[CITATION.cff](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/CITATION.cff).

## License

Apache-2.0 (code and model weights). The recognizers are fine-tuned from PaddleOCR models
(also Apache-2.0); see [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE)
and [LICENSE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/LICENSE). If you use
it, a credit or a link back to this repository is appreciated.
