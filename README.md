# paddleocr-hebrew

**Built by [Rivok Labs](https://rivoklabs.com)** — **[Article and benchmarks](https://rivoklabs.com/research/hebrew-ocr)** · [Hebrew OCR benchmark: 11 free engines compared](https://rivoklabs.com/research/hebrew-ocr-benchmark?ref=github) · [ronen@rivoklabs.com](mailto:ronen@rivoklabs.com)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22163990.svg)](https://doi.org/10.5281/zenodo.22163990)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RivoksLab/paddleocr-hebrew/blob/main/examples/colab_quickstart.ipynb)

Production-grade **Hebrew OCR** built on PaddleOCR — a family of finetuned
recognizers (CTC + attention) plus a runnable page pipeline. Strong on the two
things generic OCR gets wrong for Hebrew: **real-world documents** (menus,
receipts, invoices, scans) and **bilingual Hebrew+Latin/digit lines**.

The flagship recognizer reads long Hebrew lines *single-pass* (71–80 char lines
at **0.49% CER**) and embedded Latin/number runs inside RTL Hebrew that a plain
CTC model silently drops.

Every model here is a **finetune of a PaddleOCR model** (PaddleOCR v3.7.0,
Apache-2.0) and is released under the same licence — see [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE) and the
lineage column in [Models](#models) below. All reported CER figures are
**in-house evaluation on our own test sets**: measured, but vendor-reported and
not independently verified ([eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md)).

> **Note on scope.** The Paddle training weights (`.pdparams`) and training
> configs are **not** published — this is a release of inference-ready ONNX
> models, not a reproducible training pipeline. See
> [Fine-tuning & collaboration](#fine-tuning--collaboration).

---

## ⚠️ Read this first — Hebrew is RTL, output is LOGICAL order

Every label and every model output in this project is **logical Unicode order**
(the first character you read is the first character in the string). This is
correct and what you want for storing, searching, scoring, and training.

**Only call `python-bidi`'s `get_display()` at the moment you render** to a
terminal, PDF, or GUI. If you apply `get_display()` before storing or comparing,
you silently corrupt your text and every downstream CER looks broken. This is the
#1 way people get garbage out of Hebrew OCR. See [docs/charset.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/charset.md).

```python
from bidi.algorithm import get_display
print(get_display(line["text"]))   # display ONLY — never before storage/scoring
```

## ⚠️ Also read this — these models do not read niqqud

The 120-character charset contains **no niqqud (vowel points) and no te'amim
(cantillation marks)**. The models never emit them. Feed a vocalised page in and
you get the consonantal text back — the marks are dropped, silently.

That is a deliberate scope choice, not a bug, but it rules out some real use
cases. If you are digitising **liturgical, Biblical, poetic or children's
material**, or **Yiddish and Ladino** (which use Hebrew script with different
orthographic conventions), these models will not give you what you need as-is.

It also means **you cannot score them against vocalised ground truth** without
stripping marks from both sides first — otherwise you are measuring a charset
mismatch, not recognition. To calibrate: on the Hebrew-script split of
[GlotOCR-bench](https://github.com/cisnlp/GlotOCR-bench), 41 of 100 samples carry
marks we cannot emit, so a *flawless* recogniser would still score 12.4% CER
there — 38.9% on the Biblical Hebrew subset alone.

Unvocalised Hebrew — which is the overwhelming majority of modern documents,
signage, receipts, invoices, forms and press — is unaffected.

See [docs/charset.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/charset.md) for the full charset and the
normalisation rules.

## ⚠️ And this — document typography only, not display faces

These models are trained on **document type**: receipts, menus, invoices, forms,
scans, print. They do not generalise to decorative or display faces — striped and
hatched fills, hollow outlines, heavy poster type.

Measured, on the Hebrew-script split of
[GlotOCR-bench](https://github.com/cisnlp/GlotOCR-bench), which renders every
sample in a randomly chosen Google Font: the error distribution is bimodal.
78 of 100 samples land at a median 5.3% CER; the other 22 fail outright (>50%
CER), and every one of those is a decorative face. Failure rate is flat across
languages, so it is font-driven, not script-driven.

Two consequences worth planning around:

- **Signage, packaging, posters and logos are out of scope.** Use a
  general-purpose OCR or a VLM for those.
- **Failure is loud, not quiet.** On a face it cannot read, the recogniser emits
  confident garbage — sometimes Latin characters from Hebrew input — rather than
  returning nothing. Check the script of your output if you feed it unknown
  material.

---

## Quickstart (2 minutes)

**Nothing to install:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RivoksLab/paddleocr-hebrew/blob/main/examples/colab_quickstart.ipynb) runs the whole pipeline on a free
Colab CPU runtime — read the sample page, then upload your own.

From PyPI (Python 3.9 or later; developed and tested on 3.11):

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

From source, with the examples:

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

- **GPU** (CUDA / Jetson): `pip install onnxruntime-gpu` instead of `onnxruntime`.
- On **Jetson JetPack 6**, run inside a CUDA Docker container — bare-metal
  onnxruntime falls back to CPU. (PaddlePaddle has no aarch64 wheel; everything
  here runs on onnxruntime alone, no Paddle at inference.)

Models are hosted on the **Hugging Face Hub**:
[Rivok/paddleocr-hebrew](https://huggingface.co/Rivok/paddleocr-hebrew)
(~370 MB, ONNX + per-model cards + md5sums). The small detectors and the mobile
rec also ship in this repo under [`models/`](https://github.com/RivoksLab/paddleocr-hebrew/tree/main/models/) for a zero-download start.

---

## The pipeline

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

This **word-DET + single-pass** design beats line-level detection on Hebrew
pages (see benchmark). The recognizer is in
[`paddleocr_hebrew/plan_e_rec.py`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/paddleocr_hebrew/plan_e_rec.py); the orchestrator in
[`paddleocr_hebrew/pipeline.py`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/paddleocr_hebrew/pipeline.py).

### Two pipelines (same code + recognizer, different detector)

```python
ocr = HebrewOCR.word(models_dir)   # default, flagship
ocr = HebrewOCR.line(models_dir)   # line detector
```

| pipeline | page-CER | s/page (Jetson) | use it when |
|---|---:|---:|---|
| **`word`** (default) | **7.56%** | **4.95** | almost always — faster **and** more accurate |
| `line` | 10.36% | 6.33 | degraded scans / dense hard layouts where word boxes over-fragment |

`line` is **not** faster (fewer rec calls, but each is a wide line crop; the word
detector's forward pass is also cheaper). Its edge is robustness on hard layouts —
and, because the recognizer reads a whole line's BiDi in one pass, it keeps
mixed Hebrew+Latin word order without post-hoc reordering. `quickstart.py`
takes `--pipeline word|line`.

**Long lines (since 0.1.2).** NRTR was trained on lines of up to 80 characters and
loses its place on longer ones: it skips or repeats a stretch. When a crop going to
NRTR has a CTC reading of 80 characters or more, the recognizer now cuts it at the
emptiest column near its middle, reads each half, and joins the two in reading
order. On 1,861 real line crops (production cascade, all lengths) CER went from
8.17% to 7.27%; 109 crops were cut. Word crops are never that long, so `word`
output does not change. To turn it off: `HebrewOCR.line(models_dir, split_long=0)`.

---

## Models

All recognizers share one byte-identical 120-char charset
([`models/charset_v2f.txt`](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/models/charset_v2f.txt)). Split-ONNX pairs
(encoder + decstep) are one logical model — the attention decode loop runs on the
host (see [docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md)).

| model | role | arch | finetuned from | format / size |
|---|---|---|---|---|
| **server-svtrv2** | **flagship** server REC | SVTRv2 (CTC + NRTR heads) | SVTRv2, Chinese pretrain | `ctc.onnx` 77 MB (INT8 `ctc.int8.onnx` 20 MB) · NRTR split `enc 72 + dec 27 MB` |
| light-svtrv2small | edge / CPU REC (NRTR-only) | SVTRv2-small (KD student) | distilled from server-svtrv2 | split `enc 28 + dec 27 MB` |
| server-v5 | alt word-level server REC | PPHGNetV2-B4 (CTC) | PP-OCRv5 server rec | `rec.onnx` 73 MB |
| server-v6 | alt word-level server REC | PPLCNetV4-medium (CTC) | PP-OCRv6 | `rec.onnx` 60 MB |
| mobile-word | mobile word REC | PPLCNetV3 (KD student) | PP-OCRv5 mobile rec | `rec.onnx` 7.4 MB |
| word-det | **word detector** (flagship) | mobile DBNet PPLCNetV3 | PP-OCR mobile DBNet | `det.onnx` 4.6 MB |
| line-det | line detector (situational) | mobile DBNet PPLCNetV3 | PP-OCR mobile DBNet | `det.onnx` 4.6 MB |

Which recognizer? **server-svtrv2** for the best quality on long + bilingual
lines. **light-svtrv2small** for a small NRTR model on x86-CPU / edge.
**mobile-word** (7.4 MB) for the smallest word-level footprint. server-v5/v6 are
CTC word-level alternatives (note: v6 **cannot** do sliding-window long lines —
SVTRv2 is the long-line tool). Per-model details + numbers in each
`MODEL_CARD.md`.

**Smaller CTC option:** `server-svtrv2/ctc.int8.onnx` (20 MB) is an INT8-quantized copy of
the CTC head, a quarter of the size with practically the same accuracy (within 0.2 CER points of
`ctc.onnx` on every slice of 1,861 real line crops; 10.39% vs 10.42% overall). It is a drop-in replacement:
`HebrewOCR(models_dir, ctc="server-svtrv2/ctc.int8.onnx")`.

---

## Benchmark (headline)

Full tables + methodology + caveats in [eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md).

**Clean rendered pure-Hebrew** (public-domain text, perfect GT), micro-CER:

| Tesseract | SVTRv2 CTC | cascade | SVTRv2 NRTR |
|---:|---:|---:|---:|
| 1.34% | 0.98% | 0.76% | **0.35%** |

**Real bilingual heb+lat** (n=233 real crops), micro-CER: Tesseract **16.14%**
vs our cascade/NRTR **2.33%** (~7× better).

**Page-level** (71-page GCV-anchored, SVTRv2 cascade held constant), micro-CER:

| word-DET + SVTRv2 | Hebrew line-DET + SVTRv2 | Tesseract |
|---:|---:|---:|
| **7.56%** | 10.36% | 14.20% |

Tesseract narrowly wins *clean academic* Hebrew but loses badly on real domains
(thermal 26% vs ~3%, menus 12% vs ~3%). Cross-domain robustness is the edge — see
[docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md).

---

## What's novel here

Two techniques we think are worth reusing (writeup in
[docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md)):

1. **Attention decoder on ONNX-only edge via a host-driven split-ONNX loop.**
   A full NRTR decode loop won't export to ONNX (control flow) and Paddle won't
   run on Jetson. Export encoder + one-decode-step as two control-flow-free graphs
   and drive the greedy loop in numpy — reproduces paddle output exactly, runs on
   onnxruntime everywhere.
2. **CTC vs attention on bidirectional script.** A monotonic CTC head *deletes*
   Latin/digit runs embedded in RTL Hebrew (heb+lat 12.6% CER); an attention head
   on the same backbone reads them (2.3%). The script-gated cascade gets NRTR
   quality at ~CTC speed.

---

## Documentation

- [docs/charset.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/charset.md) — the 120-char charset + the RTL logical-order rule
- [docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md) — split-ONNX host loop, CTC-vs-attention, sliding-window, the cascade
- [docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md) — what we learned (including the negative results)
- [eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md) · [eval/run_eval.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/run_eval.md) — benchmark + how to reproduce

## Used by

- [**docling-hebrew-ocr**](https://github.com/RivoksLab/docling-hebrew-ocr) (ours): a Hebrew
  OCR engine for [Docling](https://github.com/docling-project/docling), for scanned Hebrew
  documents and PDFs with a broken Hebrew text layer. `pip install docling-hebrew-ocr`.
- [**ocrmypdf-hebrew**](https://github.com/RivoksLab/ocrmypdf-hebrew) (ours): an
  [OCRmyPDF](https://github.com/ocrmypdf/OCRmyPDF) plugin. With `-l heb`, OCRmyPDF reads scanned
  PDFs with these models in place of Tesseract and adds a searchable Hebrew text layer.
  `pip install ocrmypdf-hebrew`.
- [**HebrewOcrNet**](https://github.com/StasEdward/HebrewOcrNet) by Edward Stas: a C#/.NET
  port of the word pipeline on ONNX Runtime and SkiaSharp, with no Python, on NuGet as
  `HebrewOcrNet`. It reads the Hebrew documents in [Domeniq](https://www.domeniq.app), a
  household paperwork ledger that runs at home.

Using paddleocr-hebrew in a project or product? We'd love to hear about it:
[ronen@rivoklabs.com](mailto:ronen@rivoklabs.com), or open an issue, and we'll add it here.

## Fine-tuning & collaboration

The models are released as **ONNX** — inference-ready and portable (CPU, CUDA,
Jetson) from one set of files. ONNX is not a compromise here: on CPU it runs
~7× faster than native PaddlePaddle, on Jetson it's the only thing that runs
(no Paddle aarch64 wheel), and for TensorRT speed on GPU you can point
onnxruntime's TensorRT execution provider at these same `.onnx` files — no
extra artifacts needed.

The Paddle training weights (`.pdparams`) and training configs are **not
published** — ONNX is all you need to run the models. If you want to **fine-tune
on your own Hebrew data, adapt the charset, or collaborate**, please open an
issue / discussion on this repo or reach out: **ronen@rivoklabs.com**. Happy to
help and to grow this together.

## About Rivok Labs

[**Rivok Labs**](https://rivoklabs.com) builds computational intelligence and automation
tools, with a particular focus on Hebrew and other right-to-left languages that
mainstream tooling handles badly.

We released this because there was no open-source Hebrew OCR with a commercial-friendly
licence that held up on real documents. If it is useful to you, or if it fails on your
documents, we would like to hear about it.

- **Web:** [rivoklabs.com](https://rivoklabs.com)
- **Contact:** [ronen@rivoklabs.com](mailto:ronen@rivoklabs.com)
- **Issues and discussions:** on this repository

## Citing this work

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22163990.svg)](https://doi.org/10.5281/zenodo.22163990)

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

Apache-2.0 (code and model weights). The recognizers are finetuned from
PaddleOCR models (also Apache-2.0); see [NOTICE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/NOTICE). See [LICENSE](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/LICENSE).

If you use it, a credit or a link back to this repository is appreciated.
