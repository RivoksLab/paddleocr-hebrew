# paddleocr-hebrew: results in detail

All figures are in-house evaluation on our own test sets: measured, but vendor-reported and
not independently verified. CER is micro-CER (%), BiDi-normalised on both sides. The full
scorecard, methodology and caveats are in
[eval/EVAL_RESULTS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/eval/EVAL_RESULTS.md);
what we learned is in [docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md).

## Benchmark (headline)

Clean rendered pure-Hebrew (public-domain text, perfect GT), micro-CER:

| Tesseract | SVTRv2 CTC | cascade | SVTRv2 NRTR |
|---:|---:|---:|---:|
| 1.34% | 0.98% | 0.76% | **0.35%** |

Real bilingual Hebrew + Latin (n=233 real crops), micro-CER: Tesseract 16.14% against our
cascade/NRTR 2.33% (about 7 times better).

Page-level (71 pages, GCV-anchored reference text, SVTRv2 cascade held constant), micro-CER:

| word-DET + SVTRv2 | Hebrew line-DET + SVTRv2 | Tesseract |
|---:|---:|---:|
| **7.56%** | 10.36% | 14.20% |

Long Hebrew lines (71–80 characters), read in a single pass: 0.49% CER.

Tesseract narrowly wins clean academic Hebrew but loses badly on real domains (thermal
receipts 26% against ~3%, menus 12% against ~3%). Cross-domain robustness is the edge; see
[docs/FINDINGS.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/FINDINGS.md).

## CTC against attention on mixed-direction lines

A monotonic CTC head deletes Latin and digit runs embedded in right-to-left Hebrew (heb+lat
12.6% CER); an attention head on the same backbone reads them (2.3%). The script-gated
cascade gets NRTR quality at about CTC speed. Write-up in
[docs/techniques.md](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/docs/techniques.md),
together with the host-driven split-ONNX loop that runs the attention decoder on
ONNX-only edge devices (it reproduces Paddle's output exactly).

## Long-line split (0.1.2)

When a crop going to NRTR has a CTC reading of 80 characters or more, the recognizer cuts
it at the emptiest column near its middle, reads each half and joins the two in reading
order. On 1,861 real line crops (production cascade, all lengths), CER went from 8.17% to
7.27%; 109 crops were cut. `word` output does not change.

## INT8 CTC head

`server-svtrv2/ctc.int8.onnx` (20 MB) is within 0.2 CER points of `ctc.onnx` on every slice
of 1,861 real line crops: 10.39% against 10.42% overall.

## Niqqud and decorative fonts

Both measured on the Hebrew-script split of
[GlotOCR-bench](https://github.com/cisnlp/GlotOCR-bench), which renders every sample in a
randomly chosen Google Font.

- Niqqud: 41 of 100 samples carry marks the models cannot emit, so a flawless recogniser
  would still score 12.4% CER there, and 38.9% on the Biblical Hebrew subset alone.
- Fonts: the error distribution is bimodal. 78 of 100 samples land at a median 5.3% CER;
  the other 22 fail outright (above 50% CER), and every one of those is a decorative face.
  The failure rate is flat across languages, so it is driven by the font, not the script.
