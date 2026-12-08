# Changelog

## Unreleased (local branch layout-columns-orientation, 7 Dec 2026)

- **A crop the CTC head reads as nothing stays empty.** It used to go to NRTR (its confidence is
  0), which then made up text for specks, commas and ruled lines: on old-book scans, English
  phrases such as "Children's Nationwide" on pages with no Latin. New `nrtr_on_empty` argument on
  `HebrewOCR` and `PlanECascade` (default False; True restores the old behaviour). On 1,861 real
  line crops the CTC head is empty on one.
- **`columns=True` (off by default):** the page is split into blocks along column gutters and wide
  gaps (`layout.xy_cut`, on the word detector's own boxes; right column first), and lines are
  built inside each block, so two columns at the same height no longer merge into one row.
  Line-mode dilation (`dilate_w`/`dilate_h`) stays inside a block.
- **`orientation=True` (off by default):** a page whose words read with clearly higher CTC
  confidence turned 180 degrees is turned before reading (`layout.is_upside_down`).
- **Fix (columns):** a block border no longer cuts a word in two. Each detector blob now goes whole to
  the block holding its centre (`pipeline._region_masks`). Before, the mask was cropped per block,
  which split words on dense layouts such as invoices.
- **`dilate_scale=(kw, kh)` (off by default):** line-mode dilation sized in median word heights
  instead of pixels (`dilate_w`/`dilate_h`).
- **`split_tall=r` (off by default):** in line mode, a merged blob taller than r times the
  height of its words is cut along its low-ink rows (`detect.split_tall_lines`). On tightly set
  pages, neighbouring lines touch before any dilation, so dilation size alone cannot keep them apart.
- **`xy_cut_args={"ink_check": True}` (off by default):** the column split refuses a gutter whose
  lines are mostly inked across its width: a table of contents' dotted leaders, which the
  detector does not box. A blank gutter or one with a thin rule is unaffected.
- **`HebrewOCR.word(models_dir, layout="book")`:** a preset (`pipeline.LAYOUTS`) that turns on
  `columns`, `dilate_scale=(3, 0.1)`, `split_tall=1.6` and the ink check together. Chosen on
  tuning pages of old printed books; held-out books gain, modern one-column pages do not, so the
  plain default stays word by word. `orientation` is not part of it. Arguments passed explicitly
  win over the preset; an unknown layout raises ValueError.
- `detect.py`: `det_prob_map`, `boxes_from_mask` and `dilate_mask` split out of `detect_words`
  (same output). Result `meta` gains `n_blocks` and `rotated_180`; each line gains `block`.

## 0.1.2

- **Long lines are cut in two before NRTR reads them.** NRTR was trained on lines of up to
  80 characters and loses its place on longer ones. A crop going to NRTR whose CTC reading is
  80 characters or more is now cut at the emptiest column in its middle 30–70%, each half is
  read on its own (cut again if still long, up to 3 levels), and the texts are joined in
  reading order (right half first on Hebrew lines). On 1,861 real line crops (production
  cascade) CER went from 8.17% to 7.27%, with no category worse:

  | slice | before | after |
  |---|---:|---:|
  | Hebrew + numbers | 6.22 | 4.33 |
  | Hebrew + English | 14.40 | 13.53 |
  | English + numbers | 3.98 | 2.82 |
  | English only | 2.66 | 2.04 |
  | Hebrew only | 2.14 | 2.14 |
  | numbers only | 26.70 | 26.70 |
  | **all** | **8.17** | **7.27** |

  Only line-level reading changes (`HebrewOCR.line`, or long crops passed to
  `PlanECascade.rec_crops`); word crops are never that long. New `split_long` argument on
  `HebrewOCR` and `PlanECascade` (default 80; 0 turns it off) and `PlanECascade.last_n_split`.
- First unit tests: `python -m unittest discover -s tests`.

Earlier versions: see the git history.
