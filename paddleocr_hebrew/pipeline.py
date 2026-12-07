"""Hebrew OCR pipeline — word-DET + SVTRv2 Plan-E cascade (the flagship page path).

image/PDF -> word detector (mobile DBNet) -> crops -> Plan-E cascade recognizer
(SVTRv2 CTC fast path + script-gated NRTR fallback) -> reading-order assembly ->
Hebrew post-processing (gershayim canon + geresh<-yod repair).

This is the page pipeline the benchmark uses: word-level detection + single-pass
recognition (the recognizer reads each word crop once; no sliding window). On the
71-page GCV-anchored eval it scores 7.56% page-CER, ahead of a Hebrew-finetuned
line detector (10.36%) and Tesseract (14.20%).

Output is a dict of recognized LINES (logical Unicode order — apply python-bidi
get_display() only when rendering) plus the underlying word boxes.

    from paddleocr_hebrew import HebrewOCR
    ocr = HebrewOCR(models_dir="hebrew-ocr-models")   # a downloaded HF snapshot
    result = ocr.read("page.png")
    for line in result["lines"]:
        print(line["text"])
"""
import os

import cv2
import numpy as np

from .detect import boxes_from_mask, crop_bbox, det_prob_map, dilate_mask
from .layout import is_upside_down, raw_boxes, xy_cut
from .heb_postprocess import cluster_rows, fix_geresh_yod_text, order_row, row_directions, post_process
from .plan_e_rec import PlanECascade, default_providers


def render_page(path, dpi=150, page=1):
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
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Cannot open image: {path}")
        return img
    raise RuntimeError(f"Unsupported input: {path}")


class HebrewOCR:
    """End-to-end Hebrew page OCR: DBNet detector + Plan-E cascade recognizer.

    Two pipelines, same code + same recognizer, only the detector differs:

      HebrewOCR.word(models_dir)   # DEFAULT, flagship. Word-level detection.
                                   # Faster AND more accurate at page level
                                   # (7.56% page-CER, 4.95 s/page on Jetson).
      HebrewOCR.line(models_dir)   # Line-level detection. Slower + a bit less
                                   # accurate on clean pages (10.36%, 6.33 s), but
                                   # WINS on degraded scans / dense hard layouts
                                   # where word detection over-fragments.

    Or construct directly and pass your own `det` ONNX + thresholds.
    """

    @classmethod
    def word(cls, models_dir, **kw):
        """Flagship word-level pipeline (the default; recommended)."""
        kw.setdefault("det", "word-det/det.onnx")
        kw.setdefault("det_thresh", 0.40)
        kw.setdefault("det_unclip", 1.3)
        return cls(models_dir, **kw)

    @classmethod
    def line(cls, models_dir, **kw):
        """Line-level pipeline — for degraded scans / hard layouts (see class doc)."""
        kw.setdefault("det", "line-det/det.onnx")
        kw.setdefault("det_thresh", 0.30)
        kw.setdefault("det_unclip", 1.8)
        return cls(models_dir, **kw)

    def __init__(self, models_dir, *,
                 det="word-det/det.onnx",
                 ctc="server-svtrv2/ctc.onnx",
                 nrtr_encoder="server-svtrv2/nrtr-encoder.onnx",
                 nrtr_decstep="server-svtrv2/nrtr-decstep.onnx",
                 charset="charset_v2f.txt",
                 providers=None,
                 det_thresh=0.40, det_unclip=1.3, det_max_side=1280,
                 dilate_w=0, dilate_h=0,
                 conf_threshold=0.50, split_long=80, nrtr_on_empty=False,
                 gershayim=True, geresh_yod=True,
                 columns=False, orientation=False, xy_cut_args=None):
        import onnxruntime as ort
        prov = providers or default_providers()

        def mp(rel):
            return rel if os.path.isabs(rel) else os.path.join(models_dir, rel)

        self.det_sess = ort.InferenceSession(mp(det), providers=prov)
        self.det_inp = self.det_sess.get_inputs()[0].name
        self.rec = PlanECascade(mp(ctc), mp(nrtr_encoder), mp(nrtr_decstep),
                                mp(charset), conf_threshold=conf_threshold,
                                providers=prov, split_long=split_long,
                                nrtr_on_empty=nrtr_on_empty)
        self.det_thresh = det_thresh
        self.det_unclip = det_unclip
        self.det_max_side = det_max_side
        self.dilate_w = dilate_w
        self.dilate_h = dilate_h
        self.gershayim = gershayim
        self.geresh_yod = geresh_yod
        # columns: split the page into blocks (layout.xy_cut) and build lines inside each block;
        # orientation: turn the page 180 degrees first when its words read better that way.
        # Both off by default (experimental, 7 Dec 2026).
        self.columns = columns
        self.orientation = orientation
        self.xy_cut_args = dict(xy_cut_args or {})

    def read(self, path, *, page=1, dpi=150, rec_mode="cascade"):
        """Recognize one image or PDF page. Returns {lines, words, meta}."""
        img = render_page(path, dpi=dpi, page=page)
        return self.read_array(img, rec_mode=rec_mode)

    def read_array(self, img_bgr, *, rec_mode="cascade"):
        """Recognize an in-memory BGR image array."""
        prob, scale = det_prob_map(img_bgr, self.det_sess, self.det_inp, self.det_max_side)
        mask = (prob > self.det_thresh).astype(np.uint8) * 255
        rotated = False
        if self.orientation:
            words0 = boxes_from_mask(mask, scale, self.det_unclip)
            if is_upside_down(img_bgr, words0, self.rec):
                img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
                rotated = True
                prob, scale = det_prob_map(img_bgr, self.det_sess, self.det_inp, self.det_max_side)
                mask = (prob > self.det_thresh).astype(np.uint8) * 255
        H, W = mask.shape
        regions = (xy_cut(raw_boxes(mask), W, H, **self.xy_cut_args) if self.columns
                   else [(0, 0, W, H)])

        # boxes per region (dilation, if any, stays inside the region)
        crops, keep, region_of = [], [], []
        for ri, (x1, y1, x2, y2) in enumerate(regions):
            sub = dilate_mask(np.ascontiguousarray(mask[y1:y2, x1:x2]), self.dilate_w, self.dilate_h)
            for bb in boxes_from_mask(sub, scale, self.det_unclip, offset=(x1, y1)):
                c = crop_bbox(img_bgr, bb)
                if c is not None:
                    crops.append(c)
                    keep.append(bb)
                    region_of.append(ri)
        preds = self.rec.rec_crops(crops, mode=rec_mode)

        words, word_region = [], []
        for bb, txt, ri in zip(keep, preds, region_of):
            if self.gershayim:
                txt = post_process(txt)
            if txt.strip():
                words.append({"bbox": list(bb), "text": txt})
                word_region.append(ri)

        # assemble lines in reading order (logical Unicode order), region by region
        lines = []
        for ri in range(len(regions)):
            rwords = [w for w, r in zip(words, word_region) if r == ri]
            if not rwords:
                continue
            rows = cluster_rows(rwords)
            for row, direction in zip(rows, row_directions(rows)):
                ordered = order_row(row, direction)
                text = " ".join(w["text"] for w in ordered).strip()
                if self.geresh_yod:
                    text = fix_geresh_yod_text(text)
                if not text:
                    continue
                xs1 = min(w["bbox"][0] for w in ordered); ys1 = min(w["bbox"][1] for w in ordered)
                xs2 = max(w["bbox"][2] for w in ordered); ys2 = max(w["bbox"][3] for w in ordered)
                lines.append({"text": text, "bbox": [xs1, ys1, xs2, ys2],
                              "n_words": len(ordered), "block": ri})

        return {
            "lines": lines,
            "words": words,
            "meta": {
                "n_words": len(words),
                "n_lines": len(lines),
                "n_nrtr_fallback": self.rec.last_n_fallback,
                "rec_mode": rec_mode,
                "n_blocks": len(regions),
                "rotated_180": rotated,
            },
        }
