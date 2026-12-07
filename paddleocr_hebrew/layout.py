"""Page layout helpers: column blocks (XY-cut) and a 0/180 orientation check.

Both work on the word detector's output, so they add no model:

* `xy_cut` splits the page into blocks along whitespace that runs through a whole region: first
  vertical gutters (columns, right block first for Hebrew), else wide horizontal gaps (top first),
  recursively. Word boxes are then grouped into lines inside each block only, so two columns at
  the same height no longer merge into one row, and line-mode dilation cannot bridge a gutter.
* `is_upside_down` reads a sample of word crops as they are and turned 180 degrees with the CTC
  head and compares the mean confidence.
"""
import cv2
import numpy as np


def raw_boxes(mask, min_area=3):
    """Bounding rects (x1, y1, x2, y2) of a binary mask's blobs, detector scale, no unclip."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        out.append((x, y, x + w, y + h))
    return np.array(out, dtype=np.int32).reshape(-1, 4)


def word_height(boxes):
    """Median height of word-shaped boxes (w >= 1.5h; dots, leaders and single letters would pull it
    down), or of all boxes when fewer than 5 are word-shaped. 0 for no boxes."""
    if len(boxes) == 0:
        return 0.0
    hs = boxes[:, 3] - boxes[:, 1]
    wordlike = hs[(boxes[:, 2] - boxes[:, 0]) >= 1.5 * hs]
    return float(np.median(wordlike if len(wordlike) >= 5 else hs))


def _ink_share(ink, b, xa, xc):
    """Median over the text lines of boxes b (bands of overlapping y-spans) of the share of the
    columns xa..xc that hold any ink in that line."""
    if xc <= xa:
        return 0.0
    bands = []
    for y1, y2 in sorted(set(map(tuple, b[:, [1, 3]].tolist()))):
        if bands and y1 <= bands[-1][1]:
            bands[-1][1] = max(bands[-1][1], y2)
        else:
            bands.append([y1, y2])
    shares = [ink[y1:y2, xa:xc].any(axis=0).mean() for y1, y2 in bands if y2 > y1]
    return float(np.median(shares)) if shares else 0.0


def _gaps(lo, hi, spans, min_gap):
    """Empty stretches inside [lo, hi] between the covered spans, at least min_gap long
    (margins before the first and after the last span are not gaps)."""
    if len(spans) == 0:
        return []
    spans = sorted(spans)
    out, end = [], spans[0][1]
    for a, b in spans[1:]:
        if a - end >= min_gap:
            out.append((end, a))
        end = max(end, b)
    return out


def _low_runs(cov, limit, min_len):
    """Runs of cov <= limit at least min_len long that do not touch either end."""
    low = np.concatenate([[False], cov <= limit, [False]])
    d = np.diff(low.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a, b) for a, b in zip(starts, ends) if b - a >= min_len and a > 0 and b < len(cov)]


def xy_cut(boxes, width, height, v_gap=1.2, v_cover=0.05, h_gap=1.5, min_rows=10, min_boxes=6,
           min_col=8, ink=None, max_ink=0.3):
    """Split a page into blocks in reading order (right-to-left columns, top-to-bottom bands).

    boxes: (N, 4) raw word boxes at detector scale. Returns a list of region rectangles
    (x1, y1, x2, y2) that tile the page; every point of the page falls in exactly one region.
    Sizes are in median word heights. A column gutter is a strip at least `v_gap` wide where
    boxes cover at most `v_cover` of the region's text height (so a heading or a speck across it
    does not hide it, while word spaces that line up over a few lines do not make one); it is
    taken only if each side holds at least `min_boxes` boxes over at least `min_rows` word heights
    and its text (10th to 90th percentile of the box edges) is at least `min_col` word heights wide,
    so a table's number column stays put.
    Boxes spanning the whole gutter (a heading over two columns) are first cut off with
    horizontal cuts. Without a gutter, the region is cut at horizontal gaps of at least `h_gap`.
    The word height is the median over word-shaped boxes (dotted leaders would pull it down).
    Boxes much taller than a word (rules, pictures) and specks are left out of the measurements.
    ink: optional boolean page image at detector scale (dark pixels). When given, a gutter is
    refused if, over the region's text lines, the median share of the gutter's width holding ink
    is at least `max_ink`: the detector finds no boxes for a table of contents' dotted leaders, so
    the gap between an entry and its page number looks empty, but the image is not. A blank
    gutter or one with a thin rule stays well below (measured 0.00-0.20; leaders 0.33-0.73).
    """
    if len(boxes) == 0:
        return [(0, 0, width, height)]
    hs = boxes[:, 3] - boxes[:, 1]
    med = word_height(boxes) or 1.0
    solid = boxes[(hs >= 0.4 * med) & (hs <= 4 * med)]
    if len(solid) == 0:
        return [(0, 0, width, height)]

    def inside(r):
        b = solid
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        return b[(cx >= r[0]) & (cx < r[2]) & (cy >= r[1]) & (cy < r[3])]

    def tall_enough(b):
        return (len(b) >= min_boxes and (b[:, 3].max() - b[:, 1].min()) >= min_rows * med
                and np.percentile(b[:, 2], 90) - np.percentile(b[:, 0], 10) >= min_col * med)

    def h_cuts(r, b, min_gap):
        return [int(round((a + c) / 2)) for a, c in _gaps(r[1], r[3], b[:, [1, 3]].tolist(), min_gap)]

    def split_h(r, ys):
        ys = [r[1]] + sorted(set(ys)) + [r[3]]
        return [(r[0], ys[i], r[2], ys[i + 1]) for i in range(len(ys) - 1) if ys[i + 1] > ys[i]]

    def gutter(r, b):
        """The widest acceptable gutter (x_cut, x_from, x_to) in region r, or None."""
        x0 = int(b[:, 0].min())
        cov = np.zeros(int(b[:, 2].max()) - x0 + 1)
        for x1, y1, x2, y2 in b:
            cov[x1 - x0:x2 - x0] += y2 - y1
        span = b[:, 3].max() - b[:, 1].min()
        for a, c in sorted(_low_runs(cov, v_cover * span, v_gap * med), key=lambda g: g[0] - g[1]):
            x = x0 + (a + c) // 2
            if ink is not None and _ink_share(ink, b, x0 + a, x0 + c) >= max_ink:
                continue
            if tall_enough(inside((r[0], r[1], x, r[3]))) and tall_enough(inside((x, r[1], r[2], r[3]))):
                return x, x0 + a, x0 + c
        return None

    def rec(r, depth=0):
        b = inside(r)
        if len(b) < 2 or depth > 16:
            return [r]
        g = gutter(r, b)
        if g is not None:
            x, a, c = g
            cross = b[(b[:, 0] < a) & (b[:, 2] > c)]          # boxes spanning the whole gutter
            if len(cross):
                # cut the crossing lines off above and below, if full-width gaps allow it
                gaps = h_cuts(r, b, 0.3 * med)
                ys = []
                for y1, y2 in cross[:, [1, 3]]:
                    above = [y for y in gaps if y <= y1]
                    below = [y for y in gaps if y >= y2]
                    ys += ([max(above)] if above else []) + ([min(below)] if below else [])
                parts = split_h(r, ys)
                if len(parts) > 1:
                    return [q for p in parts for q in rec(p, depth + 1)]
            return rec((x, r[1], r[2], r[3]), depth + 1) + rec((r[0], r[1], x, r[3]), depth + 1)
        ys = h_cuts(r, b, h_gap * med)
        if ys:
            return [q for p in split_h(r, ys) for q in rec(p, depth + 1)]
        return [r]

    return rec((0, 0, width, height))


def is_upside_down(img_bgr, boxes, rec, n=24, margin=0.05):
    """True when word crops read with clearly higher CTC confidence turned 180 degrees.

    boxes: (x1, y1, x2, y2) word boxes in image coordinates; the n largest word-shaped ones are used.
    rec: a PlanECascade (its CTC head is used; no NRTR).
    """
    cand = [b for b in boxes if (b[2] - b[0]) >= 1.5 * (b[3] - b[1]) and (b[3] - b[1]) >= 8]
    cand = sorted(cand, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:n]
    if len(cand) < 3:
        return False

    def mean_conf(crops):
        cs = []
        for c in crops:
            out = rec.ctc.run(None, {rec.cin: rec._tensor(c)})[0][0]
            cs.append(rec._ctc_decode_conf(out)[1])
        return float(np.mean(cs))

    crops = [img_bgr[b[1]:b[3], b[0]:b[2]] for b in cand]
    crops = [c for c in crops if c.size]
    up = mean_conf(crops)
    down = mean_conf([cv2.rotate(c, cv2.ROTATE_180) for c in crops])
    return down > up + margin
