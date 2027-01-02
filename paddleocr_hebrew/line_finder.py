"""Finds the lines of a page and puts them in Hebrew reading order.

The detector is PaddleOCR's official PP-OCRv5_mobile_det (Apache-2.0), used as it is. Its output is
turned into boxes the way PaddleOCR describes for this kind of net (DB): threshold, smallest rotated
rectangle, mean score, widening. Needs numpy, opencv and onnxruntime only.
"""
import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # PaddleOCR's values for this model, on B, G, R
_STD = np.array([0.229, 0.224, 0.225], np.float32)

# Joining the pieces of a broken line; all sizes are in line heights.
WORD_GAP = 0.55         # empty space that still counts as a gap between words
WIDE_SPACE = 0.45       # a space this wide inside a piece shows that the font has wide spaces
OWN_SPACES = 1.5        # with such a font, a gap up to this many times its own spaces is a word gap
LARGEST_GAP = 1.1       # but never more than this
SAME_SIZE = 1.6         # largest ratio between the heights of two pieces of one line
SAME_BASE = 0.25        # largest step between their middle lines

# Splitting a page into blocks: smallest empty band across the page, smallest empty column.
BAND, COLUMN = 0.6, 0.1


def _gray(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float32)


def _length(vector):
    return float(np.linalg.norm(vector))


def corners(points):
    """Four points as top left, top right, bottom right, bottom left."""
    points = points[np.argsort(points[:, 0])]
    left = points[:2][np.argsort(points[:2, 1])]
    right = points[2:][np.argsort(points[2:, 1])]
    return np.array([left[0], right[0], right[1], left[1]], np.float32)


def _line(quad, score):
    x, y = quad[:, 0], quad[:, 1]
    return {"quad": quad, "bbox": [float(x.min()), float(y.min()), float(x.max()), float(y.max())],
            "score": score}


def crop(image, quad, turned=False):
    """The line, straightened. turned: the page lies on its side."""
    def side(edges):
        return max(2, int(round(max(np.linalg.norm(quad[i] - quad[j]) for i, j in edges))))
    w, h = side(((0, 1), (3, 2))), side(((0, 3), (1, 2)))
    target = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    out = cv2.warpPerspective(image, cv2.getPerspectiveTransform(quad, target), (w, h),
                              flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return np.rot90(out).copy() if turned and h > w else out


class LineFinder:
    """find(image) gives [{"quad", "bbox", "score"}], in no particular order."""

    def __init__(self, model, providers=None, threads=0, pixel=0.3, score=0.6, widen=1.5):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model), options,
                                        providers=list(providers or ["CPUExecutionProvider"]))
        self.input = self.net.get_inputs()[0].name
        self.pixel, self.score, self.widen = pixel, score, widen

    def _map(self, image):
        h, w = image.shape[:2]
        side = 1920 if max(h, w) > 960 else 960
        scale = min(1.0, side / max(h, w))
        nh, nw = (max(32, round(n * scale / 32) * 32) for n in (h, w))
        how = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        x = cv2.resize(image, (nw, nh), interpolation=how).astype(np.float32) / 255
        x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
        return self.net.run(None, {self.input: x})[0][0, 0]

    def find(self, image):
        h, w = image.shape[:2]
        found = self._map(image)
        back = np.array([w / found.shape[1], h / found.shape[0]], np.float32)
        shapes = cv2.findContours((found > self.pixel).astype(np.uint8), cv2.RETR_LIST,
                                  cv2.CHAIN_APPROX_SIMPLE)[0]
        out = []
        for shape in shapes:
            centre, (a, b), angle = cv2.minAreaRect(shape)
            if min(a, b) < 3:
                continue
            x, y, bw, bh = cv2.boundingRect(shape)
            mask = np.zeros((bh, bw), np.uint8)
            cv2.drawContours(mask, [shape - [x, y]], -1, 1, -1)
            score = float(found[y:y + bh, x:x + bw][mask > 0].mean())
            if score < self.score:
                continue
            # The net marks only the core of a line: widen each side by area x ratio / perimeter.
            d = a * b * self.widen / (2 * (a + b))
            quad = corners(cv2.boxPoints((centre, (a + 2 * d, b + 2 * d), angle)) * back)
            quad[:, 0] = quad[:, 0].clip(0, w)
            quad[:, 1] = quad[:, 1].clip(0, h)
            out.append(_line(quad, score))
        return out


def on_its_side(lines):
    """True when most lines are higher than wide."""
    if not lines:
        return False
    return float(np.median([_length(q[0] - q[3]) / max(1.0, _length(q[0] - q[1]))
                            for q in (line["quad"] for line in lines)])) > 1


# Joining the pieces of a line that the detector broke between two words

def _ruled(faint, h, near):
    """A ruled line, a little tilted or not, stands between the pieces. Unlike a letter, it runs on
    above and below the text."""
    height, width = faint.shape
    wide = max(3, int(0.12 * h) | 1)
    faint = cv2.dilate(faint.astype(np.uint8), np.ones((1, wide), np.uint8)).astype(np.float32)
    for lean in (0, -0.04, 0.04, -0.08, 0.08):
        view = faint
        if lean:
            shear = np.float32([[1, lean, -lean * height / 2], [0, 1, 0]])
            view = cv2.warpAffine(faint, shear, (width, height), flags=cv2.INTER_NEAREST)
        if view[:, near].mean(0).max(initial=0) > 0.95:
            return True
    return False


def _word_gap(image, a, b):
    """Empty space between the ink of piece a and piece b to its right, in line heights.
    None when they can't be one line."""
    ha, hb = (float(np.linalg.norm(q[0] - q[3]) + np.linalg.norm(q[1] - q[2])) / 2 for q in (a, b))
    h = min(ha, hb)
    between = b[0][0] - a[1][0]
    if (max(ha, hb) > SAME_SIZE * h or between > h or between < -0.8 * h
            or b[1][0] - a[1][0] < 0.3 * h or b[0][0] - a[0][0] < 0.3 * h):
        return None
    along = (a[1] + a[2] - a[0] - a[3]) / 2
    n = max(1.0, _length(along))
    along = along / n if n > 2 * h else np.array([1.0, 0.0])
    step = (b[0] + b[3] - a[1] - a[2]) / 2
    if abs(float(along[0] * step[1] - along[1] * step[0])) > SAME_BASE * h:
        return None

    # a straight strip over both pieces, half as high again as the line
    start, end = (a[0] + a[3]) / 2, (b[1] + b[2]) / 2
    along = (end - start) / max(1.0, _length(end - start))
    up = np.array([-along[1], along[0]]) * 0.75 * h
    strip = _gray(crop(image, np.array([start - up, end - up, end + up, start + up], np.float32)))
    height, width = strip.shape[:2]
    lo, hi = sorted(float(((e[0] + e[1]) / 2 - start) @ along) for e in ((a[1], a[2]), (b[0], b[3])))
    lo, hi = max(0, int(lo - h)), min(width, int(hi + h) + 1)
    ink = np.abs(strip - np.median(strip[int(height / 6):int(height * 5 / 6)]))
    faint = (ink > 0.12 * max(40, ink.max()))[:, lo:hi]
    dark = (ink > 0.35 * max(20, ink.max()))[:, lo:hi]
    if _ruled(faint, h, slice(max(0, int(0.7 * h)), dark.shape[1] - int(0.7 * h))):
        return None
    share = dark[int(0.25 * height):max(1, int(0.75 * height))].mean(0)
    edges = np.flatnonzero(np.diff(np.r_[0, (share <= 0.02).astype(np.int8), 0]))
    return max((y - x for x, y in zip(edges[::2], edges[1::2])), default=0) / h


def _wide_spaces(image, quad):
    """The wide empty spaces inside one piece, in line heights."""
    picture = crop(image, quad)
    h, w = picture.shape[:2]
    if w < 2 * h:
        return []
    gray = _gray(picture)
    ink = np.abs(gray - np.median(gray))
    dark = ink > 0.35 * max(20, ink.max())
    used = np.flatnonzero(dark[int(0.12 * h):max(1, int(0.88 * h))].mean(0) > 0.02)
    return [float(x - 1) / h for x in np.diff(used) if x - 1 >= WIDE_SPACE * h]


def _around(quads):
    """One rectangle around the pieces, along the line from the first to the last."""
    points = np.concatenate(quads)
    along = (quads[-1][1] + quads[-1][2] - quads[0][0] - quads[0][3]) / 2
    along = along / max(1.0, _length(along))
    down = np.array([-along[1], along[0]])
    x, y = points @ along, points @ down
    ends = ((x.min(), y.min()), (x.max(), y.min()), (x.max(), y.max()), (x.min(), y.max()))
    return np.array([along * a + down * b for a, b in ends], np.float32)


def join_broken(image, lines):
    """Pieces on one baseline with no more than a word gap between them become one line again.

    Wider gaps, as between table columns, stay. A typewriter font has wide spaces everywhere: where
    the pieces, or most lines of the page, have such spaces inside, a wider gap counts too.
    """
    lines = sorted(lines, key=lambda line: line["bbox"][0])
    inside = [_wide_spaces(image, line["quad"]) for line in lines]
    long = sum(x1 - x0 > 4 * (y1 - y0) for x0, y0, x1, y1 in (line["bbox"] for line in lines))
    every = [s for spaces in inside for s in spaces]
    usual = float(np.median(every)) if every and sum(map(bool, inside)) > 0.5 * long else 0
    left_of = {}
    for i, a in enumerate(lines):
        best = None
        ax0, ay0, ax1, ay1 = a["bbox"]
        for j, b in enumerate(lines):
            bx0, by0, bx1, by1 = b["bbox"]
            if (i == j or bx0 + bx1 <= ax0 + ax1
                    or min(ay1, by1) - max(ay0, by0) < 0.5 * min(ay1 - ay0, by1 - by0)):
                continue
            gap = _word_gap(image, a["quad"], b["quad"])
            own = inside[i] + inside[j]
            own = float(np.median(own)) if len(own) > 1 else usual
            if (gap is not None and gap <= max(WORD_GAP, min(LARGEST_GAP, OWN_SPACES * own))
                    and (best is None or bx0 < lines[best]["bbox"][0])):
                best = j
        if best is not None:
            left_of[best] = i
    right_of = {i: j for j, i in sorted(left_of.items())}
    out = []
    for j, line in enumerate(lines):
        if j in left_of:
            continue
        chain = [j]
        while chain[-1] in right_of:
            chain.append(right_of[chain[-1]])
        if len(chain) > 1:
            line = _line(_around([lines[c]["quad"] for c in chain]),
                         min(lines[c]["score"] for c in chain))
        out.append(line)
    return out


# Reading order

def _widest_gap(boxes, items, lo, hi):
    spans = sorted((boxes[i][lo], boxes[i][hi]) for i in items)
    end, best = spans[0][1], (0, 0)
    for a, b in spans[1:]:
        best = max(best, (a - end, (a + end) / 2))
        end = max(end, b)
    return best


def _rows(boxes, items):
    """Rows from top to bottom, each from right to left."""
    rows = []
    for i in sorted(items, key=lambda i: boxes[i][1] + boxes[i][3]):
        middle, last = (boxes[i][1] + boxes[i][3]) / 2, rows[-1] if rows else []

        def beside(j):
            shared = min(boxes[i][2], boxes[j][2]) - max(boxes[i][0], boxes[j][0])
            return shared < 0.5 * min(boxes[i][2] - boxes[i][0], boxes[j][2] - boxes[j][0])
        if last and middle < np.mean([boxes[j][3] for j in last]) and all(map(beside, last)):
            last.append(i)
        else:
            rows.append([i])
    return [sorted(row, key=lambda i: -(boxes[i][0] + boxes[i][2])) for row in rows]


def reading_rows(boxes):
    """Reading order of a Hebrew page: a list of rows, each a list of box numbers.

    The page is split at its widest empty band, else at its widest empty column (right part first),
    again and again. What can't be split is read row by row, from right to left.
    """
    if not boxes:
        return []
    boxes = np.asarray(boxes, np.float32)
    height = float(np.median(boxes[:, 3] - boxes[:, 1])) or 1.0

    def split(items):
        if len(items) > 1:
            for lo, hi, least in ((1, 3, BAND), (0, 2, COLUMN)):
                gap, at = _widest_gap(boxes, items, lo, hi)
                if gap > least * height:
                    before = [i for i in items if boxes[i][lo] + boxes[i][hi] < 2 * at]
                    after = [i for i in items if boxes[i][lo] + boxes[i][hi] >= 2 * at]
                    return split(before) + split(after) if lo else split(after) + split(before)
        return _rows(boxes, items) if len(items) > 1 else [items]
    return split(list(range(len(boxes))))


def page_lines(image, finder):
    """The lines of a page in reading order: [{"quad", "bbox", "score", "row", "picture"}].

    A page that lies on its side is read as it lies; its broken lines aren't joined.
    """
    lines = finder.find(image)
    turned = on_its_side(lines)
    if turned:
        width = image.shape[1]
        boxes = [[y0, width - x1, y1, width - x0] for x0, y0, x1, y1 in (n["bbox"] for n in lines)]
    else:
        lines = join_broken(image, lines)
        boxes = [line["bbox"] for line in lines]
    return [dict(lines[i], row=n, picture=crop(image, lines[i]["quad"], turned))
            for n, row in enumerate(reading_rows(boxes)) for i in row]
