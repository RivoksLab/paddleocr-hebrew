"""Read text lines with a print-order recognizer (v2): cut long lines, read the pieces, join.

A line much wider than the recognizer was trained for loses letters when it is squeezed to fit.
`cut_line` cuts it in the empty space between words, `LineReader` reads the pieces, puts them
together from left to right as printed, and only then turns the whole line into reading order. (A
piece on its own may start in the other direction, so pieces must not be turned one by one.)

    reader = LineReader("ctc.onnx", "charset.txt")
    reader.read(crops)                  # list of BGR line pictures -> list of texts
"""
import math

import cv2
import numpy as np

from .bidi import reading

HEIGHT = 48                             # the recognizer's input height
MIN_WIDTH, MAX_WIDTH = 32, 1280         # a short line keeps its own width: widening it to 320 read no better
CUT_RATIO = 25.0                        # a piece is at most this many times as wide as high


def _ink(picture):
    """How far each pixel is from the background (the median), so light text on dark works too."""
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) if picture.ndim == 3 else picture
    gray = gray.astype(np.float32)
    return np.abs(gray - np.median(gray))


def cut_line(picture, ratio=CUT_RATIO):
    """Pieces of a line picture, left to right; put side by side they give the picture back.

    A line up to `ratio` times as wide as high stays whole. A longer one is cut into equal parts,
    each cut moved to the widest empty gap nearby. Without a gap there, the cut stays in place.
    """
    h, w = picture.shape[:2]
    parts = math.ceil(w / (ratio * h))
    if parts < 2:
        return [picture]
    ink = _ink(picture)
    dark = ink > 0.35 * max(20.0, float(ink.max()))
    # A printed rule under (or over) the line would fill every gap. No word has a run of ink this long.
    rule = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 3 * h), np.uint8)) > 0
    empty = (dark & ~rule).sum(axis=0) <= 0.02 * h
    edges = np.flatnonzero(np.diff(np.r_[0, empty.astype(np.int8), 0]))
    gaps = list(zip(edges[::2], edges[1::2]))
    reach = 0.22 * w / parts            # how far a cut may move from its even place
    cuts = [0]
    for i in range(1, parts):
        even = i * w / parts
        best = None
        for a, b in gaps:
            a, b = max(a, even - reach), min(b, even + reach)
            if b > a:
                middle = (a + b) / 2
                value = (b - a) - 0.15 * h * abs(middle - even) / reach
                if best is None or value > best[0]:
                    best = (value, middle)
        cuts.append(int(best[1] if best else even))
    return [picture[:, a:b] for a, b in zip(cuts, cuts[1:] + [w]) if b - a > 1]


def join_pieces(texts):
    """Print-order texts of a line's pieces, left to right -> the line in reading order."""
    return reading(" ".join(t.strip() for t in texts if t.strip()))


class LineReader:
    """Main head (CTC) of a print-order recognizer. Its text comes back in reading order."""

    def __init__(self, model, charset, providers=None, threads=0, batch_size=8, cut_ratio=CUT_RATIO):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        if providers is None:
            have = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have]
        self.net = ort.InferenceSession(str(model), options, providers=providers)
        self.input = self.net.get_inputs()[0].name
        with open(charset, encoding="utf-8") as f:
            self.chars = [""] + f.read().splitlines() + [" "]       # class 0 is "no letter here"
        self.batch_size, self.cut_ratio = batch_size, cut_ratio

    def _input(self, picture):
        h, w = picture.shape[:2]
        if picture.ndim == 2:
            picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
        inner = min(MAX_WIDTH, max(1, math.ceil(HEIGHT * w / h)))
        width = min(MAX_WIDTH, max(MIN_WIDTH, math.ceil(inner / 16) * 16))
        small = cv2.resize(picture[..., :3], (inner, HEIGHT)).astype(np.float32) / 127.5 - 1
        out = np.ones((3, HEIGHT, width), np.float32)              # white, like most paper
        out[:, :, :inner] = small.transpose(2, 0, 1)
        return out

    def _text(self, scores):
        best = scores.argmax(axis=-1)
        keep = (best > 0) & (best != np.r_[-1, best[:-1]])
        return "".join(self.chars[i] for i in best[keep] if i < len(self.chars))

    def read_pieces(self, pictures):
        """Print-order text of each picture as it is: no cutting, no reordering."""
        inputs = {}
        for i, p in enumerate(pictures):
            if p is not None and min(p.shape[:2]) >= 2:
                inputs[i] = self._input(p)
        texts, by_width = [""] * len(pictures), {}
        for i, x in inputs.items():
            by_width.setdefault(x.shape[2], []).append(i)
        for same in by_width.values():
            for k in range(0, len(same), self.batch_size):
                batch = same[k:k + self.batch_size]
                scores = self.net.run(None, {self.input: np.stack([inputs[i] for i in batch])})[0]
                for i, s in zip(batch, scores):
                    texts[i] = self._text(s)
        return texts

    def read(self, pictures):
        """Text of each line picture, in reading order; long lines are cut and joined."""
        lines = [cut_line(p, self.cut_ratio) if p is not None and min(p.shape[:2]) >= 2 else []
                 for p in pictures]
        texts = iter(self.read_pieces([piece for pieces in lines for piece in pieces]))
        return [join_pieces([next(texts) for _ in pieces]) for pieces in lines]
