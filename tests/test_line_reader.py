"""Cutting and joining of long lines, and print order to reading order. No models needed.

    python -m unittest discover -s tests
"""
import unittest

import numpy as np

from paddleocr_hebrew.bidi import display, reading
from paddleocr_hebrew.line_reader import LineReader, cut_line, join_pieces


def words(width, height=40, word=60, gap=20, dark=True):
    paper, ink = (255, 0) if dark else (0, 255)
    im = np.full((height, width, 3), paper, np.uint8)
    for x in range(10, width - word - 10, word + gap):
        im[8:32, x:x + word] = ink
    return im


class Cut(unittest.TestCase):
    def check(self, im, parts):
        pieces = cut_line(im)
        self.assertEqual(len(pieces), parts)
        np.testing.assert_array_equal(np.hstack(pieces), im)        # nothing lost, nothing twice
        return pieces

    def test_short_line_stays_whole(self):
        self.check(words(1000), 1)

    def test_cuts_fall_between_words(self):
        for dark in (True, False):
            for left, right in zip(*(lambda p: (p, p[1:]))(self.check(words(3000, dark=dark), 3))):
                paper = 255 if dark else 0
                self.assertTrue((left[:, -1] == paper).all() and (right[:, 0] == paper).all())

    def test_printed_rule_does_not_hide_the_gaps(self):
        plain, ruled = words(3000), words(3000)
        ruled[36:38] = 0
        self.assertEqual([p.shape for p in cut_line(ruled)], [p.shape for p in cut_line(plain)])

    def test_gray_picture(self):
        self.check(words(3000)[..., 0], 3)

    def test_no_gap_or_empty_picture(self):
        self.check(np.zeros((40, 3000, 3), np.uint8), 3)
        solid = np.full((40, 3000, 3), 255, np.uint8)
        solid[10:30] = 0
        self.check(solid, 3)

    def test_tiny_height(self):
        self.assertGreater(len(cut_line(np.full((2, 200, 3), 255, np.uint8))), 1)


class Join(unittest.TestCase):
    CASES = [                                                       # pieces as printed, left to right
        (["03-5551234 'לט ,Haifa Port", "תרבח"], "חברת Haifa Port, טל' 03-5551234"),
        (["18% מ\"עמ", "A4 ריינ 250"], "250 נייר A4 מע\"מ 18%"),
        (["12.50", "USB-C (2 'חי) לבכ"], "כבל (יח' 2) USB-C 12.50"),
        (["Invoice No.", "2024/117"], "Invoice No. 2024/117"),      # no Hebrew: left piece first
        (["Port", "הפיח"], "חיפה Port"),                            # a piece without Hebrew
        (["", "םולש", " "], "שלום"),
        ([], ""),
    ]

    def test_cases(self):
        for pieces, want in self.CASES:
            self.assertEqual(join_pieces(pieces), want)

    def test_back_and_forth(self):
        for t in ("סה\"כ לתשלום: 1,234.50 ₪ (כולל מע\"מ)", "ראו View (גרסה 2.1) בעמ' 5-7", "a < b ≤ c"):
            self.assertEqual(reading(display(t, any("א" <= c <= "ת" for c in t))), t)


class Net:
    """Stands in for the model: every picture 'reads' as its own mean gray, once."""

    def __init__(self):
        self.shapes = []

    def run(self, _, feed):
        x = feed["x"]
        self.shapes.append(x.shape)
        out = np.zeros((len(x), 5, 4), np.float32)
        out[:, :, 0] = 1
        for i, p in enumerate(x):
            out[i, 1:3, 1 + int(p[0, 24, 5] > 0)] = 2               # two frames, one letter
        return [out]


class Reader(unittest.TestCase):
    def reader(self):
        r = LineReader.__new__(LineReader)
        r.net, r.input, r.chars, r.batch_size, r.cut_ratio = Net(), "x", ["", "A", "B", " "], 8, 25.0
        return r

    def test_pieces_in_print_order_and_batches(self):
        r = self.reader()
        long = np.zeros((40, 1900, 3), np.uint8)
        long[:, 950:] = 255                                         # left half dark, right half light
        small = np.full((40, 100, 3), 255, np.uint8)
        self.assertEqual(r.read([small, long, None, small]), ["B", "A B", "", "B"])
        self.assertTrue(all(s[2] == 48 and 32 <= s[3] <= 1280 for s in r.net.shapes))


if __name__ == "__main__":
    unittest.main()
