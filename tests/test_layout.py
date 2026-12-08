"""Column blocks (layout.xy_cut) and the empty-CTC guard (PlanECascade nrtr_on_empty).

No models needed.

    python -m unittest discover -s tests
"""
import unittest

import numpy as np

from paddleocr_hebrew.layout import xy_cut
from paddleocr_hebrew.plan_e_rec import PlanECascade

H = 20          # word height
LINE = 32       # line pitch


def column(x1, x2, top, n_lines, word_w=60, space=12):
    """Word boxes of a justified column: n_lines lines of words between x1 and x2."""
    out = []
    for i in range(n_lines):
        y = top + i * LINE
        x = x2
        k = i % 3                              # shift words per line so spaces don't line up
        x -= k * 7
        while x - word_w >= x1:
            out.append((x - word_w, y, x, y + H))
            x -= word_w + space
    return out


def contains(region, box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx < region[2] and region[1] <= cy < region[3]


def region_of(regions, box):
    hits = [i for i, r in enumerate(regions) if contains(r, box)]
    assert len(hits) == 1, hits
    return hits[0]


class XYCut(unittest.TestCase):
    def test_single_column_is_one_block(self):
        b = np.array(column(20, 580, 20, 20))
        self.assertEqual(xy_cut(b, 600, 700), [(0, 0, 600, 700)])

    def test_two_columns_right_first(self):
        right, left = column(320, 580, 20, 20), column(20, 280, 20, 20)
        regions = xy_cut(np.array(right + left), 600, 700)
        self.assertEqual(len(regions), 2)
        self.assertTrue(all(region_of(regions, b) == 0 for b in right))
        self.assertTrue(all(region_of(regions, b) == 1 for b in left))

    def test_heading_over_two_columns(self):
        heading = column(20, 580, 20, 1)
        right, left = column(320, 580, 90, 18), column(20, 280, 90, 18)
        regions = xy_cut(np.array(heading + right + left), 600, 700)
        order = [region_of(regions, b[0]) for b in (heading, right, left)]
        self.assertEqual(order, sorted(order))
        self.assertEqual(len(set(order)), 3)

    def test_aligned_spaces_on_two_lines_are_not_a_gutter(self):
        # two short lines whose word spaces line up exactly
        b = [(x, y, x + 60, y + H) for y in (20, 52) for x in (20, 100, 180, 260)]
        self.assertEqual(len(xy_cut(np.array(b), 340, 100)), 1)

    def test_regions_tile_the_page(self):
        right, left = column(320, 580, 90, 18), column(20, 280, 90, 18)
        regions = xy_cut(np.array(column(20, 580, 20, 1) + right + left), 600, 700)
        area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in regions)
        self.assertEqual(area, 600 * 700)

    def test_no_boxes(self):
        self.assertEqual(xy_cut(np.zeros((0, 4), int), 600, 700), [(0, 0, 600, 700)])


class _Ctc:
    def run(self, _, feeds):
        return [next(iter(feeds.values()))]


class GuardStub(PlanECascade):
    """CTC reads a white crop as nothing and anything else as 'שלום'; NRTR invents English."""

    def __init__(self, nrtr_on_empty=False):
        self.ctc, self.cin = _Ctc(), "x"
        self.max_w, self.batch_size, self.conf_threshold = 1280, 16, 0.5
        self.split_long, self.nrtr_on_empty = 80, nrtr_on_empty
        self.last_n_fallback = self.last_n_split = 0
        self.nrtr_calls = 0

    def _ctc_decode_conf(self, logits):
        return ("", 0.0) if logits.min() > 0.99 else ("שלום", 0.9)

    def _nrtr_read(self, crop, tensor, ctc_text, level=0):
        self.nrtr_calls += 1
        return "Children's Nationwide"


def crop(white):
    img = np.full((40, 120, 3), 255, np.uint8)
    if not white:
        img[10:30, 10:110] = 0
    return img


class EmptyCtcGuard(unittest.TestCase):
    def test_empty_ctc_stays_empty(self):
        s = GuardStub()
        self.assertEqual(s.rec_crops([crop(True), crop(False)]), ["", "שלום"])
        self.assertEqual(s.nrtr_calls, 0)

    def test_old_behaviour_on_request(self):
        s = GuardStub(nrtr_on_empty=True)
        self.assertEqual(s.rec_crops([crop(True), crop(False)]), ["Children's Nationwide", "שלום"])
        self.assertEqual(s.nrtr_calls, 1)

    def test_nrtr_mode_unchanged(self):
        s = GuardStub()
        self.assertEqual(s.rec_crops([crop(True)], mode="nrtr"), ["Children's Nationwide"])


class SplitTallLines(unittest.TestCase):
    @staticmethod
    def page(touch):
        """Two lines of 'words' (10 px tall, 6 px apart); `touch` adds an ascender joining them."""
        m = np.zeros((60, 200), np.uint8)
        for y in (10, 26):
            for x in range(10, 190, 30):
                m[y:y + 10, x:x + 24] = 255
        if touch:
            m[20:26, 50:52] = 255
        return m

    def blobs(self, m):
        from paddleocr_hebrew.layout import raw_boxes
        return raw_boxes(m)

    def test_touching_lines_are_cut(self):
        from paddleocr_hebrew.detect import dilate_mask, split_tall_lines
        m = self.page(touch=True)
        d = dilate_mask(m, 12, 1)
        self.assertEqual(len(self.blobs(d)), 1)
        self.assertEqual(len(self.blobs(split_tall_lines(d, m))), 2)

    def test_single_line_untouched(self):
        from paddleocr_hebrew.detect import dilate_mask, split_tall_lines
        m = self.page(touch=False)
        m[26:] = 0
        d = dilate_mask(m, 12, 1)
        self.assertTrue(np.array_equal(split_tall_lines(d, m), d))


class LayoutPreset(unittest.TestCase):
    def test_none_leaves_arguments_alone(self):
        from paddleocr_hebrew.pipeline import _apply_layout
        self.assertEqual(_apply_layout(None, {"columns": False}), {"columns": False})

    def test_book_fills_defaults(self):
        from paddleocr_hebrew.pipeline import _apply_layout
        kw = _apply_layout("book", {})
        self.assertTrue(kw["columns"])
        self.assertEqual(kw["dilate_scale"], (3, 0.1))
        self.assertEqual(kw["split_tall"], 1.6)
        self.assertEqual(kw["xy_cut_args"], {"ink_check": True})
        self.assertNotIn("orientation", kw)

    def test_caller_wins(self):
        from paddleocr_hebrew.pipeline import _apply_layout
        kw = _apply_layout("book", {"columns": False, "xy_cut_args": {"v_gap": 2.0}})
        self.assertFalse(kw["columns"])
        self.assertEqual(kw["xy_cut_args"], {"ink_check": True, "v_gap": 2.0})
        kw = _apply_layout("book", {"xy_cut_args": {"ink_check": False}})
        self.assertEqual(kw["xy_cut_args"], {"ink_check": False})

    def test_preset_not_shared(self):
        from paddleocr_hebrew.pipeline import LAYOUTS, _apply_layout
        _apply_layout("book", {})["xy_cut_args"]["ink_check"] = False
        self.assertTrue(LAYOUTS["book"]["xy_cut_args"]["ink_check"])

    def test_unknown_layout(self):
        from paddleocr_hebrew.pipeline import _apply_layout
        with self.assertRaises(ValueError):
            _apply_layout("newspaper", {})


if __name__ == "__main__":
    unittest.main()
