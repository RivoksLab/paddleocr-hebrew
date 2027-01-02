"""Checks of the page route that need no model file."""
import unittest

import cv2
import numpy as np

from paddleocr_hebrew import line_finder as F
from paddleocr_hebrew.page_reader import PageReader


def flat(boxes):
    return [i for row in F.reading_rows(boxes) for i in row]


def line(x0, y0, x1, y1):
    return F._line(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), 0.9)


def page(*words):
    """White page with rows of upright strokes standing in for words."""
    image = np.full((200, 900, 3), 255, np.uint8)
    for x0, y0, x1, y1 in words:
        for x in range(x0 + 4, x1 - 6, 10):
            cv2.rectangle(image, (x, y0 + 6), (x + 2, y1 - 6), (0, 0, 0), -1)
    return image


class Order(unittest.TestCase):
    def test_heading_then_right_column_first(self):
        boxes = [[100, 0, 900, 40], [520, 80, 900, 110], [520, 120, 900, 150],
                 [100, 80, 480, 110], [100, 120, 480, 150]]
        self.assertEqual(flat(boxes), [0, 1, 2, 3, 4])

    def test_uneven_row_reads_right_to_left(self):
        self.assertEqual(flat([[0, 3, 99, 33], [101, 0, 200, 30], [202, 2, 300, 32]]), [2, 1, 0])

    def test_empty_page(self):
        self.assertEqual(F.reading_rows([]), [])


class Joining(unittest.TestCase):
    a, near, far = (100, 50, 300, 90), (305, 50, 500, 90), (400, 50, 600, 90)

    def test_word_gap_is_joined(self):
        out = F.join_broken(page(self.a, self.near), [line(*self.near), line(*self.a)])
        self.assertEqual([n["bbox"] for n in out], [[100, 50, 500, 90]])

    def test_column_gap_stays(self):
        self.assertEqual(len(F.join_broken(page(self.a, self.far), [line(*self.a), line(*self.far)])), 2)

    def test_ruled_line_between_stays(self):
        image = page(self.a, self.near)
        cv2.line(image, (302, 0), (302, 199), (0, 0, 0), 2)
        self.assertEqual(len(F.join_broken(image, [line(*self.a), line(*self.near)])), 2)


class Page(unittest.TestCase):
    def reader(self, lines):
        ocr = PageReader.__new__(PageReader)
        ocr.finder = type("Finder", (), {"find": lambda self, image: lines})()
        ocr.reader = type("Reader", (), {"read": lambda self, p: [f"{x.shape[1]}x{x.shape[0]}" for x in p]})()
        return ocr

    def test_lines_in_order(self):
        out = self.reader([line(100, 120, 400, 160), line(100, 20, 300, 60)]).read_array(page())
        self.assertEqual(out["text"], "200x40\n300x40")
        self.assertEqual(out["lines"][0]["bbox"], [100, 20, 300, 60])

    def test_page_on_its_side_gives_flat_lines(self):
        out = self.reader([line(20, 10, 60, 190)]).read_array(page())
        self.assertEqual(out["text"], "180x40")

    def test_empty_page(self):
        self.assertEqual(self.reader([]).read_array(page()), {"lines": [], "text": ""})


if __name__ == "__main__":
    unittest.main()
