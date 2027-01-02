"""Clause numbers in a box of their own, and opening pictures. No models needed."""
import os
import tempfile
import unittest

import cv2
import numpy as np

from paddleocr_hebrew.page_reader import render_page, turn_lone_numbers

NUMBER, TEXT = (1180, 100, 1220, 122), (400, 98, 1150, 124)


class LoneNumbers(unittest.TestCase):
    def check(self, pieces, want):
        self.assertEqual(turn_lone_numbers(*map(list, zip(*pieces)))[0], want)

    def test_clause_number_is_turned(self):
        for number, want in ((".4", "4."), (".17", "17."), (".120", "120.")):
            self.check([(number, NUMBER), ("בסעיף 7 בחוק העיקרי", TEXT)], want)

    def test_other_texts_stay(self):
        for text in ("4.", "4", ".1234", ".4.1", "3.5", "-4", ".4 בסעיף", ".5%", ""):
            self.check([(text, NUMBER), ("בסעיף 7", TEXT)], text)

    def test_stays_without_hebrew_beside_it(self):
        self.check([(".4", NUMBER)], ".4")
        self.check([(".4", NUMBER), ("Section 7", TEXT)], ".4")
        self.check([(".4", NUMBER), ("", TEXT)], ".4")
        self.check([(".4", NUMBER), ("בסעיף", (400, 140, 1150, 166))], ".4")       # the next line
        self.check([(".4", NUMBER), ("בסעיף", (100, 98, 900, 124))], ".4")         # far away

    def test_stays_with_something_nearer_on_its_right(self):
        self.check([(".4", NUMBER), ("סכום", (400, 98, 1110, 124)), ("ריבית", (1230, 98, 1400, 124))], ".4")
        self.check([(".4", NUMBER), ("סכום", TEXT), ("טור ימני", (1400, 98, 1900, 124))], "4.")

    def test_side_heading_on_its_right(self):
        self.check([(".9", NUMBER), ("בסעיף 15 בחוק", TEXT), ("תיקון סעיף 15", (1235, 98, 1400, 124))], "9.")

    def test_other_pieces_stay(self):
        texts = [".4", "בסעיף 7"]
        self.assertEqual(turn_lone_numbers(texts, [NUMBER, TEXT])[1], texts[1])
        self.assertEqual(turn_lone_numbers([], []), [])


class OpenPicture(unittest.TestCase):
    def test_hebrew_file_name(self):
        picture = np.random.default_rng(0).integers(0, 255, (40, 60, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "חשבונית 12.png")
            with open(path, "wb") as f:
                f.write(cv2.imencode(".png", picture)[1].tobytes())
            np.testing.assert_array_equal(render_page(path), picture)

    def test_missing_file(self):
        with self.assertRaisesRegex(RuntimeError, "Cannot open image"):
            render_page("no-such-picture.png")


if __name__ == "__main__":
    unittest.main()
