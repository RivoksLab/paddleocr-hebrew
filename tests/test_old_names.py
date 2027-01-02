"""The names of 0.1 give a clear message."""
import unittest

import paddleocr_hebrew


class OldNames(unittest.TestCase):
    def test_old_class_says_what_to_do(self):
        with self.assertRaisesRegex(ImportError, r"paddleocr-hebrew<2.*PageReader"):
            from paddleocr_hebrew import HebrewOCR  # noqa: F401

    def test_other_names_fail_as_usual(self):
        self.assertFalse(hasattr(paddleocr_hebrew, "nothing_like_this"))


if __name__ == "__main__":
    unittest.main()
