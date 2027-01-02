# How v2 reads lines that mix Hebrew, English and numbers

v1 (package versions 0.1.x) often lost English words and numbers inside a Hebrew line. Its answer was a second, slower
reader for such lines. v2 has one small reader and doesn't need the second one. This page says why.

## Train on the order you see

Hebrew runs from right to left, and English words and numbers inside it run from left to right. So one line
has two orders:

- **typing order:** the order in which the text is typed and stored;
- **print order:** the order of the characters on the page, from left to right.

A fast line reader (CTC) goes over the picture once, from left to right, and can't jump back. v1 was
trained on text in typing order. For a mixed line that order jumps around in the picture, so the reader had
to learn something it isn't built for.

v2 is trained on text in print order, so the text follows the picture. We tried both orders with the
same lines and the same training steps, on a different model from the one in v2. In print order it got about
1 character in 100 wrong; in typing order, more than half.

## Turn the text round afterwards

The model's own output is in print order. The package turns each line into typing order as its last step, so
what you get can be stored and searched as it is. That is why we suggest using the package and not
`rec.onnx` alone. If you do run the file yourself, use `reading` in
[bidi.py](https://github.com/RivoksLab/paddleocr-hebrew/blob/main/paddleocr_hebrew/bidi.py) on the whole line.

## Cut long lines between words

A line much wider than the reader was trained for loses letters when it is squeezed to fit. The package cuts
such a line at the widest empty gaps between words, reads the pieces and joins them. It turns the text round
only after joining, because one piece on its own may start in the other direction.

The write-up of v1's methods is in the [v1 branch](https://github.com/RivoksLab/paddleocr-hebrew/blob/v1/docs/techniques.md).
