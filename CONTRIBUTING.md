# Contributing

Thanks for looking. Here is what helps most.

## What we would welcome

- **Bug reports on real Hebrew documents.** The most useful issue you can file is a page
  we read badly, with the expected text. The model is made for modern print; old books and
  handwriting aren't supported.
- **Independent evaluation.** If you benchmark these models against anything else on a set we have never seen, we want to
  know — including, especially, if we come out worse.
- **Inference fixes and packaging**: the `paddleocr_hebrew/` package, ONNX runtime compatibility,
  platform issues, dependency pins.
- **Docs.** If something in `docs/` is wrong or unclear, that is a real bug.

## What we can't take

Retrained models or new model weights: we train those ourselves.

## Before you open a PR

1. Open an issue first for anything beyond a small fix, so we can agree the direction.
2. Keep the RTL rule: **all text is stored, compared and scored in logical Unicode
   order.** `get_display()` is for rendering only.
   A PR that BiDi-flips text before storage or scoring will be rejected on sight.
3. Run the tests and read the sample page:
   ```bash
   pip install -e .
   python -m unittest discover -s tests
   python examples/quickstart.py examples/sample_images/sample_page.png
   ```
4. Match the surrounding code style. There is no linter config; just be consistent.

## Licence

By contributing you agree your contribution is licensed under Apache-2.0, matching the
rest of the project.

## Contact

Issues and discussions on this repo, or **ronen@rivoklabs.com**.
