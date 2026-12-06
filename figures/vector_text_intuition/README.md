# Figure 1: selectable vector text

The original 1930 × 815 artwork, food, utensils, arrows, panels, and colors are preserved. All 13 labels are visible SVG `<text>` and native embedded-font PDF text. The PNG is a compatibility preview.

`intuition_original.png` is the unchanged input. The text runs and measured clearing regions are recorded in JSON. Font subsets and their open license are included. Rebuild from the repository root:

```sh
python figures/vector_text_intuition/build_intuition.py
```

Dependencies: PyMuPDF, Pillow, NumPy, SciPy, FontTools, and Brotli. The builder verifies text extraction and exact pixel preservation outside the measured text regions.
