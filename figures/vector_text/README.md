# Selectable vector text for the main figure

The figure retains the original 1851 × 850 artwork, layout, labels, and colors. All visible lettering is native SVG `<text>` and embedded-font PDF text, including mathematical variables and subscripts. The PNG is only a compatibility preview.

`main_process_original.png` is the unchanged source. `clear_regions.json` and `text_runs.json` specify the measured text regions and text layout. The background is continued locally only through the original letter strokes and their antialiasing. Arrow colors, panel outlines, and document frames are protected. The final PNG is verified to match every original pixel outside the text regions.

Rebuild from the repository root:

```sh
python figures/vector_text/build_main_process.py
```

Dependencies: PyMuPDF, Pillow, NumPy, SciPy, FontTools, and Brotli. The included Roboto Condensed and STIX font subsets are covered by their accompanying open licenses. Fonts are embedded in the PDF and SVG; no system-font installation is needed to view them.
