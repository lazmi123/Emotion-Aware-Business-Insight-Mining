# Presentation Slides

[`presentation.md`](presentation.md) is a [Marp](https://marp.app/) slide
deck summarizing the thesis for a defense-style or portfolio presentation.
It was authored for this repository to give a fast, visual entry point into
the project; it references the same figures used in
[`docs/06_results.md`](../docs/06_results.md).

## Render it yourself

**Option 1 — Marp CLI (PDF/PPTX/HTML):**

```bash
npm install -g @marp-team/marp-cli
marp slides/presentation.md --pdf   -o slides/presentation.pdf
marp slides/presentation.md --pptx  -o slides/presentation.pptx
marp slides/presentation.md --html  -o slides/presentation.html
```

**Option 2 — VS Code:** install the "Marp for VS Code" extension and open
`presentation.md` directly for a live preview and one-click export.

**Option 3 — read as-is:** every slide is plain Markdown with relative
image links to `results/figures/`, so it renders reasonably well in any
Markdown viewer (including directly on GitHub) even without Marp.
