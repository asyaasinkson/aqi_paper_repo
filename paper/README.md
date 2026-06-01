# AQI paper — LaTeX source

Port of `paper_final/AQI_paper_en_v7.pdf` to ACL 2023 style (two-column).
Source of truth: the per-section `paper_final/0X_*_en.html` files.

## Build

You need a TeX distribution with `pdflatex` and `bibtex`. On macOS:

```sh
brew install --cask mactex-no-gui   # ~4 GB, one-time
```

Then:

```sh
cd paper_final/latex
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

The final `main.pdf` is the deliverable.

## Or: Overleaf

Upload this directory as a new Overleaf project. `acl.sty` and `acl_natbib.bst` are
included locally, so no extra setup is needed. Compiler: pdfLaTeX.

## Layout

```
latex/
├── main.tex                 entry point: title, author, abstract, \input section files
├── aqi.bib                  bibliography (18 entries; Conger 1974 added vs the original)
├── acl.sty                  ACL 2023 style (downloaded from acl-org/acl-style-files)
├── acl_natbib.bst           ACL natbib style
├── sections/
│   ├── 01_introduction.tex
│   ├── 02_dataset.tex
│   ├── 03_formula.tex
│   ├── 04_hitl.tex
│   ├── 05_discussion.tex
│   └── 06_conclusion.tex
├── figures/                 PNG figures (copied from paper_final/figures/)
└── README.md
```

## Changes vs the HTML/PDF v7

- **British spelling** applied throughout (normalisation, behaviour, labelled, calibrated).
- **Cross-references** rewired via `\ref{}` to LaTeX labels, fixing the numbering drift in
  Conclusion §6.2 (Table 3.7→`tab:master`, §3.7→`sec:ridge`) and §6.1 (Table 3.3→`tab:lp-offsets`).
- **Conger 1974** added to `aqi.bib` (cited inline in the Ridge suppressor-effect discussion).
- **§7 Alconost validation dropped** (was in HTML but not in v7 PDF body).
- HTML SVG figures (interannotator agreement bar chart in §2.2.1, taxonomy diagram in §1.2)
  converted to compact LaTeX tabular versions or text descriptions.
- Smart quotes (« »), em-dashes converted to LaTeX (---, ``''`).

## Known caveats

- The example example paper (`2310.13469`) uses single-author front matter with affiliation
  symbols — we use a single Alconost author block, no symbols needed.
- Figure 2.4 in the source HTML has the same number as a section heading in v2 of the
  text — kept as `\label{fig:norm-shapes}` to avoid collision with section labels.
- Long table 3.4 (master comparison) lives in a single column. If it overflows on a
  particular template version, wrap in `table*` for two-column span.
- ACL 2023 template expects a `\maketitle` block — author email is added (`nastya@alconost.com`)
  matching the user's email metadata. Remove for blind submission.
