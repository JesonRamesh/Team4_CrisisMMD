# Report

The report uses ACM's official `acmart` template in the single-column **`acmsmall`** format. It is laid out as in the ACM sample `samples/acmsmall.tex` from the template package (acmart v2.22, `acmart-primary.zip`). That release's `acmart.cls` and `ACM-Reference-Format.bst` are copied into this folder, so everyone builds with the same version. **Limit: 15 pages.** Check on Moodle whether references and appendices count toward it.

## Build

**Overleaf (recommended):**
1. Upload the `report/` folder, including `acmart.cls` and `ACM-Reference-Format.bst`, and the repo's `figures/` folder, keeping `figures/` one level above `main.tex`. If you change that layout, change `\graphicspath` in `main.tex`.
2. Under Menu, set **Compiler: LuaLaTeX** and **TeX Live version: 2025**. The ACM sample starts with `\DocumentMetadata` (tagged, accessible PDF), which needs a recent TeX version. If an older version fails on it, comment that block out; everything else still builds.

**Local:** from `report/`, run `latexmk -lualatex main.tex`. This needs TeX Live 2025 or later. On macOS, a small TinyTeX install in `~/Library/TinyTeX` works; add `~/Library/TinyTeX/bin/universal-darwin` to `PATH` first.

## ACM template rules we must keep

- **Don't change the layout:**
  - Don't change margins, font sizes, line spacing or list spacing.
  - Don't use `\vspace`, `\small`, `\footnotesize` or `\resizebox` to squeeze content in.
  - ACM returns papers that do this. If we run over 15 pages, cut text instead.
- **Packages:** don't load font packages (`times`, `lmodern`), `geometry`, `cite` or `hyperref`. `acmart` already loads `booktabs`, `graphicx`, `xcolor`, `natbib` and `hyperref`.
- **Front matter:**
  - The abstract, CCS concepts and keywords stay before `\maketitle`.
  - Each author is defined separately, with full names.
  - No line breaks in the title.
- **Floats and headings:**
  - Table captions go above the table; figure captions go below the figure.
  - Every figure needs `alt={...}` text: plain text under 2,000 characters that does not repeat the caption.
  - Sections stay numbered, and we don't fake headings with bold text.
- **References:** `ACM-Reference-Format`, with full first names and complete details (title, venue, year, pages, DOI).

## Our working rules

- **Tables are generated.** Run `python report/make_tables.py` from the repo root after any change to `results/`. Never edit `tables/*.tex` by hand, so every number matches the result files.
- **One file per section** in `sections/`, so we can edit in parallel without merge conflicts.
- **`\todo{...}`** marks work left to do (shown in red). Before submission, search for `\todo` and set `\showtodosfalse` in `main.tex`.
- **Literature values** (Ofli et al.) stay separate from our runs and are compared by accuracy only.
- **Class names** go in `\cls{affected_individuals}` so underscores print correctly.
- **Tables fit the single-column width at normal font size.** Numeric tables use natural-width `l`/`r` columns, so cells never wrap. Tables with free text (the Part A cases, the environmental model table) use `tabularx` at `\linewidth` with the wrapping `Y` column from `main.tex`. SDs are shown for the headline metric only; every SD is in the summary CSVs. Don't add a column without checking the PDF.
- **Figures** from `figures/report/` are set at `\linewidth`, because they are drawn 7.2 in wide and smaller widths make their labels hard to read. Floats use `[tbp]`.
- **Reported results are the one-device rerun** (merged into main on 2026-12-13). The first five-machine round is superseded and appears only in the environmental section.

## Sections and suggested owners

| File | Section | Suggested owner |
|---|---|---|
| `00_abstract.tex`, `08_conclusion.tex` | Abstract, limitations, conclusion | Everyone (write last) |
| `01_introduction.tex` | Introduction and related work | TBD |
| `02_setup.tex` | Data, models, protocol | Ashraya |
| `03_part_a.tex` | Part A and six fusion cases | Jeson, Ashraya, Ted |
| `04_part_b.tex` | Part B, imbalance, four errors | Jeson, Ashraya, Ted |
| `05_part_c.tex` | Part C1 | Eric, Ashraya |
| `06_environment.tex` | Environmental Impact of Model Development | Ashraya (drafted) |
| `07_reproducibility.tex` | Reproducibility | Ted |
| `09_statements.tex` | Contributions, AI use, licences | Everyone |

## Page budget (15 pages, single column)

Measured on 2026-12-13 with a local LuaLaTeX build, references and appendix included:

- The current draft is **13 pages** with the red TODO notes shown, and 11 pages with them hidden.
- A test build that replaced every TODO with text of the word counts below, and filled the
  six-case table, came to **15 pages**, with about 0.7 of the last page free.
- Part A was then written at 590 words with a confusion-count table, which used part of the
  spare space. Retested: with the remaining sections at the budgets below, the report is still
  15 pages; about 300 more words still fit, and 500 more go to 16. Treat the budgets as
  targets and about 300 words over them in total as the ceiling.

| Section | New text to write | Floats in the section |
|---|---:|---|
| Abstract | written (200 words) | |
| Introduction | written | |
| Setup | ~300 words (450 in total with the existing text) | none |
| Part A (with six cases) | written (590 words) | results, confusion, published, six-case tables |
| Part B (with four errors) | ~580 words | results and per-class tables, confusion figure |
| Part C1 | ~535 words | condition table |
| Environmental impact | written; keep as is | 3 tables, 2 figures, 3 appendix figures |
| Reproducibility | ~220 words | none |
| Limitations and conclusion | ~220 words | none |
| Contributions, AI use, licences | ~235 words | none |
| **Total new text still to write** | **~2,080 words** (ceiling ~2,380) | |

To fit, five figures outside the environmental section were cut (`figures/report/01` to `05`;
their numbers are all in tables, and they can still be used in the video), the split-size
table became a sentence, and the introduction was shortened. The environmental section is
kept whole. Do not add a figure without removing one. If the render still runs over, cut in
this order: the appendix figures (if appendices count toward the limit), the
published-accuracy table (fold its six numbers into the Part A text), then text in Parts A to C.
