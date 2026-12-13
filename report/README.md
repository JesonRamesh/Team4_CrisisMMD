# Report

The report uses ACM's official `acmart` template in the single-column **`acmsmall`** format. It is laid out as in the ACM sample `samples/acmsmall.tex` from the template package (acmart v2.22, `acmart-primary.zip`). That release's `acmart.cls` and `ACM-Reference-Format.bst` are copied into this folder, so everyone builds with the same version. **Limit: 15 pages.** Check on Moodle whether references and appendices count toward it.

## Build

**Overleaf (recommended):**
1. Upload the `report/` folder, including `acmart.cls` and `ACM-Reference-Format.bst`, and the repo's `figures/` folder, keeping `figures/` one level above `main.tex`. If you change that layout, change `\graphicspath` in `main.tex`.
2. Under Menu, set **Compiler: LuaLaTeX** and **TeX Live version: 2025**. The ACM sample starts with `\DocumentMetadata` (tagged, accessible PDF), which needs a recent TeX version. If an older version fails on it, comment that block out; everything else still builds.

**Local:** from `report/`, run `latexmk -lualatex main.tex`. This needs TeX Live 2025 or MacTeX.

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
- **`\todo{...}`** marks work left to do (shown in red). **`\pending{...}`** marks a number taken from the one-device rerun that must be checked against the regenerated tables (shown in blue). Before submission, search for both and set `\showtodosfalse` in `main.tex`.
- **Literature values** (Ofli et al.) stay separate from our runs and are compared by accuracy only.
- **Class names** go in `\cls{affected_individuals}` so underscores print correctly.
- **Tables fit the single-column width at normal font size.** Numeric tables use natural-width `l`/`r` columns, so cells never wrap. Tables with free text (the Part A cases, the environmental model table) use `tabularx` at `\linewidth` with the wrapping `Y` column from `main.tex`. SDs are shown for the headline metric only; every SD is in the summary CSVs. Don't add a column without checking the PDF.
- **Figures** from `figures/report/` are set at `\linewidth`, because they are drawn 7.2 in wide and smaller widths make their labels hard to read. Floats use `[tbp]`.
- **After merging Eric's one-device rerun** (`feature/one-device-rerun`), rerun `make_tables.py` and update every number in the text.

## Sections and suggested owners

| File | Section | Suggested owner |
|---|---|---|
| `00_abstract.tex`, `08_conclusion.tex` | Abstract, limitations, conclusion | Everyone (write last) |
| `01_introduction.tex` | Introduction and related work | TBD |
| `02_setup.tex` | Data, models, protocol | Ashraya |
| `03_part_a.tex` | Part A and six fusion cases | Jeson, Ashraya, Ted |
| `04_part_b.tex` | Part B, imbalance, four errors | Jeson, Ashraya, Ted |
| `05_part_c.tex` | Part C1 | Eric, Ashraya |
| `06_environment.tex` | Environmental Impact of Model Development | Jeson |
| `07_reproducibility.tex` | Reproducibility | Ted |
| `09_statements.tex` | Contributions, AI use, licences | Everyone |

## Rough page budget (15 pages, single column)

| Section | Pages (single column) |
|---|---:|
| Title, abstract, introduction | 1.5 |
| Setup | 1.5 |
| Part A (with six cases) | 2.5 |
| Part B (with four errors) | 2.5 |
| Part C1 | 2 |
| Environmental impact (500–800 words plus tables and figures) | 2.5 |
| Reproducibility, conclusion, statements | 1 |
| References | 1 |
