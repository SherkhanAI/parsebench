# bench_kk: golden pages from Kazakh / Russian financial reports

This folder holds 75 page images with exact ground truth (GT). They come from the 2024 financial statements and
annual reports of four Kazakhstan issuers. All documents are public: mandatory disclosures on kase.kz and the
issuer's own annual-report site.

The set is made to be hard. Two things make it so:

- **Content:** dense IFRS tables with thousands dots, parenthesised negatives, wrapped row labels and note
  columns. Kazakh text with ә ғ қ ң ө ұ ү һ і. Magazine-style two-page spreads.
- **Images:** five degradation groups and 15 genuinely scanned pages.

The folder plugs straight into parsebench. `pages/` is a plain folder of single-page images, each with a
`<id>.txt` reference next to it, so `find_reference` picks it up:

```bash
parsebench eval run research/bench_kk/pages -c ppocr5_cpu --lang kk,ru -n 6 -o /tmp/out --json
# manifest.json -> "gt_source": "reference-file" for every sampled page
```

## Layout

| Path | What |
|---|---|
| `build.py` | Re-runnable builder: download (sha256 pinned), GT extraction, rendering, degradations, manifest |
| `sources.sha256.json` | Pinned sha256 of every downloaded PDF; if a file changes upstream, the build aborts |
| `manifest.jsonl` | One JSON line per page (fields below) |
| `pages/<id>.png\|jpg` | Page image. Digital and real-scan pages are PNG; degraded pages are JPEG, because their quality is part of the degradation |
| `pages/<id>.txt` | Exact GT text, one visual line per line |
| `pages/<id>.tables.md` | Table structure as GitHub markdown (13 real-scan pages). parsebench does not read it |
| `gt_manual/` | Hand transcriptions of the real scans: `.txt`, `.tables.md`, and `.notes` (checks done, conventions, doubtful glyphs) |
| `raw/` | Downloaded PDFs (66 MB). Untrusted data, gitignored, re-created by `build.py` |

`pages/` and `raw/` are not in git: the source reports belong to the companies (public disclosures,
no open licence), so the repository keeps only the recipe. `build.py` re-creates all 75 page images
and GT files byte-for-byte from the recorded URLs; the hand transcriptions live in `gt_manual/`.

Rebuild everything from the recorded URLs. Downloaded files are untrusted, so the builder always runs with `-I`.
It needs only pypdfium2, Pillow and numpy, and does not import parsebench.

```bash
cd research/bench_kk
uv run --project ../.. python -I build.py                       # download + build all 75 pages
uv run --project ../.. python -I build.py --only kk_kegoc_p40   # rebuild matching ids only
uv run --project ../.. python -I build.py --candidates jusan_fs24_kk   # per-page stats to pick pages
```

The images are deterministic. Every degradation is seeded by the page id, and a kk/ru twin gets exactly the same
parameters. `pages/` is 26.6 MB, well under the 150 MB budget, so it is committed. Only `raw/` is ignored.

## Groups and counts

| group | what the image is | kk | ru | total |
|---|---|---:|---:|---:|
| `digital` | clean 200 DPI render of a born-digital page (control) | 9 | 5 | 14 |
| `lowres` | 75–100 DPI and a heavy JPEG (q 30–55) | 8 | 4 | 12 |
| `scan` | grey, low contrast, paper tone, uneven darkening, blur, ±0.4–2.2° skew, noise and speckle; a third are binarised photocopies; 150/200 DPI | 9 | 3 | 12 |
| `photo` | phone photo: perspective or keystone warp, desk background, ±4° rotation, light gradient, vignette, optional hand shadow, warm cast, defocus, colour noise | 7 | 5 | 12 |
| `stamp_noise` | 1–2 round blue stamps over the text, pen squiggles, punch holes, fold band, faded toner, speckle | 7 | 3 | 10 |
| `real_scan` | **genuine scans** from the published PDFs (image-only pages); GT transcribed by Claude | 8 | 7 | 15 |
| **total** | | **48** | **27** | **75** |

More about the set:

- **Twins:** 32 pages form 16 kk↔ru twins (`parallel_id`). They are the same page of the kk and ru editions,
  with the same degradation.
- **Content:** 50 table pages, 18 mixed, 7 prose. 69 pages contain a table.
- **GT volume:** 200,571 characters, 6,626 numbers, 862 parenthesised negatives of 1,000 or more, and 12,478
  Kazakh-specific letters.
- **Stamp text:** the stamps of `stamp_noise` carry generic text: «КӨШІРМЕСІ ДҰРЫС * КОПИЯ ВЕРНА * ҮЛГІ *
  ОБРАЗЕЦ» / «ҮЛГІ № 000». This text is **not** in the GT. A model that transcribes it pays a small precision
  cost, as it would with a real stamp.

## Sources

Retrieved on 2026-12-17 with a generic user agent. Each file's sha256 is in `sources.sha256.json`.

| key | publisher | document | lang | published | pages used | URL |
|---|---|---|---|---|---:|---|
| `kegoc_fs24_kk` | АО «KEGOC», via KASE | Шоғырландырылған қаржылық есептілік 2024 (IFRS, auditor RSM Qazaqstan) | kk | 2025-05-02 | 19 | https://kase.kz/files/emitters/KEGC/9703-pril-1-12m-24-fs-kaz.pdf |
| `kegoc_fs24_ru` | АО «KEGOC», via KASE | Консолидированная финансовая отчётность 2024 (МСФО) | ru | 2025-05-02 | 11 | https://kase.kz/files/emitters/KEGC/kegcf6_2024_cons_rus.pdf |
| `jusan_fs24_kk` | АҚ «First Heartland Jusan Bank», via KASE | Шоғырландырылған қаржылық есептілік 2024 (IFRS) | kk | 2025-05-19 | 14 | https://kase.kz/files/emitters/TSBN/6577-fs-kaz-conso-fhjb-24.pdf |
| `samruk_ar24_ru` | АО «Самрук-Қазына», via KASE | Годовой отчёт 2024 | ru | 2025-08-05 | 9 | https://kase.kz/files/emitters/SKKZ/skkzp_2024_rus.pdf |
| `kmg_ar24_{kk,ru}_fo` | АО НК «КазМунайГаз» | Annual report 2024: financial overview | kk, ru | 2025-08-13 | 6 + 2 | https://ar2024.kmg.kz/pdf/ar/{kz,ru}/strategic-report_financial-overview.pdf |
| `kmg_ar24_kk_ogp` | same | Annual report 2024: oil and gas production | kk | 2025-08-13 | 2 | https://ar2024.kmg.kz/pdf/ar/kz/strategic-report_operating-review_oil-gas-production.pdf |
| `kmg_ar24_{kk,ru}_ds` | same | Annual report 2024: downstream | kk, ru | 2025-08-13 | 3 + 1 | https://ar2024.kmg.kz/pdf/ar/{kz,ru}/strategic-report_operating-review_downstream.pdf |
| `kmg_ar24_{kk,ru}_ph` | same | Annual report 2024: performance highlights (infographic) | kk, ru | 2025-08-13 | 1 + 1 | https://ar2024.kmg.kz/pdf/ar/{kz,ru}/strategic-report_about-company_performance-highlights.pdf |
| `kmg_ar24_{kk,ru}_st` | same | Annual report 2024: development strategy | kk, ru | 2025-08-13 | 1 + 1 | https://ar2024.kmg.kz/pdf/ar/{kz,ru}/strategic-report_strategy_kmg-development-strategy.pdf |
| `kmg_ar24_{kk,ru}_sfp` | same | Annual report 2024: statement of financial position (scanned, inside the spread) | kk, ru | 2025-08-13 | 2 + 2 | https://ar2024.kmg.kz/pdf-cutted/ar/{kz,ru}/financial-statements/consolidated-statement-financial-position/page.pdf |

The KMG URLs use `kz` in the path for the Kazakh edition. By publisher, the 75 pages split as KEGOC 30, KMG 22,
Jusan 14 and Samruk-Kazyna 9.

**Licence.** None of the files carries an open licence:

- **KASE files:** mandatory public disclosure of a listed issuer, published on kase.kz. Copyright stays with the
  issuer.
- **KMG files:** a public annual report on the issuer's own site. Copyright stays with KMG.

They are used here as openly published documents for internal benchmarking. Before page images or GT are
redistributed outside the project (for example as a public HF dataset), clear it with the issuers. The other
option is to share only `build.py` plus `gt_manual/`, so that every user downloads the PDFs from the original
URLs. Each manifest line carries `license_note`.

**Not available.** These were looked for and not used:

- No public Russian FS for Jusan, and no Kazakh edition of the Samruk-Kazyna report. Guessed URLs returned 404.
- Kazakhtelecom and Kaspi reports were left out on purpose, because `research/bench` v2 already uses them.
- `SOURCES` also lists the KMG scanned comprehensive-income and cash-flow statements (`sci`, `scf`). They are
  candidates for more real-scan pages but are not transcribed yet.

## Method

### Born-digital pages (60 pages, `gt_method: "pdf-text-layer"`)

The GT is the PDF text layer read with pypdfium2, so it is exact. A page qualifies only if all of these hold:

- no PUA or replacement glyphs ("dirty" = 0);
- at least 200 characters;
- at least 2% Kazakh-specific letters on kk pages, which catches broken CMaps;
- no signature lines or name-with-initials blocks (`SIGN_RE` / `INITIALS_RE`), so no personal names end up in
  the set.

Every chosen page was also compared by eye with its render.

The builder has two reading orders. `gt_order` says which one a page uses.

- **`lines`** (single-column IFRS statements of KEGOC and Jusan). Visual lines are rebuilt from glyph boxes:
  - glyphs whose centre lines are within 0.4× glyph height go on the same line, sorted by x;
  - a space goes in where the text layer has one, where the glyphs come from different text runs, or where the
    gap is more than 0.2× height. The run rule stops abutting table cells from fusing.

  A table row therefore reads `label note 2024 2023` on one line, the way an OCR engine reads it. A line-vs-layer
  token audit on every such page found only expected differences: hyphenated cells, plus one place where the
  layer itself fuses two words and lines mode is right.
- **`layer`** (KMG and Samruk-Kazyna InDesign spreads). The PDF content order of the region, via
  `get_text_bounded`. Columns of magazine text stay together. Lines mode is not reliable on these files: it loses
  spaces on the Samruk-Kazyna InDesign PDF. In layer order, though, a table may come out column by column, not row
  by row.

**Spreads.** These PDFs put two pages side by side. A spread is split into its left and right halves (`half` =
`L`/`R`) and each half is rendered and extracted inside its own box. Tables that run across both halves use the
full spread (Samruk-Kazyna p146, p147, p171, p191).

Cleaning conventions are in `clean_text` and `extract_gt`:

- **Soft hyphens** (U+00AD and the U+FFFE that pypdfium2 emits) are joined, so a word broken at a line end comes
  out whole. In `lines` mode, a hyphen inside a wrapped table cell is printed, so it is kept as `-`. Before a
  capital letter, the soft hyphen becomes `-`.
- **Whitespace:** tabs, NBSP and thin spaces become a plain space. Runs of spaces collapse to one, and empty lines
  are dropped.
- **Page numbers:** a line of only 1–3 digits at the start or end of the page is dropped. Running headers and
  footers are kept, because they are printed text.
- **Kept as printed:** thousands dots and decimal commas (`1.093,87`), parenthesised negatives, dashes (`–`) in
  empty cells, and «» quotes.

### Real scans (15 pages, `gt_method: "claude-transcribed"`, `gt_order: "manual"`)

These pages are image-only in the published PDFs: paper statements that were signed, stamped and scanned. There
are two kinds:

- **KEGOC (kk and ru files):** the auditor's report and the primary statements.
- **KMG:** a scanned statement placed into the designed annual-report spread at about 142 DPI.

Each page is rendered at 200 DPI. Claude transcribed it by reading zoomed strips, keeping the printed line
breaks. Every page was then checked:

- **Arithmetic:** every subtotal and total was recomputed: balance-sheet sections, the equity roll-forward,
  income-statement steps, OCI subtotals and attribution.
- **Twins:** kk and ru twins (KEGOC p3, p10, p11; KMG L and R) were transcribed independently and their numbers
  compared. All match.
- **Digital twins:** ru KEGOC p9 and p12 were compared with the born-digital Kazakh twin pages. Identical.

Every page's notes are in `gt_manual/<id>.notes` and in the manifest field `uncertain`. No digit is uncertain. The
few glyph-level judgement calls are written down there, for example:

- a barely visible descender on `қ` in a running header;
- a typo in the original (`калыптастыру`), kept as printed;
- ASCII quotes around "KEGOC", kept as printed;
- `ё` kept wherever it is printed.

Re-checking by a native speaker is still advised.

**Independent check.** PP-OCRv5 was run on the 15 real scans (`-n 15`). It scores composite 94.2 and num F1
98.8. Every number where OCR and GT disagree was looked up, and none of them is a transcription error. They fall
into three kinds:

- OCR dropped or misread small note-reference numbers (`15`→`45`, `23`, `27`);
- the two-dot amounts `610.119.493` split when tokenised;
- OCR missed an italic header year.

The two-column page kk p4 scores 1−NED 43.7. That is because OCR reads the two columns row by row across the
page, while the GT reads one column after the other. It is a reading-order effect, not a text error.

What the transcriptions include and leave out:

- **Text on top of the scan.** On KMG pages, the digital running header or section navigation of the spread is
  part of the image, so it is in the GT. Its text was taken from the PDF text layer.
- **Graphics and stamps.** Logos (RSM), company seals and binder marks are not in the GT.
- **Signatures and names.** The signature block with officers' names is **cropped off the image**, with the
  crop fractions in `crop`. Every crop was checked by eye for leftover names or signatures.
- **Letterhead.** The audit firm's letterhead (corporate address, phone, site) is kept. It is a company's
  contact block, not personal data.

**Tables.** Thirteen real-scan pages have `<id>.tables.md`: GitHub markdown with merged headers flattened and
bold totals in `**`. The two-column key-audit-matter page (kk p4) is given as a 2-column table. The two
prose auditor's-report pages have none.

### Manifest fields

| field | meaning |
|---|---|
| `id`, `file` | page id, `<lang>_<doc>_p<page><half>_<group>`, and the image file name |
| `source_key`, `source_url`, `publisher`, `doc_title`, `doc_lang`, `published`, `retrieved`, `license_note` | provenance |
| `page_number`, `half` | 1-based page in the source PDF; `L`/`R` for half a spread, `null` for the full page |
| `group`, `degradation` | difficulty group and the exact parameters used (seeded) |
| `gt_method`, `gt_order` | `pdf-text-layer` or `claude-transcribed`; `lines` / `layer` / `manual` |
| `has_table`, `content`, `tables_file` | at least 4 lines with 2 or more numeric cells (or a tables file); `table` / `mixed` / `prose` |
| `width`, `height`, `sha256` | image size and sha256 of the image file |
| `gt_chars`, `gt_kk_letters`, `gt_numbers`, `gt_negatives` | GT statistics. `gt_numbers` uses parsebench's `extract_numbers`; `gt_negatives` counts parenthesised amounts of 1,000 or more |
| `parallel_id` | the kk↔ru twin page, if one is in the set |
| `crop`, `uncertain` | real scans only: crop fractions (x0, y0, x1, y1) and the transcription notes |

### OmniDocBench mapping

The set follows OmniDocBench in spirit. Each page has a single image, page attributes and the full-page text,
and tables are kept apart from the text.

In OmniDocBench terms, a page would map like this:

- **`page_info`:**
  - `image_path` = `file`;
  - `page_attribute.data_source` = `financial_report` / `annual_report`;
  - `language` = `kazakh` / `russian`. OmniDocBench itself has only `other` for these, and it has 0 Cyrillic
    pages among its 1,651;
  - `special_issue` from `group`.
- **`layout_dets`:** the `.txt` would become one `text_block` with `order` 0. Each `.tables.md` would become a
  `table` det (markdown to HTML).

There are no `poly` boxes, so a layout or block-level evaluation is not possible, only page-level text
metrics.

## Sanity check (parsebench, PP-OCRv5 CPU)

```
parsebench eval run .../research/bench_kk/pages -c ppocr5_cpu --lang kk,ru -n 6 -o <tmp>/out --json
```

The sampled pages all have `gt_source: "reference-file"` (6 of 6 with reference). The run is all `ok`, 1.7 s per
page, peak RAM 1.72 GB. The combo scores composite **70.3**, num_f1 **92.4** and diacritic_f1 **35.1**.

| page | composite | 1−NED | token F1 | num F1 | diacritic F1 |
|---|---:|---:|---:|---:|---:|
| kk_jusan_p11_photo | 69.1 | 60.9 | 57.7 | 88.1 | 6.6 |
| kk_jusan_p46_photo | 58.4 | 50.5 | 49.9 | 73.7 | 6.0 |
| kk_kegoc_p17_scan | 73.3 | 81.1 | 45.1 | 100.0 | 46.9 |
| kk_kegoc_p39_photo | 79.6 | 66.4 | 71.7 | 98.0 | 50.2 |
| kk_kegoc_p48_photo | 72.0 | 58.3 | 58.3 | 97.3 | 41.1 |
| kk_kmgds_p2R_photo | 69.3 | 43.3 | 61.0 | 97.3 | 60.0 |

The Cyrillic PP-OCRv5 recogniser reads numbers well but turns Kazakh letters into Russian look-alikes (қ→к,
ғ→ф/г, ұ→у). That is the failure this set is built to expose.

The same combo on the 15 real scans alone scores composite 94.2 and num F1 98.8. Those pages are clean office
scans, much easier for OCR than the synthetic `photo` and `scan` groups. They add real scan texture, stamps
next to the text, and layouts that need hand transcription. They do not add extreme image damage.

A note for running parsebench itself: inside the repo env, `uv run --project ../.. parsebench` failed at the
time of writing with `ModuleNotFoundError`. The editable-install `.pth` file carries the macOS `hidden` flag, and
Python 3.13 skips hidden `.pth` files. The installed CLI (`uv tool`, on PATH) works.

## HF survey: ready-made datasets (read-only, December 2026)

| dataset | licence | what | verdict |
|---|---|---|---|
| Omar-2002/kz_benchmark_data | CC-BY-4.0 | 1,579 Kazakh page images + plain-text GT | **use**: the largest kk set (already in bench v2) |
| Omar-2002/ru_benchmark_data | CC-BY-4.0 | 1,699 Russian pages (68 kk/bilingual) + plain text | **use** |
| metrika-labs/ru-ocr-benchmark-hard | Apache-2.0 | 145 hard ru pages × 5 variants, character boxes | **use**: hard ru, with boxes (already in bench v2) |
| ahmedheakl/DocAtlas-Bench | CC-BY-4.0 | kk 74 / ru 59 pages in OmniDocBench JSON (rendered from DOCX) | **use (kk subset)**: the only kk set with layout dets |
| Cognitive-Lab/NayanaOCRBench_Natural | CC-BY-NC-4.0 | 523 real ru pages, OmniDocBench format | **maybe**: real photos/scans, but non-commercial |

Others:

- **maybe:**
  - MTSAIR/MWS-Vision-Bench (CC-BY-4.0, ru);
  - issai/OCRBench-Kazakh (Apache-2.0, 441 QA pairs, not full-page GT);
  - TilQazyna/Til-OCR-Books-Eval-KK-v1 (gated, 20 pages, no image redistribution);
  - alenisaw/turkicocr-cyrillic (CC-BY-4.0, 100k synthetic pages, 67 GB);
  - cdek-ocr/receipt-ocr-ru (MIT, receipts).
- **skipped:** synthetic-only, text-only and English-only sets.
- **not found on the Hub:** KOHTD and KazakhTextDocs.
- **opendatalab/OmniDocBench (v1.6, 1,651 pages):** no licence tag and no Cyrillic at all (verified by scanning
  every text, latex and html field for U+0400–U+04FF). No set on the Hub combines Kazakh financial tables with
  real scans, which is the gap bench_kk fills.

## Known limitations

- **Reading order on spreads and infographics** (`layer` pages: KMG, Samruk-Kazyna). The GT follows the PDF
  content order, which can differ from the visual order: infographic labels, side boxes, and table columns that
  come out cell by cell. Token F1 and number F1 do not care about order; 1−NED does, so NED on these pages is
  pessimistic.
- **Hyphen convention.** Hyphens inside wrapped table cells are kept as `-` in `lines` mode and joined in prose.
  An engine that joins or splits them differently loses a little.
- **Degraded images are JPEG** (`.jpg`), not PNG. The compression is part of the degradation.
- **Real-scan GT is transcribed by Claude.** The numbers are cross-checked, but word-level errors in long prose
  are possible. Treat these 15 pages as "verified by arithmetic and twin, not by a second human".
- **Not in the GT:** stamps (synthetic or real), logos and signatures. A model that reads them is charged for
  extra tokens.
- **Annotation is page-level only.** There are no bounding boxes, layout classes or cell coordinates, and table
  structure exists only for 13 real scans. For born-digital pages a table is in the `.txt` as one row per line.
- **Synthetic degradations stand in for reality.** They are tuned to look realistic and were checked by eye. Real
  phone photos of these documents (curl, glare, moiré) would still be harder.
- **Language balance** is kk 48 / ru 27. Russian comes mostly from KEGOC, Samruk-Kazyna and KMG; there is no
  Russian Jusan source.
- **Licences.** No open licence, issuer copyright (see Sources). Do not publish `pages/` without checking first.

## What could and could not be annotated

| could | could not (and why) |
|---|---|
| Exact text of 60 born-digital pages, from the PDF text layer | Exact text of any page whose layer is broken. Such pages were rejected by the dirty, Kazakh-letter and PUA checks |
| Visual line order for single-column statements | Reliable visual order for InDesign spreads (lines mode loses spaces there), so those use layer order |
| Full transcription and table markdown for 15 real scans, with numbers verified | Names and signatures on those scans (cropped off on purpose). Stamp and seal text (left out on purpose) |
| Page-level text and table GT | Box-level layout, reading-order blocks, formulas (none in these documents), chart data values |
| kk↔ru twins for 16 page pairs | Russian Jusan and Kazakh Samruk-Kazyna pages (not published) |
