# APA tools: stack, aggregate, inspect

Complementary scripts for Aggregate Peak Analysis (APA) of chromatin contact data
in `.cool` format (e.g. Hi-C, Micro-C, HiChIP).

| Step | Script | Question | Output |
|---|---|---|---|
| 1. Extract | `APA_stack.py` | What does the contact map look like around each anchor pair? | Stack (`.npy`, one snippet per pair) + contact values (`.tsv`, one central contact value per pair) |
| 2. Aggregate | `APA_pileup.py` | Are contacts between the anchor pairs enriched on average, and does this enrichment differ between samples? | Pile-up heatmap(s) + contact values of the pairs (a combined `.tsv`, one column per sample) |
| 3. Inspect | `APA_grid.py` | What do the contacts of individual anchor pairs look like? Are some of them artifacts? | Plot of individual snippets |
| Helper | `make_APA_bedpe.py` | Which anchor pairs will be tested? | Anchor pairs file (`.bedpe`), e.g. inter-chromosomal, intra-TAD, inter-TAD pairs |

```
.cool + anchor pairs (.bedpe)
        │
        ▼
  APA_stack.py  ──►  {prefix}.npy + {prefix}.tsv
        │
        ├──►  APA_pileup.py  pile-up (aggregate), plot APA heatmap
        │
        └──►  APA_grid.py    plot individual snippets (full grid / single anchor)
```


Requirements: Python 3 with `numpy`, `pandas`, `scipy`, `matplotlib`, `cooler`.

---

## Typical workflow

```bash
# 1. Stack each sample (same BEDPE, window and options for all samples)
python APA_stack.py --contact_cool sample1.cool --anchor_pair anchor_pairs.bedpe --balanced \
    --window 20 --output_prefix sample1
python APA_stack.py --contact_cool sample2.cool --anchor_pair anchor_pairs.bedpe --balanced \
    --window 20 --output_prefix sample2

# 2. Pile-up of both samples, same color scale, only pairs valid in all samples
python APA_pileup.py --APA_stack sample1.npy sample2.npy \
    --APA_contact sample1.tsv sample2.tsv --sample_names sample1 sample2 \
    --output_prefix apa --cross_filter_NA --color_scale global

# 3. Inspect one anchor and all its partners, in both samples
python APA_grid.py --APA_stack sample1.npy sample2.npy \
    --APA_contact sample1.tsv sample2.tsv --sample_names sample1 sample2 \
    --output_prefix apa_chr2 --focal_anchor chr2:900000-910000

# Helper: anchor pairs (e.g. enhancers as rows vs promoters as columns), split by TAD
python make_APA_bedpe.py --left_anchor enhancer.bed --right_anchor promoter.bed \
    --tad tads.bed --output_prefix E_P
#    → E_P.inter_chr.bedpe, E_P.intra_TAD.bedpe, E_P.inter_TAD.bedpe
#      (each can be used as anchor_pairs.bedpe in the stack step)
```

---

## 1. `APA_stack.py`: extract snippets

For every anchor pair, extracts a (2 × window + 1)² submatrix centered on the pair and
computes the pair's central value.

| Inputs | Content |
|---|---|
| `--contact_cool` | Contact matrix (`.cool`). |
| `--anchor_pair` | Anchor pairs (`.bedpe`). The BEDPE order is kept, so in each snippet anchor1 (left) = rows (left axis) and anchor2 (right) = columns (bottom axis). |

| Outputs (`--output_prefix`) | Content |
|---|---|
| `{prefix}.npy` | APA stack, shape (pairs, size, size). |
| `{prefix}.tsv` | Bin-level central contact value: `chr1 start1 end1 chr2 start2 end2 bin1 bin2 central_value` |

| Options | Meaning |
|---|---|
| `--balanced`, `--weight` | Use balanced values (weight column, default `weight`). |
| `--window` | Half window in bins (default 20 → 41 × 41). |
| `--central_size`, `--central_valid_fraction` | Central square for `central_value`, and the fraction of valid pixels it needs. |
| `--badbin_cool`, `--badbin_cool_weight` | Mask rows/columns of bins whose weight is NaN in this cooler. |
| `--diagonal N` | Mask pixels within N bins of the main diagonal. |
| `--OE`, `--cis_expect`, `--trans_expect`, `--cis_expect_col`, `--trans_expect_col`, `--pseudocount_O`, `--pseudocount_E` | Observed/expected using cooltools expected output. `--pseudocount_O` and `--pseudocount_E` are added to observed and expected: (O + pseudocount_O) / (E + pseudocount_E), default 0 for both. |
| `--central_OE {mean,pooled}` | With `--OE`: central value as mean of per-pixel O/E (default) or pooled `sum(O)/sum(E)` (more robust for sparse pixels). |
| `--log {log2,log10}`, `--pseudocount_log` | Log-transform each snippet: log(x + pseudocount_log), default 0. The central value follows from the logged snippet (mean of the logged central pixels); with `--central_OE pooled` it is log(sum(O)/sum(E) + pseudocount_log). |
| `--structural_variation`, `--sv_buffer KB` | SV junctions (`.bedpe`, e.g. breakpoints). A pair is excluded when anchor1 and anchor2 are within the buffer of the two sides of the same SV. Default buffer = window × bin size. |
| `--matrix_loading {lazy,preload}` | `preload` loads the whole matrix into memory (size is printed; usually only for small matrices). |

**Note:** anchor pairs are converted to bin-level pairs (the bin containing each anchor's
midpoint), so all snippets and contact values are at the bin resolution of the `.cool` file.


---

## 2. `APA_pileup.py`: aggregate (pile-up)

Aggregates the snippets of each sample into one APA heatmap; several samples are drawn
side by side.

| Inputs | Content |
|---|---|
| `--APA_stack` | APA stacks (`.npy` from `APA_stack.py`), one per sample. |
| `--APA_contact` | Contact values (`.tsv` from `APA_stack.py`), one per sample, in the same order as `--APA_stack`. |

| Outputs (`--output_prefix`) | Content |
|---|---|
| `{prefix}.pdf` | Pile-up heatmap(s), samples side by side. |
| `{prefix}.tsv` | Contact values of the pairs used, one column per sample. |
| `{prefix}_{sample}.filtered.npy` | Filtered stack per sample (only when filters were applied). |

| Options | Meaning |
|---|---|
| `--sample_names` | Sample labels shown on the heatmaps. |
| `--agg {mean,median,sum}` | Aggregation across pairs. |
| `--central_source {tsv,pixel}`, `--central_stat`, `--central_size` | Central value shown on each heatmap (with `n=` pairs with data). `tsv` (default): `--central_stat` (mean/median/sum) of the TSV `central_value` of the pairs used, in the same log/scale space as the heatmap. `pixel`: mean of the central `--central_size` block of the aggregated heatmap (before smoothing). |
| `--cross_filter_NA` | Remove pairs with NaN central value, or missing, in any sample (same pairs in all samples). |
| `--cross_filter_low`, `--cross_abs_low X`, `--cross_low_valid N` | Keep pairs with central value ≥ X in at least N samples (optionally only among the `--cross_filter_low_on` samples). |
| `--cross_filter_high`, `--cross_abs_high X`, `--cross_high_valid N` | Remove pairs with central value > X in at least N samples (optionally only among the `--cross_filter_high_on` samples), e.g. CNV/SV artifacts. |
| `--abs_low/--abs_high`, `--pct_low/--pct_high`, `--mad_high k` | Per-sample filters on the central value. |
| `--log_before_agg` / `--log_after_agg`, `--pseudocount` | Log each snippet before averaging, or the average after. `--pseudocount` is added before the log: log(x + pseudocount), default 0 (zeros become NaN). Keep 0 for O/E so that O/E = 1 gives log = 0. |
| `--scale_factor_before_agg`, `--scale_factor_after_agg` | Multiply values before / after aggregation. |
| `--color_scale {per_sample,global}`, `--vmin`, `--vmax`, `--color_center`, `--color` | Color scale: one range per sample (default) or one range for all samples (`global`); `--vmin/--vmax` fix one range for all. |
| `--window N` | Show only ±N bins around the anchor (same unit as `APA_stack.py --window`, ≤ the stack's window). |
| `--gaussian SIGMA` | NaN-safe Gaussian smoothing of the heatmap with this sigma, in bins (display only). |
| `--label` | Colorbar label (default `count`); log/scale factors are added automatically. Describe transforms done in `APA_stack.py` here, e.g. `--label "O/E"`. |

---

## 3. `APA_grid.py`: individual snippets

Plots the contact submatrix of each anchor pair without aggregation.

| Inputs | Content |
|---|---|
| `--APA_stack` | APA stacks (`.npy` from `APA_stack.py`), one per sample (1-2 for the full grid, any number for single anchor). |
| `--APA_contact` | Contact values (`.tsv` from `APA_stack.py`), one per sample, in the same order as `--APA_stack`. |

| Outputs (`--output_prefix`) | Content |
|---|---|
| `{prefix}.pdf` | Plot of individual snippets. |

**Two views**
- **Full grid** (default, without `--focal_anchor`): every anchor gets a row and a column
  (sorted by chromosome, then position); each cell is the snippet of that anchor pair.
  Upper triangle = sample 1, lower triangle = sample 2 (transposed). With one sample,
  both triangles show it. Grows as N × N anchors: limit with `--chroms`. Works with no
  more than 2 samples.
- **Single anchor** (with `--focal_anchor chr2:900000-910000`): one anchor against all
  its partners: rows = partners, columns = samples (any number). Each row label names
  both anchors: the chosen anchor `(rows)` and the partner `(cols)`. A locus that does not
  match an anchor exactly is matched to the anchor it overlaps most.

| Options | Meaning |
|---|---|
| `--sample_names` | Sample labels shown in the plot. |
| `--color_scale global` | One range for all snippets and samples, one colorbar (default; strength comparable everywhere). `--vmin/--vmax` fix the range; `--color` sets the colormap, `--color_center` the center of a diverging colormap. |
| `--color_scale per_row` | Each row (anchor pair) gets its own range and colorbar, shared by the samples in that row: compare samples within a row, not across rows. |
| `--scale_factor`, `--log`, `--pseudocount` | Transform each snippet (scale, then log). |
| `--cross_filter_NA`, `--cross_filter_low` (`--cross_abs_low`, `--cross_low_valid`, `--cross_filter_low_on`), `--cross_filter_high` (`--cross_abs_high`, `--cross_high_valid`, `--cross_filter_high_on`), `--abs_low/--abs_high`, `--pct_low/--pct_high`, `--mad_high` | Same cross-sample and per-sample filters as `APA_pileup.py`. |
| `--chroms`, `--chrom_order` | Chromosomes to include, and their order. Without `--chrom_order`, chromosomes are ordered naturally (1…22, X, Y, M, other contigs) with or without "chr". |
| `--window N` | Show only ±N bins around the anchor (same unit as `APA_stack.py --window`, ≤ the stack's window). |
| `--cell_size` | Size of each snippet in inches (default 1.0). |
| `--label` | Colorbar label (default `count`); log/scale factors are added automatically. |
| `--gaussian SIGMA` | NaN-safe Gaussian smoothing of each snippet with this sigma, in bins (display only). |

---

## Helper: `make_APA_bedpe.py`: build anchor pairs

Generates all left × right anchor pairs, which will be used for `APA_stack.py --anchor_pair`.

| Inputs | Content |
|---|---|
| `--left_anchor` | BED (`chr start end`). |
| `--right_anchor` | BED (`chr start end`). |
| `--tad` | TAD BED (`chr start end tad_id`), non-overlapping. |

| Outputs (`--output_prefix`) | Content |
|---|---|
| `{prefix}.inter_chr.bedpe` | Anchors on different chromosomes. |
| `{prefix}.intra_TAD.bedpe` | Intra-chromosome, both anchors fully inside the same TAD. |
| `{prefix}.inter_TAD.bedpe` | Intra-chromosome, different TADs, or at least one anchor not fully inside a TAD (the log reports how many). |

| Options | Meaning |
|---|---|
| `--min_dist BP` | Remove intra-chromosome pairs with anchor midpoints closer than this (default 20000 bp). |
| `--keep_temp`, `--temp_dir` | Also write the intermediate files (all pairs, intra-chromosomal, after `--min_dist`), by default next to the outputs. |

