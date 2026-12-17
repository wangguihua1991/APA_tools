#!/usr/bin/env python3
"""
APA_grid.py

Visual inspection of individual APA snippets.

Plots the contact submatrix of each anchor pair from APA_stack.py output
without aggregation.

Two views
---------
  Full grid (default: without --focal_anchor)
      Every anchor gets a row and a column (sorted by chromosome, then
      position); each cell is the snippet of that anchor pair.
      Upper triangle = sample 1, lower triangle = sample 2 (transposed).
      With one sample, both triangles show it. Grows as N x N anchors:
      limit with --chroms. Works with no more than 2 samples.

  Single anchor (with --focal_anchor chr2:900000-910000)
      One anchor (locus) against all its partners: rows = partners,
      columns = samples (any number).

Usage
-----
  Full grid (1 or 2 samples):
  python APA_grid.py \\
      --APA_stack   sample1.npy  sample2.npy \\
      --APA_contact sample1.tsv  sample2.tsv \\
      --sample_names sample1 sample2 \\
      --output_prefix apa_grid \\
      --chroms chr1 --color_scale global

  Single anchor (any number of samples):
  python APA_grid.py \\
      --APA_stack   sample1.npy  sample2.npy \\
      --APA_contact sample1.tsv  sample2.tsv \\
      --sample_names sample1 sample2 \\
      --output_prefix apa_snippets \\
      --focal_anchor chr2:900000-910000 --color_scale per_row
"""

import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import argparse
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap, Normalize
from scipy.ndimage import gaussian_filter

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"]  = 42

# ── Custom colormaps (usable via --color just like any matplotlib name) ───────
_CUSTOM_CMAPS = {
    "white_red":    ["#FFFFFF", "#FF0000"],         # white → pure red (Juicebox-style)
    "white_blue":   ["#FFFFFF", "#0000FF"],         # white → pure blue
    "white_green":  ["#FFFFFF", "#006400"],         # white → dark green
    "white_orange": ["#FFFFFF", "#FF6600"],         # white → orange
    "white_purple": ["#FFFFFF", "#6600CC"],         # white → purple
}
for _name, _stops in _CUSTOM_CMAPS.items():
    matplotlib.colormaps.register(
        LinearSegmentedColormap.from_list(_name, _stops), name=_name, force=True
    )

# ============================================================
# Argument parsing
# ============================================================
parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
)

# Required
parser.add_argument("--APA_stack",   required=True, nargs="+",
    help="Path(s) to APA stack (.npy), one per sample: 1-2 for the full grid, "
         "any number with --focal_anchor. [required]")
parser.add_argument("--APA_contact", required=True, nargs="+",
    help="Path(s) to contact TSV (.tsv) from APA_stack.py, one per stack (order must "
         "match --APA_stack). [required]")
parser.add_argument("--output_prefix", required=True,
    help="Prefix for the output PDF ({prefix}.pdf). [required]")

# Sample labels
parser.add_argument("--sample_names", nargs="+",
    help="Sample name(s) shown in the figure. Must match number of inputs. [optional]")

# Chromosome selection
parser.add_argument("--chroms", nargs="+",
    help="Chromosomes to include, e.g. chr1 chr2 chr8. "
         "Default: all chromosomes with pairs in any sample. [optional]")
parser.add_argument("--chrom_order", nargs="+",
    help="Explicit chromosome ordering for the grid axes; chromosomes not listed "
         "follow in natural order. Default: natural order with or without 'chr' "
         "(1..22, X, Y, M, then other contigs). [optional]")

# Cross-sample filtering — low (enrichment) side
parser.add_argument("--cross_filter_low", action="store_true",
    help="Keep only pairs with sufficient enrichment across samples: a pair passes if "
         "at least --cross_low_valid samples have central value >= --cross_abs_low. "
         "NaN pairs are also removed. Pairs matched by genomic coordinates. [optional]")
parser.add_argument("--cross_abs_low", type=float,
    help="With --cross_filter_low: minimum central value to count as 'valid'. "
         "Default: any non-NaN value counts. [optional]")
parser.add_argument("--cross_low_valid", type=int, default=1,
    help="With --cross_filter_low: minimum number of samples that must meet the low "
         "threshold for a pair to be kept (default: 1). [optional]")
parser.add_argument("--cross_filter_low_on", nargs="+", metavar="NAME_OR_INDEX",
    help="With --cross_filter_low: restrict low-filter to these samples (name or 1-based "
         "index). All samples still plotted. Default: all samples. [optional]")

# Cross-sample filtering — high (artifact removal) side
parser.add_argument("--cross_filter_high", action="store_true",
    help="Remove pairs with inflated values (e.g. CNV/SV artifacts): a pair is removed "
         "if at least --cross_high_valid samples exceed --cross_abs_high. "
         "NaN pairs are also removed. [optional]")
parser.add_argument("--cross_abs_high", type=float,
    help="With --cross_filter_high: maximum central value ceiling. [optional]")
parser.add_argument("--cross_high_valid", type=int, default=1,
    help="With --cross_filter_high: minimum number of samples that must exceed the "
         "ceiling for a pair to be removed (default: 1 — remove if ANY sample exceeds). [optional]")
parser.add_argument("--cross_filter_high_on", nargs="+", metavar="NAME_OR_INDEX",
    help="With --cross_filter_high: restrict high-filter to these samples. [optional]")

# Cross-sample NaN filter
parser.add_argument("--cross_filter_NA", action="store_true",
    help="Remove pairs with a NaN central value in ANY sample. "
         "Also triggered automatically by --cross_filter_low/high. [optional]")

# Per-sample filtering
parser.add_argument("--abs_low",  type=float,
    help="Per-sample: keep pairs with central contact value >= this. [optional]")
parser.add_argument("--abs_high", type=float,
    help="Per-sample: keep pairs with central contact value <= this. [optional]")
parser.add_argument("--pct_low",  type=float,
    help="Per-sample: remove pairs below this percentile (0–100). [optional]")
parser.add_argument("--pct_high", type=float,
    help="Per-sample: remove pairs above this percentile (0–100). [optional]")
parser.add_argument("--mad_high", type=float,
    help="Per-sample: remove pairs above median + k×MAD. [optional]")

# Color scale
parser.add_argument("--vmin", type=float,
    help="Minimum color-scale value (fixed range for --color_scale global). [optional]")
parser.add_argument("--vmax", type=float,
    help="Maximum color-scale value (fixed range for --color_scale global). [optional]")
parser.add_argument("--color_scale", choices=["global", "per_row"], default="global",
    help="'global' (default): one range (1-99%%) for all snippets and all samples, one "
         "colorbar; strength comparable everywhere. 'per_row': each row of the single-anchor "
         "figure (one anchor pair) gets its own range and colorbar, shared by all "
         "samples in that row; compare samples within a row, not across rows. In the "
         "full grid, each anchor pair gets its own range. [optional]")
parser.add_argument("--color_center", type=float,
    help="Centre value for diverging colormap (TwoSlopeNorm). [optional]")
parser.add_argument("--color", type=str, default="Reds",
    help="Matplotlib colormap name (default: Reds). [optional]")

# Transforms
parser.add_argument("--gaussian", type=float,
    help="Sigma for NaN-safe Gaussian smoothing per cell. [optional]")
parser.add_argument("--scale_factor", type=float, default=1.0,
    help="Multiply each snippet by this factor, before --log (default: 1), "
         "e.g. 1e6 with --log log10 for log10(count per million). [optional]")
parser.add_argument("--log", choices=["log2","log10"],
    help="Log-transform each snippet (after --scale_factor). Do not use on a stack "
         "already made with APA_stack.py --log2/--log10. [optional]")
parser.add_argument("--pseudocount", type=float, default=0.0,
    help="Pseudocount added before --log (default: 0). [optional]")

# Display
parser.add_argument("--window", type=int,
    help="Show only +/- this many bins around the anchor (crop), e.g. 10 -> 21 x 21. Same unit as APA_stack.py --window; must be <= the stack's window. Default: the full stack. [optional]")
parser.add_argument("--label", type=str, default="count",
    help="Colorbar label (default: count). Log transforms, pseudocount and scale "
         "factors are added automatically, e.g. log2(count). [optional]")
parser.add_argument("--cell_size", type=float, default=1.0,
    help="Inches per snippet cell (default: 1.0). [optional]")

parser.add_argument("--focal_anchor", type=str, metavar="LOCUS",
    help="Single anchor view: plot one anchor against all its pair partners (one row per partner, one "
         "column per sample). LOCUS is chr:start-end (e.g. chr2:1000000-1100000; "
         "a locus that does not match an anchor exactly is matched to the anchor it "
         "overlaps most), or an anchor name/ID if the TSV has name columns. This "
         "anchor is always on the rows of each tile, whatever the BEDPE order. "
         "Without this option: full grid. [optional]")

args = parser.parse_args()

# ============================================================
# Sanity checks
# ============================================================
n_samples  = len(args.APA_stack)
n_contacts = len(args.APA_contact)

if n_samples < 1:
    sys.exit("[ERROR] Provide at least one --APA_stack input.")
if n_samples > 2 and not args.focal_anchor:
    sys.exit(f"[ERROR] The full grid works with no more than 2 samples "
             f"(upper/lower triangle); {n_samples} were given. "
             f"Use --focal_anchor to show all {n_samples} samples side by side.")
if n_contacts != n_samples:
    sys.exit(f"[ERROR] --APA_contact must be given once per stack "
             f"({n_samples} stacks, got {n_contacts} TSVs). Each sample needs its own "
             f"TSV, because its central values are used for filtering.")
if args.sample_names and len(args.sample_names) != n_samples:
    sys.exit(f"[ERROR] --sample_names count must match number of inputs ({n_samples}).")

sample_names = args.sample_names if args.sample_names else [f"sample_{i+1}" for i in range(n_samples)]
if len(set(sample_names)) != len(sample_names):
    sys.exit(f"[ERROR] --sample_names must be unique: {sample_names}")
if args.pct_low is not None and args.pct_high is not None and args.pct_low >= args.pct_high:
    sys.exit(f"[ERROR] --pct_low ({args.pct_low}) must be < --pct_high ({args.pct_high})")
if args.abs_low is not None and args.abs_high is not None and args.abs_low > args.abs_high:
    sys.exit(f"[ERROR] --abs_low ({args.abs_low}) must be <= --abs_high ({args.abs_high})")
if args.scale_factor <= 0:
    sys.exit("[ERROR] --scale_factor must be > 0")
if args.pseudocount < 0:
    sys.exit("[ERROR] --pseudocount must be non-negative")
if args.window is not None and args.window < 0:
    sys.exit("[ERROR] --window must be >= 0")
crop_size = 2 * args.window + 1 if args.window is not None else None   # full width
if args.vmin is not None and args.vmax is not None and args.vmin >= args.vmax:
    sys.exit(f"[ERROR] --vmin ({args.vmin}) must be less than --vmax ({args.vmax})")
if args.cross_abs_low is not None and not args.cross_filter_low:
    print("[WARNING] --cross_abs_low is ignored without --cross_filter_low.")
if args.cross_abs_high is not None and not args.cross_filter_high:
    print("[WARNING] --cross_abs_high is ignored without --cross_filter_high.")
for _flag, _v in [("--cross_low_valid", args.cross_low_valid), ("--cross_high_valid", args.cross_high_valid)]:
    if _v < 1 or _v > n_samples:
        sys.exit(f"[ERROR] {_flag} must be between 1 and {n_samples}")

if args.color_scale == "per_row" and (args.vmin is not None or args.vmax is not None):
    sys.exit("[ERROR] --vmin/--vmax set a fixed range; use them with --color_scale global.")
pair_scale = args.color_scale == "per_row"

# ============================================================
# Default chromosome order
# ============================================================
def _natural_chrom_key(c):
    """Natural order with or without 'chr': 1..22, X, Y, M, then other contigs."""
    name = c[3:] if c.lower().startswith("chr") else c
    if name.isdigit():
        return (0, int(name), "")
    special = {"X": 1, "Y": 2, "M": 3, "MT": 3}
    if name.upper() in special:
        return (1, special[name.upper()], "")
    return (2, 0, c)                              # other contigs, alphabetical

def chrom_key(c):
    """--chrom_order first (in that order), then natural order. Deterministic."""
    if args.chrom_order and c in args.chrom_order:
        return (0, args.chrom_order.index(c), (0, 0, ""))
    return (1, 0, _natural_chrom_key(c))

# ============================================================
# Helpers
# ============================================================
def apply_gaussian(mat, sigma):
    nan_mask = np.isnan(mat)
    mf = np.where(nan_mask, 0.0, mat)
    wt = np.where(nan_mask, 0.0, 1.0)
    sv = gaussian_filter(mf, sigma=sigma)
    sw = gaussian_filter(wt, sigma=sigma)
    with np.errstate(invalid="ignore"):
        out = sv / sw
    out[sw == 0] = np.nan
    return out

_log_warned = False
def apply_log(arr, name, pc):
    global _log_warned
    fin = np.isfinite(arr)
    nonpos = int(((arr + pc) <= 0)[fin].sum())
    if nonpos and not _log_warned:
        neg = bool((arr[fin] < 0).any())
        print(f"[WARNING] Pixels <= 0 become NaN under {name}."
              + (" Negative values: is the stack already log-transformed "
                 "(APA_stack.py --log2/--log10)?" if neg else ""))
        _log_warned = True
    fn = np.log2 if name == "log2" else np.log10
    with np.errstate(divide="ignore", invalid="ignore"):
        out = fn(arr + pc)
    out[~np.isfinite(out)] = np.nan
    return out

def _factor_str(factor):
    import math
    if factor == 1.0:
        return None
    exp = math.log10(factor)
    if abs(exp - round(exp)) < 1e-9:
        return f"×10$^{{{int(round(exp))}}}$"
    return f"×{factor:g}"

def colorbar_label():
    """Base label + log / pseudocount / scale factor, e.g. log10(count ×10^6)."""
    sf  = _factor_str(args.scale_factor)
    pc  = f" + {args.pseudocount:g}" if (args.pseudocount and args.log) else ""
    inner = f"{args.label} {sf}" if sf else args.label
    label = f"{args.log}({inner}{pc})" if args.log else inner
    return label

def save_figure(fig, prefix):
    """Save the figure as PDF only (no pixel-size limit, unlike PNG)."""
    fig.savefig(f"{prefix}.pdf", bbox_inches="tight")
    print(f"Saved: {prefix}.pdf")

# ============================================================
# Load stacks and TSVs
# ============================================================
print("=" * 80)
print(f"Loading {n_samples} sample(s)…")

PAIR_COLS = ["chr1","start1","end1","chr2","start2","end2"]

all_stacks = []
all_dfs    = []
all_values = []

for i, (sp, cp, sn) in enumerate(zip(args.APA_stack, args.APA_contact, sample_names)):
    print(f"\n[{sn}]  stack: {sp}  |  TSV: {cp}")
    stack = np.load(sp)

    df = pd.read_csv(cp, sep="\t", dtype={"chr1": str, "chr2": str})
    _need = PAIR_COLS + ["central_value"]
    _miss = [c for c in _need if c not in df.columns]
    if _miss:
        sys.exit(f"[ERROR] TSV '{cp}' is missing column(s) {_miss}; use the TSV "
                 f"written by APA_stack.py --out_contact.")

    if stack.shape[0] != len(df):
        sys.exit(f"[ERROR] Stack ({stack.shape[0]} slices) and TSV ({len(df)} rows) "
                 f"size mismatch for '{sn}'.")

    vals = pd.to_numeric(df["central_value"], errors="coerce").to_numpy()
    print(f"  Stack: {stack.shape}  |  Pairs: {len(df)}")
    if crop_size is not None and crop_size > stack.shape[1]:
        sys.exit(f"[ERROR] --window ({args.window}) is larger than the stack's window "
                 f"({stack.shape[1] // 2}) for '{sn}'")
    if all_stacks and stack.shape[1:] != all_stacks[0].shape[1:]:
        sys.exit(f"[ERROR] '{sn}' has window {stack.shape[1]} but '{sample_names[0]}' has "
                 f"{all_stacks[0].shape[1]}; use stacks made with the same --window.")

    all_stacks.append(stack)
    all_dfs.append(df)
    all_values.append(vals)

# ============================================================
# Cross-sample filtering  (ported from APA_pileup.py)
# ============================================================
cross_keep = [np.ones(len(df), dtype=bool) for _, _, df in
              zip(all_stacks, all_values, all_dfs)]   # start: keep everything

# Also runs for a single sample, so thresholds are applied, not skipped
any_cross_filter = (args.cross_filter_low or args.cross_filter_high
                    or args.cross_filter_NA)

def _resolve_filter_on(tokens, snames, ns, argname):
    if not tokens:
        return list(range(ns))
    out = []
    for t in tokens:
        if t.isdigit():
            idx = int(t) - 1
            if not (0 <= idx < ns):
                sys.exit(f"[ERROR] {argname} index {t} out of range (1–{ns})")
            out.append(idx)
        else:
            if t not in snames:
                sys.exit(f"[ERROR] {argname} name '{t}' not in sample names: {snames}")
            out.append(snames.index(t))
    return sorted(set(out))

if any_cross_filter:
    # Build merged table: pair coordinates + per-sample central values
    pair_tables = []
    for i, (df, vals) in enumerate(zip(all_dfs, all_values)):
        avail = [c for c in PAIR_COLS if c in df.columns]
        if len(avail) < 2:
            sys.exit(f"[ERROR] Cross-filter needs ≥2 of {PAIR_COLS} in TSV for '{sample_names[i]}'.")
        tmp = df[avail].copy()
        tmp["_row"]    = np.arange(len(df))
        tmp[f"_val_{i}"] = vals
        pair_tables.append((tmp, avail))

    common_cols = pair_tables[0][1]
    for _, avail in pair_tables[1:]:
        common_cols = [c for c in common_cols if c in avail]
    if len(common_cols) < 2:
        sys.exit(f"[ERROR] No common coordinate columns across TSV files: {common_cols}")

    print(f"\nCross-sample filter — matching pairs by: {common_cols}")
    merged = (pair_tables[0][0][common_cols + ["_row", "_val_0"]]
              .rename(columns={"_row": "_row_0"}))
    for i in range(1, n_samples):
        tmp = (pair_tables[i][0][common_cols + ["_row", f"_val_{i}"]]
               .rename(columns={"_row": f"_row_{i}"}))
        merged = merged.merge(tmp, on=common_cols, how="outer")

    pass_mask = pd.Series(np.ones(len(merged), dtype=bool))

    # --- Low filter ---
    if args.cross_filter_low:
        low_idx = _resolve_filter_on(args.cross_filter_low_on, sample_names,
                                     n_samples, "--cross_filter_low_on")
        if args.cross_low_valid > len(low_idx):
            sys.exit(f"[ERROR] --cross_low_valid ({args.cross_low_valid}) > number of "
                     f"samples checked ({len(low_idx)}); no pair could pass.")
        print(f"  [Low]  cross_abs_low={args.cross_abs_low}, "
              f"cross_low_valid={args.cross_low_valid}, "
              f"on={[sample_names[j] for j in low_idx]}")
        n_valid = pd.Series(np.zeros(len(merged), dtype=int))
        for i in low_idx:
            ok = ~merged[f"_val_{i}"].isna()
            if args.cross_abs_low is not None:
                ok &= merged[f"_val_{i}"] >= args.cross_abs_low
            n_valid += ok.astype(int)
        low_mask = n_valid >= args.cross_low_valid
        print(f"       Pairs passing: {low_mask.sum()} / {len(merged)}")
        pass_mask &= low_mask

    # --- High filter ---
    if args.cross_filter_high:
        high_idx = _resolve_filter_on(args.cross_filter_high_on, sample_names,
                                      n_samples, "--cross_filter_high_on")
        if args.cross_high_valid > len(high_idx):
            sys.exit(f"[ERROR] --cross_high_valid ({args.cross_high_valid}) > number of "
                     f"samples checked ({len(high_idx)}); no pair could be removed.")
        print(f"  [High] cross_abs_high={args.cross_abs_high}, "
              f"cross_high_valid={args.cross_high_valid}, "
              f"on={[sample_names[j] for j in high_idx]}")
        n_art = pd.Series(np.zeros(len(merged), dtype=int))
        for i in high_idx:
            if args.cross_abs_high is not None:
                is_art = (~merged[f"_val_{i}"].isna()) & (merged[f"_val_{i}"] > args.cross_abs_high)
            else:
                is_art = pd.Series(np.zeros(len(merged), dtype=bool))
            n_art += is_art.astype(int)
        high_mask = n_art < args.cross_high_valid
        print(f"       Pairs passing: {high_mask.sum()} / {len(merged)}")
        pass_mask &= high_mask

    # --- Global NaN sync ---
    any_nan = pd.Series(np.zeros(len(merged), dtype=bool))
    missing = pd.Series(np.zeros(len(merged), dtype=bool))
    for i in range(n_samples):
        has_pair = merged[f"_row_{i}"].notna()
        is_nan   = merged[f"_val_{i}"].isna()
        any_nan |= (has_pair & is_nan)
        missing |= ~has_pair
    n_nan_rm  = (pass_mask & any_nan).sum()
    n_miss_rm = (pass_mask & missing & ~any_nan).sum()
    pass_mask &= ~any_nan & ~missing
    if n_nan_rm > 0:
        print(f"  Global NaN sync removed {n_nan_rm} pairs (NaN in ≥1 sample)")
    if n_miss_rm > 0:
        print(f"  Missing-pair sync removed {n_miss_rm} pairs (absent from ≥1 sample)")

    print(f"  Pairs after all cross-filters: {pass_mask.sum()} / {len(merged)}")

    for i in range(n_samples):
        rcol = f"_row_{i}"
        kept_rows = merged.loc[pass_mask & merged[rcol].notna(), rcol].astype(int).values
        mask_i = np.zeros(len(all_dfs[i]), dtype=bool)
        mask_i[kept_rows] = True
        cross_keep[i] = mask_i


# Apply cross_keep before per-sample filtering
for i in range(n_samples):
    if not cross_keep[i].all():
        n_rm = (~cross_keep[i]).sum()
        print(f"  [{sample_names[i]}] Cross-filter removed {n_rm} pairs "
              f"(remaining: {cross_keep[i].sum()})")
        all_stacks[i] = all_stacks[i][cross_keep[i]]
        all_values[i] = all_values[i][cross_keep[i]]
        all_dfs[i]    = all_dfs[i][cross_keep[i]].reset_index(drop=True)

# ============================================================
# Per-sample filtering
# ============================================================
def filter_sample(stack, values, df, sname):
    # Pairs with an all-NaN snippet (e.g. SV-excluded) have nothing to show
    has_data = np.isfinite(stack).any(axis=(1, 2))
    if not has_data.all():
        print(f"  [{sname}] Pairs with no data (all-NaN snippet) removed: {int((~has_data).sum())}")
        stack, values, df = stack[has_data], values[has_data], df[has_data].reset_index(drop=True)
    keep = np.ones(len(values), dtype=bool)
    _any = any(v is not None for v in (args.abs_low, args.abs_high, args.pct_low,
                                       args.pct_high, args.mad_high))
    if _any and np.isnan(values).any():
        print(f"  [{sname}] Pairs with NaN central value removed by per-sample filter: "
              f"{int(np.isnan(values).sum())}")
    if args.abs_low  is not None: keep &= values >= args.abs_low
    if args.abs_high is not None: keep &= values <= args.abs_high
    if args.pct_low  is not None: keep &= values >= np.nanpercentile(values, args.pct_low)
    if args.pct_high is not None: keep &= values <= np.nanpercentile(values, args.pct_high)
    if args.mad_high is not None:
        med = np.nanmedian(values)
        mad = np.nanmedian(np.abs(values - med))
        if mad == 0:
            print(f"  [{sname}] [WARNING] MAD = 0: --mad_high removes every pair above the median.")
        keep &= values <= med + args.mad_high * mad
    n_rm = (~keep).sum()
    if n_rm:
        print(f"  [{sname}] Per-sample filter removed {n_rm} pairs  (remaining: {keep.sum()})")
    return stack[keep], values[keep], df[keep].reset_index(drop=True)

filtered = []
for i, sn in enumerate(sample_names):
    s, v, d = filter_sample(all_stacks[i], all_values[i], all_dfs[i], sn)
    filtered.append((s, v, d))

# ============================================================
# Determine chromosomes to plot
# ============================================================
# All chromosomes with at least one pair in any sample (pairs missing from a
# sample are drawn as grey tiles, so nothing needs to be dropped)
chrom_set = set()
for _, _, df in filtered:
    chrom_set |= set(df["chr1"].unique()) | set(df["chr2"].unique())

if args.chroms:
    chrom_set = chrom_set & set(args.chroms)
    if not chrom_set:
        sys.exit("[ERROR] --chroms selected no chromosomes that have pairs.")

chroms    = sorted(chrom_set, key=chrom_key)
N         = len(chroms)
c2i       = {c: i for i, c in enumerate(chroms)}

print(f"\nChromosomes in grid ({N}): {chroms}")

# ============================================================
# Shared display constants
# ============================================================
GREY_MISS  = "#F5F5F5"

cmap = plt.get_cmap(args.color)

def make_norm(vmin, vmax):
    if args.color_center is not None and vmin < args.color_center < vmax:
        return TwoSlopeNorm(vmin=vmin, vcenter=args.color_center, vmax=vmax)
    return Normalize(vmin=vmin, vmax=vmax)

PANEL_SIZE = filtered[0][0].shape[1]   # snippet size from stack shape (n, PS, PS)

# ============================================================
# Anchor list and per-pair windows
# ============================================================
# Collect unique anchors from ALL samples combined
# Only include anchors whose chromosome is in the filtered `chroms` list
chrom_set_fast = set(chroms)
anchor_set = set()
for _, _, df in filtered:
    for _, row in df.iterrows():
        if row["chr1"] in chrom_set_fast:
            anchor_set.add((row["chr1"], int(row["start1"]), int(row["end1"])))
        if row["chr2"] in chrom_set_fast:
            anchor_set.add((row["chr2"], int(row["start2"]), int(row["end2"])))

anchors = sorted(anchor_set, key=lambda a: (chrom_key(a[0]), a[1], a[2]))
N_anc   = len(anchors)
a2i     = {a: i for i, a in enumerate(anchors)}
anc_chr = [a[0] for a in anchors]

print(f"  Unique anchors: {N_anc}")
for ch in chroms:
    cnt = sum(1 for a in anchors if a[0] == ch)
    print(f"    {ch}: {cnt}")

# ---- Anchor ID detection ------------------------------------------------
# Look for name/ID columns in the TSVs (checked in priority order).
# Candidates: name1/name2, id1/id2, peak1/peak2, anchor1/anchor2, label1/label2
_ID_CANDIDATES = [("name1","name2"), ("id1","id2"), ("peak1","peak2"),
                  ("anchor1","anchor2"), ("label1","label2"),
                  ("feature1","feature2"), ("gene1","gene2")]

anchor_ids = {}   # (chr, start, end) → ID string
_id_col_used = None
for col1, col2 in _ID_CANDIDATES:
    for _, _, df in filtered:
        if col1 in df.columns and col2 in df.columns:
            _id_col_used = (col1, col2)
            break
    if _id_col_used:
        break

if _id_col_used:
    col1, col2 = _id_col_used
    print(f"  Anchor ID columns found: {col1} / {col2}")
    for _, _, df in filtered:
        if col1 not in df.columns: continue
        for _, row in df.iterrows():
            a1 = (row["chr1"], int(row["start1"]), int(row["end1"]))
            a2 = (row["chr2"], int(row["start2"]), int(row["end2"]))
            if a1 in a2i and a1 not in anchor_ids:
                anchor_ids[a1] = str(row[col1])
            if a2 in a2i and a2 not in anchor_ids:
                anchor_ids[a2] = str(row[col2])
else:
    print("  No anchor ID columns found — using auto-generated IDs (A1, A2, …)")

def _anc_id(a, idx):
    """Return the best available label for anchor a (index idx)."""
    if a in anchor_ids:
        return anchor_ids[a]
    # auto-generated: chromosome prefix + sequential number within chrom
    return f"A{idx+1}"

# For each sample, build dict (ai, aj) → PS×PS window  (ai < aj)
def central_display(v):
    """TSV central value in the same space as the tiles (scale, then log)."""
    v = float(v) * args.scale_factor
    if args.log:
        with np.errstate(divide="ignore", invalid="ignore"):
            v = float((np.log2 if args.log == "log2" else np.log10)(v + args.pseudocount))
    return v if np.isfinite(v) else np.nan

def fmt_central(v):
    return "NA" if not np.isfinite(v) else f"{v:.3g}"

def build_anchor_apas(stack, values, df):
    cell = {}
    cval = {}
    for idx, row in df.iterrows():
        a1 = (row["chr1"], int(row["start1"]), int(row["end1"]))
        a2 = (row["chr2"], int(row["start2"]), int(row["end2"]))
        if a1 not in a2i or a2 not in a2i: continue
        i1, i2 = a2i[a1], a2i[a2]
        if i1 == i2: continue
        win = stack[idx].astype(float)
        if args.scale_factor != 1.0:
            win = win * args.scale_factor
        if args.log:
            win = apply_log(win, args.log, args.pseudocount)
        if args.gaussian:
            win = apply_gaussian(win, args.gaussian)
        if crop_size is not None:
            c = PANEL_SIZE // 2; h = args.window
            win = win[c-h:c+h+1, c-h:c+h+1]
        key = (i1, i2) if i1 < i2 else (i2, i1)
        if key in cell:
            dup_keys.add(key)
        cell[key] = win if i1 < i2 else win.T
        cval[key] = central_display(values[idx])
    return cell, cval

dup_keys = set()

print("\nBuilding per-anchor APA windows…")
anchor_apas = []
anchor_vals = []    # per sample: key -> central value (TSV), display space
for i, sn in enumerate(sample_names):
    s, v, d = filtered[i]
    print(f"  [{sn}]", end=" ", flush=True)
    ca, cv = build_anchor_apas(s, v, d)
    anchor_apas.append(ca)
    anchor_vals.append(cv)
    print(f"→ {len(ca)} pairs")
if dup_keys:
    print(f"[WARNING] {len(dup_keys)} anchor pair(s) listed in both orders (A-B and B-A); "
          "the grid shows only the last one.")

# Color scale
all_finite = []
for ca in anchor_apas:
    for arr in ca.values():
        v = arr[np.isfinite(arr)]
        if len(v): all_finite.append(v)
all_finite = np.concatenate(all_finite) if all_finite else np.array([0., 1.])
vmin_global = args.vmin if args.vmin is not None else float(np.nanpercentile(all_finite, 1))
vmax_global = args.vmax if args.vmax is not None else float(np.nanpercentile(all_finite, 99))
if vmin_global >= vmax_global: vmax_global = vmin_global + 1e-9
norm = make_norm(vmin_global, vmax_global)
if pair_scale:
    print("\nColor scale: per row (one anchor pair; shared across samples)")
else:
    print(f"\nColor scale: global, vmin={vmin_global:.4g}, vmax={vmax_global:.4g}")

_pair_norms = {}
def pair_norm(key):
    """1-99% range of one anchor pair, pooled over all samples that have it."""
    if key not in _pair_norms:
        v = [a[np.isfinite(a)] for ca in anchor_apas if key in ca for a in [ca[key]]]
        v = np.concatenate(v) if v else np.array([])
        if len(v) >= 2:
            lo, hi = float(np.percentile(v, 1)), float(np.percentile(v, 99))
            _pair_norms[key] = make_norm(lo, hi if hi > lo else lo + 1e-9)
        else:
            _pair_norms[key] = norm
    return _pair_norms[key]

# ============================================================
# SINGLE ANCHOR — one anchor vs all partners (rows) x samples (columns)
# ============================================================
if args.focal_anchor:
    import re as _re_focal
    import matplotlib.colors as _mc_f
    from matplotlib.patches import Rectangle as _Rect
    from matplotlib.cm import ScalarMappable as _SM

    PS   = crop_size if crop_size is not None else PANEL_SIZE
    spec = args.focal_anchor.strip()

    # ---- Resolve the chosen anchor (name/ID or chr:start-end) ----
    _focal_anchor = None
    for _a, _aid in anchor_ids.items():
        if _aid == spec:
            _focal_anchor = _a; break
    if _focal_anchor is None:
        _m = _re_focal.match(r'^([\w.]+):(\d+)[-–](\d+)$', spec.replace(",", ""))
        if _m:
            _fc, _fs, _fe = _m.group(1), int(_m.group(2)), int(_m.group(3))
            _exact = (_fc, _fs, _fe)
            if _exact in a2i:
                _focal_anchor = _exact
            else:
                _best_ov, _best_a = 0, None
                for _a in anchors:
                    if _a[0] != _fc: continue
                    _ov = min(_a[2], _fe) - max(_a[1], _fs)
                    if _ov > _best_ov:
                        _best_ov, _best_a = _ov, _a
                if _best_a:
                    _focal_anchor = _best_a
                    print(f"[INFO] --focal_anchor '{spec}' fuzzy-matched → "
                          f"{_focal_anchor[0]}:{_focal_anchor[1]}-{_focal_anchor[2]}")
    if _focal_anchor is None or _focal_anchor not in a2i:
        sys.exit(f"[ERROR] --focal_anchor '{spec}' matches no anchor left after filtering "
                 f"({N_anc} anchors left).\n"
                 f"  Use chr:start-end or an anchor name/ID; check the locus, or loosen the filters.")
    focal_idx, focal_anchor = a2i[_focal_anchor], _focal_anchor

    # ---- Shared label helper ----
    def _anchor_txt(_i, _a):
        """Region (and ID, if the TSV has one) of an anchor, e.g. 'P1 1:0.90-0.91M'."""
        _pos = f"{_a[0].replace('chr','')}:{_a[1]/1e6:.2f}-{_a[2]/1e6:.2f}M"
        _id  = _anc_id(_a, _i)
        return _pos if _id == f"A{_i+1}" else f"{_id} {_pos}"

    def _partner_lbl(_pi, _pa):
        # Both anchors of the pair: chosen anchor = tile rows, partner = tile columns
        return (f"{_anchor_txt(focal_idx, focal_anchor)} (rows)\n"
                f"{_anchor_txt(_pi, _pa)} (cols)")

    _grey_f  = np.array(_mc_f.to_rgba(GREY_MISS))
    CELL     = args.cell_size
    COL_GAP  = 2
    ROW_GAP  = 2


    focal_lbl = _anc_id(focal_anchor, focal_idx)
    focal_pos = f"{focal_anchor[0]}:{focal_anchor[1]}-{focal_anchor[2]}"

    _out_prefix = args.output_prefix

    print(f"\nSingle anchor: {focal_lbl}  ({focal_pos})  [index {focal_idx}]")

    # ---- Collect partners with data in ≥1 sample ----
    partner_list = []
    for _pi in range(N_anc):
        if _pi == focal_idx: continue
        _key = (focal_idx, _pi) if focal_idx < _pi else (_pi, focal_idx)
        if any(_key in anchor_apas[_si] for _si in range(n_samples)):
            partner_list.append((_pi, anchors[_pi]))

    N_partners = len(partner_list)
    print(f"  Partners with APA data: {N_partners}")
    if N_partners == 0:
        sys.exit(f"[ERROR] Anchor {focal_pos} has no partners with data "
                 "(after filtering).")

    # ---- Canvas dimensions: rows = partners, cols = samples ----
    total_w = n_samples  * PS + max(0, n_samples  - 1) * COL_GAP
    total_h = N_partners * PS + max(0, N_partners - 1) * ROW_GAP

    # ---- Build RGBA (global norm, or one norm per partner row) ----
    rgba_f = np.ones((total_h, total_w, 4), dtype=np.float32)   # default: white (gaps)

    for _t, (_pi, _pa) in enumerate(partner_list):
        _r0   = _t * (PS + ROW_GAP)          # partner → row
        _key  = (focal_idx, _pi) if focal_idx < _pi else (_pi, focal_idx)
        _flip = focal_idx > _pi
        for _si in range(n_samples):
            _c0 = _si * (PS + COL_GAP)        # sample → column
            if _key in anchor_apas[_si]:
                _win = anchor_apas[_si][_key].copy()
                if _flip: _win = _win.T
                _nc = pair_norm(_key) if pair_scale else norm
                rgba_f[_r0:_r0 + PS, _c0:_c0 + PS] = cmap(_nc(_win))
            else:
                rgba_f[_r0:_r0 + PS, _c0:_c0 + PS] = _grey_f

    # ---- Figure ----
    _fs  = max(2.5, min(CELL * 4.0, 7.5))
    _ctr = PS // 2

    # Left margin: partner labels (can be long); Top: sample names (shorter)
    _max_prt_chars = max(
        (max(len(_l) for _l in _partner_lbl(_pi, _pa).split('\n')) for _pi, _pa in partner_list),
        default=6
    )
    _max_smp_chars = max((len(s) for s in sample_names), default=4)
    mg_left  = max(1.0, _max_prt_chars * _fs * 0.013 + 0.3)
    mg_right = 2.2 if pair_scale else 1.5
    mg_top   = max(0.5, _max_smp_chars * _fs * 0.013 + 0.2)
    mg_bot   = 0.3

    canvas_w_in = total_w / PS * CELL
    canvas_h_in = total_h / PS * CELL
    fig_w = canvas_w_in + mg_left + mg_right
    fig_h = canvas_h_in + mg_top  + mg_bot

    fig = plt.figure(figsize=(fig_w, fig_h))
    _left   = mg_left   / fig_w
    _bottom = mg_bot    / fig_h
    _width  = canvas_w_in / fig_w
    _height = canvas_h_in / fig_h
    ax = fig.add_axes([_left, _bottom, _width, _height])

    ax.imshow(rgba_f, aspect="equal", interpolation="nearest", origin="upper")
    ax.set_xlim(-0.5, total_w - 0.5)
    ax.set_ylim(total_h - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for _sp in ax.spines.values():
        _sp.set_edgecolor("#1a1a1a"); _sp.set_linewidth(0.8)

    # ---- Cell frames + crosshairs ----
    for _t, (_pi, _pa) in enumerate(partner_list):
        _r0  = _t * (PS + ROW_GAP)
        _key = (focal_idx, _pi) if focal_idx < _pi else (_pi, focal_idx)
        for _si in range(n_samples):
            _c0 = _si * (PS + COL_GAP)
            ax.add_patch(_Rect(
                (_c0 - 0.5, _r0 - 0.5), PS, PS,
                linewidth=0.5, edgecolor="#555555",
                facecolor="none", zorder=10
            ))
            if _key in anchor_apas[_si]:
                _py = _r0 + _ctr; _px = _c0 + _ctr
                ax.plot([_c0 - 0.5, _c0 + PS - 0.5], [_py, _py],
                        color="#888888", lw=0.3, ls="--", zorder=6)
                ax.plot([_px, _px], [_r0 - 0.5, _r0 + PS - 0.5],
                        color="#888888", lw=0.3, ls="--", zorder=6)

    # ---- Central value (TSV) in the top-left corner of each tile ----
    for _t, (_pi, _pa) in enumerate(partner_list):
        _r0  = _t * (PS + ROW_GAP)
        _key = (focal_idx, _pi) if focal_idx < _pi else (_pi, focal_idx)
        for _si in range(n_samples):
            if _key in anchor_vals[_si]:
                _c0 = _si * (PS + COL_GAP)
                ax.text(_c0 + 0.3, _r0 + 0.3, fmt_central(anchor_vals[_si][_key]),
                        ha="left", va="top", fontsize=3 * max(3, _fs * 0.9), color="#111111",
                        zorder=12, bbox=dict(boxstyle="square,pad=0.15", fc="white",
                                             alpha=0.7, lw=0))

    # ---- Partner labels on left (y-axis, one per row) ----
    for _t, (_pi, _pa) in enumerate(partner_list):
        _r0 = _t * (PS + ROW_GAP)
        ax.text(-2, _r0 + _ctr, _partner_lbl(_pi, _pa),
                ha="right", va="center", fontsize=_fs, color="#222222",
                transform=ax.transData, clip_on=False)

    # ---- Sample labels at top (x-axis, one per column) ----
    for _si, _sn in enumerate(sample_names):
        _c0 = _si * (PS + COL_GAP)
        ax.text(_c0 + _ctr, -2, _sn[:24],
                ha="center", va="bottom",
                fontsize=min(7, max(3.5, CELL * 5.5)),
                fontweight="bold", color="#CC0000",
                transform=ax.transData, clip_on=False)

    # ---- Colorbar(s) ----
    if not pair_scale:
        _sm_f = _SM(cmap=cmap, norm=norm); _sm_f.set_array([])
        _cb_ax = fig.add_axes([
            _left + _width + 0.05 / fig_w,
            _bottom + _height * 0.15,
            max(0.008, 0.55 / fig_w),
            _height * 0.70
        ])
        _cb = fig.colorbar(_sm_f, cax=_cb_ax)
        _cb.set_label(colorbar_label(), fontsize=7)
        _cb.ax.tick_params(labelsize=6)
    else:
        # one colorbar per partner row, beside that row
        from matplotlib.ticker import MaxNLocator
        for _t, (_pi, _pa) in enumerate(partner_list):
            _r0  = _t * (PS + ROW_GAP)
            _key = (focal_idx, _pi) if focal_idx < _pi else (_pi, focal_idx)
            _sm_r = _SM(cmap=cmap, norm=pair_norm(_key)); _sm_r.set_array([])
            _yb = _bottom + _height * (total_h - (_r0 + PS)) / total_h
            _hh = _height * PS / total_h
            _cax = fig.add_axes([_left + _width + 0.08 / fig_w, _yb + _hh * 0.1,
                                 max(0.006, 0.12 / fig_w), _hh * 0.8])
            _cbr = fig.colorbar(_sm_r, cax=_cax)
            _cbr.locator = MaxNLocator(3); _cbr.update_ticks()
            _cbr.ax.tick_params(labelsize=max(3, _fs * 0.8), length=2, pad=1)
        fig.text(_left + _width + 0.08 / fig_w, _bottom + _height + 0.02 / fig_h,
                 colorbar_label(), fontsize=6, va="bottom", ha="left")

    # ---- Save ----
    save_figure(fig, _out_prefix)
    plt.close(fig)

    print("\nDone (single anchor).")
    sys.exit(0)
# ============================================================
# END single anchor — otherwise the full N×N grid below
# ============================================================

PS_PLOT  = crop_size if crop_size is not None else PANEL_SIZE
PS       = PS_PLOT
CELL     = args.cell_size
PAIR_GAP = 2   # uniform white gap between all cells

# Pixel start offset for each anchor
offsets = []
pos = 0
for i in range(N_anc):
    offsets.append(pos)
    if i < N_anc - 1:
        pos += PS + PAIR_GAP
total_px = offsets[-1] + PS

# Build RGBA image (global norm, or one norm per anchor pair)
import matplotlib.colors as mcolors
grey_miss_arr = np.array(mcolors.to_rgba(GREY_MISS))
white_arr     = np.array([1., 1., 1., 1.])

_gb = total_px * total_px * 4 * 4 / 1e9
if _gb > 2:
    sys.exit(f"[ERROR] Full grid of {N_anc} x {N_anc} anchors would need about "
             f"{_gb:,.0f} GB of memory. Use --focal_anchor, or limit with --chroms.")
rgba = np.ones((total_px, total_px, 4), dtype=np.float32)   # default: white (gutters)

for ri in range(N_anc):
    for ci in range(N_anc):
        r0, r1 = offsets[ri], offsets[ri] + PS
        c0, c1 = offsets[ci], offsets[ci] + PS
        if ri == ci:
            rgba[r0:r1, c0:c1] = white_arr   # self-diagonal blank
            continue
        sidx = 0 if (ri < ci or n_samples == 1) else min(1, n_samples - 1)
        key  = (ri, ci) if ri < ci else (ci, ri)
        ca   = anchor_apas[sidx]
        if key in ca:
            apa = ca[key] if ri < ci else ca[key].T
            _norm = pair_norm(key) if pair_scale else norm
            rgba[r0:r1, c0:c1] = cmap(_norm(apa))
        else:
            rgba[r0:r1, c0:c1] = grey_miss_arr   # missing pair → grey

# ---- Figure ----
margin_left  = max(1.2, CELL * 2)
margin_right = 1.5
margin_top   = max(0.8, CELL * 2)
margin_bot   = 0.4

canvas_inch = total_px / PS * CELL
fig_w = canvas_inch + margin_left + margin_right
fig_h = canvas_inch + margin_top  + margin_bot

fig = plt.figure(figsize=(fig_w, fig_h))
left   = margin_left  / fig_w
bottom = margin_bot   / fig_h
width  = canvas_inch  / fig_w
height = canvas_inch  / fig_h
ax = fig.add_axes([left, bottom, width, height])

ax.imshow(rgba, aspect="equal", interpolation="nearest", origin="upper")
ax.set_xlim(-0.5, total_px - 0.5)
ax.set_ylim(total_px - 0.5, -0.5)

for sp in ax.spines.values():
    sp.set_edgecolor("#1a1a1a"); sp.set_linewidth(1.0)

# ---- Cell frames (all non-diagonal cells) ----
from matplotlib.patches import Rectangle
ctr = PS // 2
for ri in range(N_anc):
    for ci in range(N_anc):
        if ri == ci:
            continue   # skip self-diagonal
        x0 = offsets[ci] - 0.5
        y0 = offsets[ri] - 0.5
        ax.add_patch(Rectangle(
            (x0, y0), PS, PS,
            linewidth=0.5, edgecolor="#555555",
            facecolor="none", zorder=10
        ))

# ---- Centre crosshairs ----
for ri in range(N_anc):
    for ci in range(N_anc):
        if ri == ci:
            continue
        sidx = 0 if (ri < ci or n_samples == 1) else min(1, n_samples - 1)
        key  = (ri, ci) if ri < ci else (ci, ri)
        if key not in anchor_apas[sidx]:
            continue
        py = offsets[ri] + ctr
        px = offsets[ci] + ctr
        ax.plot([offsets[ci] - 0.5, offsets[ci] + PS - 0.5], [py, py],
                color="#888888", lw=0.3, ls="--", zorder=6)
        ax.plot([px, px], [offsets[ri] - 0.5, offsets[ri] + PS - 0.5],
                color="#888888", lw=0.3, ls="--", zorder=6)

# ---- Central value (TSV) in the top-left corner of each cell ----
fs_val = 3 * max(2.5, min(CELL * 3.5, 7))
for ri in range(N_anc):
    for ci in range(N_anc):
        if ri == ci:
            continue
        sidx = 0 if (ri < ci or n_samples == 1) else min(1, n_samples - 1)
        key  = (ri, ci) if ri < ci else (ci, ri)
        if key in anchor_vals[sidx]:
            ax.text(offsets[ci] + 0.3, offsets[ri] + 0.3, fmt_central(anchor_vals[sidx][key]),
                    ha="left", va="top", fontsize=fs_val, color="#111111", zorder=12,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", alpha=0.7, lw=0))

# ---- Chromosome block labels ----
seen_ch = {}
for idx, ch in enumerate(anc_chr):
    seen_ch.setdefault(ch, []).append(idx)

chrom_tick_pos = []
chrom_tick_lbl = []
for ch, idxs in seen_ch.items():
    start_px = offsets[idxs[0]]
    end_px   = offsets[idxs[-1]] + PS
    mid_px   = (start_px + end_px) / 2 - 0.5
    chrom_tick_pos.append(mid_px)
    chrom_tick_lbl.append(ch.replace("chr", ""))

fs_chr = max(6, min(CELL * 7, 14))

ax.set_xticks(chrom_tick_pos)
ax.set_xticklabels(chrom_tick_lbl, fontsize=fs_chr, fontweight="bold")
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")
ax.tick_params(axis="x", which="major", length=5, top=True, bottom=False)

ax.set_yticks(chrom_tick_pos)
ax.set_yticklabels(chrom_tick_lbl, fontsize=fs_chr, fontweight="bold",
                   rotation=0, va="center")
ax.yaxis.set_ticks_position("left")
ax.tick_params(axis="y", which="major", length=5, left=True, right=False)

# ---- Anchor-level tick labels ----
# Use IDs when available; always append chr:pos so the genomic location is clear.
def anchor_label(a, idx):
    pos_str = f"{a[0].replace('chr','')}:{a[1]/1e6:.2f}M"
    aid = _anc_id(a, idx)
    # If the ID is just the auto-generated fallback, show pos only
    if aid == f"A{idx+1}":
        return pos_str
    return f"{aid}\n{pos_str}"

anc_labels   = [anchor_label(a, i) for i, a in enumerate(anchors)]
anc_tick_pos = [offsets[i] + ctr for i in range(N_anc)]
fs_anc = max(2, min(CELL * 3.5, 7))

if CELL >= 0.25:
    from matplotlib.ticker import FixedLocator, FixedFormatter
    ax.xaxis.set_minor_locator(FixedLocator(anc_tick_pos))
    ax.xaxis.set_minor_formatter(FixedFormatter(anc_labels))
    ax.tick_params(axis="x", which="minor",
                   top=False, bottom=True, length=3,
                   labelsize=fs_anc, rotation=90, labelbottom=True)
    ax.yaxis.set_minor_locator(FixedLocator(anc_tick_pos))
    ax.yaxis.set_minor_formatter(FixedFormatter(anc_labels))
    ax.tick_params(axis="y", which="minor",
                   left=False, right=True, length=3,
                   labelsize=fs_anc, labelright=True)

# ---- Sample annotations ----
ax_top = bottom + height
fig.text(left + width * 0.75, ax_top + 0.01 / fig_h,
         f"Upper △: {sample_names[0]}",
         ha="center", va="bottom", transform=fig.transFigure,
         fontsize=min(8, max(5, CELL * 7)), fontweight="bold", color="#CC0000")
if n_samples == 2:
    fig.text(left + width * 0.25, ax_top + 0.01 / fig_h,
             f"Lower ▽: {sample_names[1]}",
             ha="center", va="bottom", transform=fig.transFigure,
             fontsize=min(8, max(5, CELL * 7)), fontweight="bold", color="#CC0000")

# ---- Colorbar ----
from matplotlib.cm import ScalarMappable
sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cb_left   = left + width + 0.05 / fig_w
cb_bottom = bottom + height * 0.2
cb_height = height * 0.6
cb_width  = max(0.008, 0.6 / fig_w)
cbar_ax = fig.add_axes([cb_left, cb_bottom, cb_width, cb_height])
cb = fig.colorbar(sm, cax=cbar_ax)
if pair_scale:
    cb.set_ticks([])   # one range per pair: values shown per row in --focal_anchor mode
    cb.set_label(colorbar_label() + "\n(per-row scale; values in --focal_anchor)", fontsize=7)
else:
    cb.set_label(colorbar_label(), fontsize=7)
cb.ax.tick_params(labelsize=6)

save_figure(fig, args.output_prefix)
plt.close(fig)
print("\nDone.")
