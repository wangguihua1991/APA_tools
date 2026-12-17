#!/usr/bin/env python3
"""
APA_pileup.py

Aggregate Peak Analysis (pile-up) of APA stacks.

Aggregates the snippets of each sample (output of APA_stack.py) into one
APA heatmap; several samples are plotted side by side. Pairs can be
filtered within and across samples. The annotation shows the number of
pairs and the central value. Output: {prefix}.pdf and {prefix}.tsv.

Usage
-----
  python APA_pileup.py \\
      --APA_stack   sample1.npy  sample2.npy \\
      --APA_contact sample1.tsv  sample2.tsv \\
      --sample_names sample1 sample2 \\
      --output_prefix apa \\
      --cross_filter_NA --color_scale global
"""

import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import argparse
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from scipy.ndimage import gaussian_filter

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42

# ── Custom colormaps (usable via --color just like any matplotlib name) ───────
_CUSTOM_CMAPS = {
    "white_red":    ["#FFFFFF", "#FF0000"],
    "white_blue":   ["#FFFFFF", "#0000FF"],
    "white_green":  ["#FFFFFF", "#006400"],
    "white_orange": ["#FFFFFF", "#FF6600"],
    "white_purple": ["#FFFFFF", "#6600CC"],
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
parser.add_argument(
    "--APA_stack",
    required=True,
    nargs="+",
    help="Path(s) to APA stack (.npy). One per sample; order must match --APA_contact. [required]",
)
parser.add_argument(
    "--APA_contact",
    required=True,
    nargs="+",
    help="Path(s) to central contact values (.tsv). One per sample; order must match --APA_stack. [required]",
)
parser.add_argument(
    "--output_prefix",
    required=True,
    help="Prefix for the outputs: {prefix}.pdf (figure) and {prefix}.tsv (pairs used). [required]",
)
parser.add_argument(
    "--sample_names",
    nargs="+",
    help="Sample name labels shown as subplot titles. Must match the number of inputs. [optional]",
)

# Aggregation
parser.add_argument(
    "--agg",
    choices=["mean", "median", "sum"],
    default="mean",
    help="Aggregation method across pairs (default: mean) [optional]",
)
parser.add_argument(
    "--central_stat",
    choices=["mean", "median", "sum"],
    default="mean",
    help=(
        "With --central_source tsv: statistic of the per-pair central values "
        "(TSV 'central_value' column) shown in the annotation (default: mean). "
        "Independent of --agg which controls heatmap aggregation. [optional]"
    ),
)
parser.add_argument(
    "--central_source",
    choices=["tsv", "pixel"],
    default="tsv",
    help=(
        "What the annotation reports. 'tsv' (default): --central_stat of the per-pair "
        "central values from the TSV (the same numbers as the output TSV), "
        "in the same log/scale space as the heatmap. 'pixel': mean of the central "
        "--central_size x --central_size block of the aggregated heatmap, read "
        "before Gaussian smoothing. [optional]"
    ),
)
parser.add_argument(
    "--central_size",
    type=int,
    default=3,
    help=(
        "With --central_source pixel: odd size of the central block of the aggregated "
        "matrix to average (default: 3; use the same value as APA_stack.py --central_size). "
        "1 = the single center pixel. [optional]"
    ),
)

# Cross-sample filtering — low (enrichment) side
parser.add_argument(
    "--cross_filter_low",
    action="store_true",
    help=(
        "Keep only pairs with sufficient enrichment across samples: a pair passes if "
        "at least --cross_low_valid samples have a central value >= --cross_abs_low. "
        "Pairs with NaN central values are also removed (same as --cross_filter_NA). "
        "Pairs are matched by genomic coordinates in the TSV files."
    ),
)
parser.add_argument(
    "--cross_abs_low",
    type=float,
    help=(
        "With --cross_filter_low: minimum central value for a sample to count as 'valid'. "
        "Default: any non-NaN value counts."
    ),
)
parser.add_argument(
    "--cross_low_valid",
    type=int,
    default=1,
    help=(
        "With --cross_filter_low: minimum number of samples that must meet the low threshold "
        "for a pair to be kept. Default: 1."
    ),
)
parser.add_argument(
    "--cross_filter_low_on",
    nargs="+",
    metavar="NAME_OR_INDEX",
    help=(
        "With --cross_filter_low: restrict the low-filter criterion to these samples only. "
        "All samples are still plotted. Specify by sample name or 1-based index. "
        "[optional, default: all samples]"
    ),
)

# Cross-sample filtering — high (artifact removal) side
parser.add_argument(
    "--cross_filter_high",
    action="store_true",
    help=(
        "Remove pairs with inflated values (e.g. CNV/SV artifacts): a pair is removed if "
        "at least --cross_high_valid samples have a central value > --cross_abs_high. "
        "Pairs with NaN central values are also removed (same as --cross_filter_NA). "
        "Pairs are matched by genomic coordinates in the TSV files."
    ),
)
parser.add_argument(
    "--cross_abs_high",
    type=float,
    help=(
        "With --cross_filter_high: maximum central value for a sample to count as 'valid'. "
        "Default: no upper limit."
    ),
)
parser.add_argument(
    "--cross_high_valid",
    type=int,
    default=1,
    help=(
        "With --cross_filter_high: minimum number of samples that must EXCEED --cross_abs_high "
        "for a pair to be removed. Default: 1 (remove pair if ANY sample exceeds the ceiling). "
        "Set to n_samples to remove only pairs that exceed the ceiling in ALL samples."
    ),
)
parser.add_argument(
    "--cross_filter_high_on",
    nargs="+",
    metavar="NAME_OR_INDEX",
    help=(
        "With --cross_filter_high: restrict the high-filter criterion to these samples only. "
        "All samples are still plotted. Specify by sample name or 1-based index. "
        "[optional, default: all samples]"
    ),
)

# Cross-sample NaN filter
parser.add_argument(
    "--cross_filter_NA",
    action="store_true",
    help=(
        "Remove pairs that have a NaN central value in ANY sample before plotting. "
        "NaN removal is also triggered automatically by --cross_filter_low and --cross_filter_high. "
        "Without any of these three flags, NaN pairs are retained in all samples. [optional]"
    ),
)

# Per-sample filtering
parser.add_argument(
    "--abs_low",
    type=float,
    help="Per-sample: keep pairs with central value >= this. [optional]",
)
parser.add_argument(
    "--abs_high",
    type=float,
    help="Per-sample: keep pairs with central value <= this. [optional]",
)
parser.add_argument(
    "--pct_low",
    type=float,
    help="Per-sample: remove pairs below this percentile (0-100). [optional]",
)
parser.add_argument(
    "--pct_high",
    type=float,
    help="Per-sample: remove pairs above this percentile (0-100). [optional]",
)
parser.add_argument(
    "--mad_high",
    type=float,
    help="Per-sample: remove pairs above median + k*MAD. [optional]",
)

# Color scale
parser.add_argument(
    "--vmin",
    type=float,
    help=(
        "Minimum color scale value, applied to all subplots. "
        "If omitted, computed per-sample from the 1st percentile of each aggregated matrix."
    ),
)
parser.add_argument(
    "--vmax",
    type=float,
    help=(
        "Maximum color scale value, applied to all subplots. "
        "If omitted, computed per-sample from the 99th percentile of each aggregated matrix."
    ),
)
parser.add_argument(
    "--color_scale",
    choices=["per_sample", "global"],
    default="per_sample",
    help=(
        "'per_sample' (default): each sample's heatmap gets its own range (1-99%%) and "
        "colorbar. 'global': one range for all samples and one colorbar, so samples are "
        "directly comparable. --vmin/--vmax always give one fixed range for all samples."
    ),
)
parser.add_argument(
    "--color_center",
    type=float,
    help="Center value for diverging colormap (TwoSlopeNorm). [optional]",
)
parser.add_argument(
    "--color",
    type=str,
    default="Reds",
    help="Matplotlib colormap (default: Reds) [optional]",
)

# Visualization
parser.add_argument(
    "--window",
    type=int,
    help="Show only +/- this many bins around the anchor (crop), e.g. 10 -> 21 x 21. Same unit as APA_stack.py --window; must be <= the stack's window. Default: the full stack. [optional]",
)
parser.add_argument(
    "--gaussian",
    type=float,
    help="Sigma for NaN-safe Gaussian smoothing. [optional]",
)

# Log transforms
log_group = parser.add_mutually_exclusive_group()
log_group.add_argument(
    "--log_before_agg",
    choices=["log2", "log10"],
    help="Log transform each snippet BEFORE aggregation. [optional]",
)
log_group.add_argument(
    "--log_after_agg",
    choices=["log2", "log10"],
    help="Log transform the aggregated matrix AFTER aggregation. [optional]",
)
parser.add_argument(
    "--pseudocount",
    type=float,
    default=0.0,
    help=(
        "Pseudocount added to values before log transform (default: 0). "
        "For OE contact matrices leave at 0 so that OE=1 maps to log2=0 (no enrichment). "
        "Use a small positive value (e.g. 1e-3) only if your data contains exact zeros "
        "that must be retained rather than treated as NaN. [optional]"
    ),
)

# Colorbar label
parser.add_argument(
    "--label",
    type=str,
    default="count",
    help="Colorbar label (default: count). Log transforms, pseudocount and scale "
         "factors are added automatically, e.g. log2(count). [optional]",
)

# Scale factors
parser.add_argument(
    "--scale_factor_before_agg",
    type=float,
    default=1.0,
    help=(
        "Multiply contact values by this factor BEFORE aggregation (default: 1.0). "
        "Applied before --log_before_agg and before the pile-up average. "
        "Use e.g. 1e6 together with --log_before_agg log10 for log10(contact per million). "
        "The colorbar label is updated automatically. [optional]"
    ),
)
parser.add_argument(
    "--scale_factor_after_agg",
    type=float,
    default=1.0,
    help=(
        "Multiply contact values by this factor AFTER aggregation (default: 1.0). "
        "Applied after --log_after_agg and before Gaussian smoothing. "
        "Use e.g. 1e5 to rescale small ICE-balanced averages for display on a linear scale. "
        "The colorbar label is updated automatically. [optional]"
    ),
)

args = parser.parse_args()

# ============================================================
# Sanity checks
# ============================================================
if len(args.APA_stack) != len(args.APA_contact):
    sys.exit(
        f"[ERROR] Number of --APA_stack ({len(args.APA_stack)}) and "
        f"--APA_contact ({len(args.APA_contact)}) must match."
    )

n_samples = len(args.APA_stack)

if args.sample_names is not None and len(args.sample_names) != n_samples:
    sys.exit(
        f"[ERROR] --sample_names count ({len(args.sample_names)}) must match "
        f"the number of samples ({n_samples})."
    )

sample_names = args.sample_names if args.sample_names else [f"sample_{i+1}" for i in range(n_samples)]

if len(set(sample_names)) != len(sample_names):
    sys.exit(f"[ERROR] --sample_names must be unique: {sample_names}")
if args.central_size < 1 or args.central_size % 2 == 0:
    sys.exit("[ERROR] --central_size must be a positive odd integer")

if args.pct_low is not None and not (0 <= args.pct_low <= 100):
    sys.exit("[ERROR] --pct_low must be between 0 and 100")
if args.pct_high is not None and not (0 <= args.pct_high <= 100):
    sys.exit("[ERROR] --pct_high must be between 0 and 100")
if args.pseudocount < 0:
    sys.exit("[ERROR] --pseudocount must be non-negative")
if args.pseudocount > 0 and (args.log_before_agg or args.log_after_agg):
    _log_name = args.log_before_agg or args.log_after_agg
    _fn_w = np.log2 if _log_name == "log2" else np.log10
    _sf   = args.scale_factor_before_agg if args.log_before_agg else 1.0
    print(
        f"[WARNING] --pseudocount={args.pseudocount} with {_log_name} shifts the zero-contact floor: "
        f"contact=0 maps to {_log_name}(0×{_sf:g}+{args.pseudocount})={_fn_w(args.pseudocount):.3f} "
        f"instead of -inf. For OE data without scale_factor, use --pseudocount 0 "
        f"so that OE=1 → {_log_name}=0 (no enrichment)."
    )
if args.cross_filter_low and args.cross_low_valid < 1:
    sys.exit("[ERROR] --cross_low_valid must be >= 1")
if args.cross_filter_low and args.cross_low_valid > n_samples:
    sys.exit(f"[ERROR] --cross_low_valid ({args.cross_low_valid}) > n_samples ({n_samples})")
if args.cross_filter_high and args.cross_high_valid < 1:
    sys.exit("[ERROR] --cross_high_valid must be >= 1")
if args.cross_filter_high and args.cross_high_valid > n_samples:
    sys.exit(f"[ERROR] --cross_high_valid ({args.cross_high_valid}) > n_samples ({n_samples})")
if args.pct_low is not None and args.pct_high is not None and args.pct_low >= args.pct_high:
    sys.exit(f"[ERROR] --pct_low ({args.pct_low}) must be < --pct_high ({args.pct_high})")
if args.abs_low is not None and args.abs_high is not None and args.abs_low > args.abs_high:
    sys.exit(f"[ERROR] --abs_low ({args.abs_low}) must be <= --abs_high ({args.abs_high})")
if args.scale_factor_before_agg <= 0 or args.scale_factor_after_agg <= 0:
    sys.exit("[ERROR] --scale_factor_before_agg/--scale_factor_after_agg must be > 0")
if args.window is not None and args.window < 0:
    sys.exit("[ERROR] --window must be >= 0")
crop_size = 2 * args.window + 1 if args.window is not None else None   # full width
if args.cross_abs_low is not None and not args.cross_filter_low:
    print("[WARNING] --cross_abs_low is ignored without --cross_filter_low.")
if args.cross_abs_high is not None and not args.cross_filter_high:
    print("[WARNING] --cross_abs_high is ignored without --cross_filter_high.")
if args.vmin is not None and args.vmax is not None and args.vmin >= args.vmax:
    sys.exit(f"[ERROR] --vmin ({args.vmin}) must be less than --vmax ({args.vmax})")

# ============================================================
# Helpers
# ============================================================
PAIR_COLS = ["chr1", "start1", "end1", "chr2", "start2", "end2"]

def get_value_column(tsv_path):
    col = "central_value"
    tmp = pd.read_csv(tsv_path, sep="\t", nrows=1)
    if col not in tmp.columns:
        sys.exit(f"[ERROR] Column '{col}' not found in {tsv_path}")
    return col

def aggregate_stack(arr, method):
    with np.errstate(all="ignore"):   # suppress "Mean of empty slice" for all-NaN edge pixels
        out = {"mean": np.nanmean, "median": np.nanmedian, "sum": np.nansum}[method](arr, axis=0)
    if method == "sum":
        out = np.where(np.isfinite(arr).any(axis=0), out, np.nan)   # no data -> NaN, not 0
    return out

def aggregate_values(arr, method):
    if np.all(np.isnan(arr)):   # avoid "Mean of empty slice"; nansum would give 0
        return np.nan
    return {"mean": np.nanmean, "median": np.nanmedian, "sum": np.nansum}[method](arr)

# ============================================================
# Load all stacks and contacts
# ============================================================
print("-" * 100)
print(f"Loading {n_samples} sample(s)...")

all_stacks  = []
all_dfs     = []
all_values  = []
all_cols    = []

for i, (sp, cp, sname) in enumerate(zip(args.APA_stack, args.APA_contact, sample_names)):
    print(f"\n[{sname}] Loading...")
    stack = np.load(sp)
    col   = get_value_column(cp)
    df    = pd.read_csv(cp, sep="\t", dtype={"chr1": str, "chr2": str})
    vals  = pd.to_numeric(df[col], errors="coerce").to_numpy()

    if stack.shape[0] != len(df):
        sys.exit(
            f"[ERROR] Stack has {stack.shape[0]} slices but TSV has {len(df)} rows "
            f"for sample '{sname}'. Files must come from the same APA_stack.py run."
        )

    print(f"  Stack: {stack.shape}  |  Value column: {col}")
    if crop_size is not None and crop_size > stack.shape[1]:
        sys.exit(f"[ERROR] --window ({args.window}) is larger than the stack's window "
                         f"({stack.shape[1] // 2}) for '{sname}'")
    all_stacks.append(stack)
    all_dfs.append(df)
    all_values.append(vals)
    all_cols.append(col)

# ============================================================
# Cross-sample filtering
# ============================================================
cross_keep = [np.ones(len(df), dtype=bool) for df in all_dfs]

# Also runs for a single sample, so --cross_abs_low/--cross_abs_high thresholds
# are applied rather than silently skipped.
any_cross_filter = args.cross_filter_low or args.cross_filter_high or args.cross_filter_NA

def _resolve_filter_on(tokens, sample_names, n_samples, argname):
    """Convert NAME_OR_INDEX tokens to 0-based sample indices."""
    if not tokens:
        return list(range(n_samples))
    indices = []
    for token in tokens:
        if token.isdigit():
            idx = int(token) - 1
            if not (0 <= idx < n_samples):
                sys.exit(f"[ERROR] {argname} index {token} out of range (1–{n_samples})")
            indices.append(idx)
        else:
            if token not in sample_names:
                sys.exit(f"[ERROR] {argname} name '{token}' not found in sample names: {sample_names}")
            indices.append(sample_names.index(token))
    return sorted(set(indices))

if any_cross_filter:
    # Build merged table of pair coordinates + central values across all samples
    pair_tables = []
    for i, df in enumerate(all_dfs):
        avail = [c for c in PAIR_COLS if c in df.columns]
        if len(avail) < 2:
            sys.exit(
                f"[ERROR] Cross-filter needs >= 2 of {PAIR_COLS} in TSV for '{sample_names[i]}'."
            )
        tmp = df[avail].copy()
        tmp["_row"] = np.arange(len(df))
        tmp[f"_val_{i}"] = all_values[i]
        pair_tables.append((tmp, avail))

    common_cols = pair_tables[0][1]
    for _, avail in pair_tables[1:]:
        common_cols = [c for c in common_cols if c in avail]
    if len(common_cols) < 2:
        sys.exit(f"[ERROR] No common coordinate columns across TSV files: {common_cols}")

    print(f"  Matching pairs by: {common_cols}")
    merged = pair_tables[0][0][common_cols + ["_row", "_val_0"]].rename(columns={"_row": "_row_0"})
    for i in range(1, n_samples):
        tmp = pair_tables[i][0][common_cols + ["_row", f"_val_{i}"]].rename(columns={"_row": f"_row_{i}"})
        merged = merged.merge(tmp, on=common_cols, how="outer")

    pass_mask = pd.Series(np.ones(len(merged), dtype=bool))

    # --- Low filter (enrichment) ---
    if args.cross_filter_low:
        low_indices = _resolve_filter_on(
            args.cross_filter_low_on, sample_names, n_samples, "--cross_filter_low_on"
        )
        if args.cross_low_valid > len(low_indices):
            sys.exit(
                f"[ERROR] --cross_low_valid ({args.cross_low_valid}) > number of samples "
                f"checked ({len(low_indices)}); no pair could pass."
            )
        print(f"\n[Cross-filter-low]  cross_abs_low={args.cross_abs_low}, cross_low_valid={args.cross_low_valid}", end="")
        if args.cross_filter_low_on:
            print(f", filter_on={[sample_names[j] for j in low_indices]}", end="")
        print()
        n_valid_low = pd.Series(np.zeros(len(merged), dtype=int))
        for i in low_indices:
            is_valid = ~merged[f"_val_{i}"].isna()
            if args.cross_abs_low is not None:
                is_valid &= merged[f"_val_{i}"] >= args.cross_abs_low
            n_valid_low += is_valid.astype(int)
        low_mask = n_valid_low >= args.cross_low_valid
        print(f"  Pairs passing low-filter:        {low_mask.sum()} / {len(merged)}")
        pass_mask &= low_mask

    # --- High filter (artifact removal) ---
    if args.cross_filter_high:
        high_indices = _resolve_filter_on(
            args.cross_filter_high_on, sample_names, n_samples, "--cross_filter_high_on"
        )
        if args.cross_high_valid > len(high_indices):
            sys.exit(
                f"[ERROR] --cross_high_valid ({args.cross_high_valid}) > number of samples "
                f"checked ({len(high_indices)}); no pair could be removed."
            )
        print(f"\n[Cross-filter-high] cross_abs_high={args.cross_abs_high}, cross_high_valid={args.cross_high_valid}", end="")
        if args.cross_filter_high_on:
            print(f", filter_on={[sample_names[j] for j in high_indices]}", end="")
        print()
        n_artifact = pd.Series(np.zeros(len(merged), dtype=int))
        for i in high_indices:
            if args.cross_abs_high is not None:
                is_artifact = (~merged[f"_val_{i}"].isna()) & (merged[f"_val_{i}"] > args.cross_abs_high)
            else:
                is_artifact = pd.Series(np.zeros(len(merged), dtype=bool))  # no threshold → nothing is an artifact
            n_artifact += is_artifact.astype(int)
        high_mask = n_artifact < args.cross_high_valid
        print(f"  Pairs passing high-filter:       {high_mask.sum()} / {len(merged)}")
        pass_mask &= high_mask

    n_pass = pass_mask.sum()
    print(f"\n  Pairs passing all cross-filters: {n_pass} / {len(merged)}")
    print(f"  Pairs removed:                   {len(merged) - n_pass}")

    # Global NaN sync: if a pair exists in ANY sample but has NaN value there,
    # drop it from ALL samples so n= is consistent across subplots.
    any_nan = pd.Series(np.zeros(len(merged), dtype=bool))
    missing = pd.Series(np.zeros(len(merged), dtype=bool))
    for i in range(n_samples):
        has_pair = merged[f"_row_{i}"].notna()
        is_nan   = merged[f"_val_{i}"].isna()
        any_nan |= (has_pair & is_nan)
        missing |= ~has_pair            # pair absent from this sample's TSV
    n_nan_removed = (pass_mask & any_nan).sum()
    n_missing     = (pass_mask & missing & ~any_nan).sum()
    pass_mask &= ~any_nan & ~missing
    if n_nan_removed > 0:
        print(f"  Global NaN sync removed:         {n_nan_removed} pairs (NaN in ≥1 sample)")
    if n_missing > 0:
        print(f"  Missing-pair sync removed:       {n_missing} pairs (absent from ≥1 sample)")
    print(f"  Pairs after NaN sync:            {pass_mask.sum()}")

    for i in range(n_samples):
        row_col = f"_row_{i}"
        passed_rows = merged.loc[pass_mask & merged[row_col].notna(), row_col].astype(int).values
        keep_i = np.zeros(len(all_dfs[i]), dtype=bool)
        keep_i[passed_rows] = True
        cross_keep[i] = keep_i

# ============================================================
# Per-sample processing: filter → aggregate
# ============================================================
print(f"\n{'=' * 60}")
print("Processing samples...")

results = []   # list of dicts, one per sample

for i, sname in enumerate(sample_names):
    print(f"\n[{sname}]")

    stack  = all_stacks[i][cross_keep[i]]
    values = all_values[i][cross_keep[i]]
    df_i   = all_dfs[i][cross_keep[i]].reset_index(drop=True)   # rows surviving cross-filter
    col    = all_cols[i]

    if any_cross_filter:
        print(f"  After cross-filter: {stack.shape[0]} pairs")

    # Remove NaN central values when any cross-filter flag is active
    # (--cross_filter_NA, --cross_filter_low, or --cross_filter_high).
    # Without any of these, NaN pairs are retained; nanmean/nanmedian naturally
    # ignores NaN during aggregation, and n= reflects all pairs including NaN ones.
    if args.cross_filter_NA or args.cross_filter_low or args.cross_filter_high:
        n_before_nan = stack.shape[0]
        valid_idx    = ~np.isnan(values)
        stack        = stack[valid_idx]
        values       = values[valid_idx]
        df_i         = df_i[valid_idx].reset_index(drop=True)
        if stack.shape[0] < n_before_nan:
            print(f"  NaN pairs removed: {n_before_nan - stack.shape[0]}  "
                  f"(remaining: {stack.shape[0]})")

    # Pairs whose snippet is entirely NaN (e.g. SV-excluded in APA_stack.py)
    # add nothing to the heatmap; drop them so n= counts only pairs with data.
    has_data = np.isfinite(stack).any(axis=(1, 2))
    if not has_data.all():
        print(f"  Pairs with no data (all-NaN snippet) removed: {int((~has_data).sum())}")
        stack  = stack[has_data]
        values = values[has_data]
        df_i   = df_i[has_data].reset_index(drop=True)

    if stack.shape[0] == 0:
        print(f"  [WARNING] No pairs remaining for '{sname}'; skipping.")
        results.append(None)
        continue

    # Per-sample filter
    keep = np.ones(len(values), dtype=bool)
    filter_applied = False

    if args.abs_low is not None:
        keep &= values >= args.abs_low
        filter_applied = True
    if args.abs_high is not None:
        keep &= values <= args.abs_high
        filter_applied = True
    if args.pct_low is not None:
        keep &= values >= np.nanpercentile(values, args.pct_low)
        filter_applied = True
    if args.pct_high is not None:
        keep &= values <= np.nanpercentile(values, args.pct_high)
        filter_applied = True
    if args.mad_high is not None:
        med = np.nanmedian(values)
        mad = np.nanmedian(np.abs(values - med))
        if mad == 0:
            print("  [WARNING] MAD = 0 (most central values identical): --mad_high removes "
                  "every pair above the median.")
        cutoff = med + args.mad_high * mad
        keep &= values <= cutoff
        print(f"  MAD-high cutoff: {cutoff:.3f}")
        filter_applied = True

    if filter_applied:
        _n_nan = int(np.isnan(values).sum())
        if _n_nan:
            print(f"  Pairs with NaN central value removed by per-sample filter: {_n_nan}")

    stack_use  = stack[keep]
    values_use = values[keep]
    df_use     = df_i[keep].reset_index(drop=True)
    n_used     = len(values_use)

    if filter_applied:
        print(f"  After per-sample filter: {n_used} pairs")

    if n_used == 0:
        print(f"  [WARNING] No pairs remaining after filter for '{sname}'; skipping.")
        results.append(None)
        continue

    # Save filtered stack if any filtering occurred
    if filter_applied or any_cross_filter:
        _safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in sname)
        fpath = f"{args.output_prefix}_{_safe}.filtered.npy"
        np.save(fpath, stack_use)
        print(f"  Filtered stack saved: {fpath}")

    # values_for_center gets the same scale/log transforms as the stack, so the
    # annotation stays in the same space as the heatmap.
    values_for_center = values_use.copy().astype(float)

    # Scale before aggregation (e.g. ×1e6 for contacts-per-million before log)
    if args.scale_factor_before_agg != 1.0:
        stack_use         = stack_use * args.scale_factor_before_agg
        values_for_center = values_for_center * args.scale_factor_before_agg
        print(f"  scale_factor_before_agg applied: × {args.scale_factor_before_agg:g}")

    # Log before aggregation
    if args.log_before_agg:
        _fin = np.isfinite(stack_use)
        _nonpos = int(((stack_use + args.pseudocount) <= 0)[_fin].sum())
        if _nonpos:
            _neg = bool((stack_use[_fin] < 0).any())
            print(f"  [WARNING] {_nonpos}/{int(_fin.sum())} pixels are <= 0 and become NaN "
                  f"under {args.log_before_agg}."
                  + (" Negative values: is the stack already log-transformed "
                     "(APA_stack.py --log2/--log10)?" if _neg else ""))
        with np.errstate(divide="ignore", invalid="ignore"):
            fn = np.log2 if args.log_before_agg == "log2" else np.log10
            stack_use         = fn(stack_use + args.pseudocount)
            values_for_center = fn(values_for_center + args.pseudocount)
        stack_use[~np.isfinite(stack_use)]               = np.nan
        values_for_center[~np.isfinite(values_for_center)] = np.nan
        print(f"  {args.log_before_agg} applied before aggregation (pseudocount={args.pseudocount})")

    # Aggregate
    apa = aggregate_stack(stack_use, args.agg)

    # Log after aggregation
    if args.log_after_agg:
        _fin = np.isfinite(apa)
        _nonpos = int(((apa + args.pseudocount) <= 0)[_fin].sum())
        if _nonpos:
            _neg = bool((apa[_fin] < 0).any())
            print(f"  [WARNING] {_nonpos}/{int(_fin.sum())} aggregated pixels are <= 0 and become "
                  f"NaN under {args.log_after_agg}."
                  + (" Negative values: is the stack already log-transformed?" if _neg else ""))
        with np.errstate(divide="ignore", invalid="ignore"):
            fn = np.log2 if args.log_after_agg == "log2" else np.log10
            apa = fn(apa + args.pseudocount)
        apa[~np.isfinite(apa)] = np.nan
        print(f"  {args.log_after_agg} applied after aggregation (pseudocount={args.pseudocount})")

    # Scale after aggregation (linear display rescaling, e.g. ×1e5)
    if args.scale_factor_after_agg != 1.0:
        apa *= args.scale_factor_after_agg
        print(f"  scale_factor_after_agg applied: × {args.scale_factor_after_agg:g}")

    # Center annotation value (computed BEFORE Gaussian smoothing, which would
    # blend the peak with its neighbours).
    if args.central_source == "tsv":
        # Same per-pair numbers as the TSV 'central_value' column (after filtering),
        # in the heatmap's transform space: scale/log before agg were already
        # mirrored onto values_for_center above.
        center_val = aggregate_values(values_for_center, args.central_stat)
        if args.log_after_agg:
            fn = np.log2 if args.log_after_agg == "log2" else np.log10
            with np.errstate(divide="ignore", invalid="ignore"):
                center_val = fn(center_val + args.pseudocount)
        center_val = float(center_val) * args.scale_factor_after_agg
    else:
        # Mean of the central k x k block of the aggregated matrix.
        if args.central_size > apa.shape[0]:
            sys.exit(f"[ERROR] --central_size ({args.central_size}) > matrix size ({apa.shape[0]})")
        _c = apa.shape[0] // 2
        _h = args.central_size // 2
        _block = apa[_c - _h:_c + _h + 1, _c - _h:_c + _h + 1]
        center_val = float(np.nanmean(_block)) if np.isfinite(_block).any() else np.nan
    if not np.isfinite(center_val):
        center_val = np.nan

    # Gaussian smoothing
    if args.gaussian:
        nan_mask = np.isnan(apa)
        apa_f  = np.where(nan_mask, 0.0, apa)
        wt     = np.where(nan_mask, 0.0, 1.0)
        sv     = gaussian_filter(apa_f, sigma=args.gaussian)
        sw     = gaussian_filter(wt,    sigma=args.gaussian)
        with np.errstate(invalid="ignore"):
            apa = sv / sw
        apa[sw == 0] = np.nan

    # Center crop
    full_size = apa.shape[0]
    if crop_size is not None:
        center = full_size // 2
        half   = args.window
        apa    = apa[center - half: center + half + 1, center - half: center + half + 1]

    if not np.isfinite(apa).any():
        print(f"  [WARNING] Aggregated matrix for '{sname}' has no finite values; skipping.")
        results.append(None)
        continue

    results.append({
        "sname":      sname,
        "apa":        apa,
        "n_used":     n_used,
        "center_val": center_val,   # same log space as heatmap
        "col":        col,
        "df_use":     df_use,        # filtered rows for combined TSV
        "filter_applied": filter_applied,
    })

# ============================================================
# Save combined TSV (all samples, wide format)
# ============================================================
# Always write TSV for all valid samples regardless of filtering
tsv_candidates = [r for r in results if r is not None]

if tsv_candidates:
    # ID columns used as merge keys and retained in output
    ID_COLS = PAIR_COLS + ["bin1", "bin2"]
    avail_id_cols = [c for c in ID_COLS if c in tsv_candidates[0]["df_use"].columns]

    if avail_id_cols:
        # Build one table per sample: id cols + value column renamed to sample name
        sample_tables = []
        for r in tsv_candidates:
            df_s    = r["df_use"].copy()
            val_col = r["col"]
            keep    = [c for c in avail_id_cols if c in df_s.columns] + [val_col]
            df_s    = df_s[keep].rename(columns={val_col: r["sname"]})
            sample_tables.append(df_s)

        # Merge on all available id cols (outer join keeps every pair)
        merged_tsv = sample_tables[0]
        for r_st, st in zip(tsv_candidates[1:], sample_tables[1:]):
            merge_on   = [c for c in avail_id_cols if c in merged_tsv.columns and c in st.columns]
            val_col_st = r_st["sname"]   # explicitly use sample name (column was renamed to this above)
            merged_tsv = merged_tsv.merge(st[merge_on + [val_col_st]], on=merge_on, how="outer")

        tsv_out = f"{args.output_prefix}.tsv"
        merged_tsv.to_csv(tsv_out, sep="\t", index=False, na_rep="NA")
        print(f"\n--> Combined TSV saved: {tsv_out}")
        print(f"    Columns: {list(merged_tsv.columns)}")
        print(f"    Rows: {len(merged_tsv)}")
    else:
        print("[WARNING] No pair coordinate columns found; skipping combined TSV output.")

# ============================================================
# Build combined side-by-side figure
# ============================================================
valid_results = [(i, r) for i, r in enumerate(results) if r is not None]

if not valid_results:
    sys.exit("[ERROR] No samples have data to plot.")

n_plot = len(valid_results)

_sizes = {r["apa"].shape for _, r in valid_results}
if len(_sizes) > 1:
    sys.exit(
        f"[ERROR] Samples have different matrix sizes {sorted(_sizes)}. "
        "Use stacks made with the same --window, or set a smaller --window here."
    )

# Determine color scale
use_shared = args.color_scale == "global" or (args.vmin is not None) or (args.vmax is not None)

if args.vmin is not None and args.vmax is not None:
    # Both user-specified: use directly
    global_vmin, global_vmax = args.vmin, args.vmax
elif use_shared:
    # Compute global percentiles across all aggregated matrices
    all_apa_vals = np.concatenate([r["apa"].ravel() for _, r in valid_results])
    finite_vals  = all_apa_vals[np.isfinite(all_apa_vals)]
    global_vmin  = args.vmin if args.vmin is not None else (float(np.percentile(finite_vals, 1))  if len(finite_vals) else 0.0)
    _gvmax_pct   = float(np.percentile(finite_vals, 99)) if len(finite_vals) else 1.0
    # Ensure global_vmax covers every sample's center pixel (the heatmap peak)
    _all_center  = [float(r["apa"][r["apa"].shape[0] // 2, r["apa"].shape[0] // 2]) for _, r in valid_results]
    _all_center  = [v for v in _all_center if np.isfinite(v)]
    _max_center  = max(_all_center) if _all_center else -np.inf
    global_vmax  = args.vmax if args.vmax is not None else max(_gvmax_pct, _max_center)
    print(f"\nShared color scale: vmin={global_vmin:.4f}, vmax={global_vmax:.4f}")
else:
    global_vmin = global_vmax = None   # computed per subplot below

# Build colorbar label reflecting scale factors and log transforms
def _factor_str(factor):
    """Return a compact string for a scale factor, e.g. '×10⁶'."""
    import math
    if factor == 1.0:
        return None
    try:
        exp = math.log10(factor)
        if abs(exp - round(exp)) < 1e-9:
            return f"×10$^{{{int(round(exp))}}}$"
    except (ValueError, OverflowError):
        pass
    return f"×{factor:g}"

def _build_display_label(base_label, log_before, scale_before, log_after, scale_after, pseudocount=0.0):
    """Compose a colorbar label that reflects the full transform pipeline."""
    sb = _factor_str(scale_before)
    sa = _factor_str(scale_after)
    # Show pseudocount in the label when it is non-zero and a log is applied
    pc_str = f" + {pseudocount:g}" if (pseudocount and (log_before or log_after)) else ""

    if log_before:
        # e.g. log10(contact ×10⁶ + 1)  or just log10(contact + 1)
        inner = f"{base_label} {sb}" if sb else base_label
        label = f"{log_before}({inner}{pc_str})"
    elif log_after:
        # e.g. log10(contact + 1)  or log10(contact ×10⁶ + 1)
        inner = f"{base_label} {sb}" if sb else base_label
        label = f"{log_after}({inner}{pc_str})"
    else:
        # linear: show scale_before factor if any (scale_after shown separately below)
        label = f"{base_label} {sb}" if sb else base_label

    # scale_after in linear mode: append as a multiplier suffix
    if sa and not log_before and not log_after:
        label = f"{label} ({sa})"
    elif sa and (log_before or log_after):
        # multiplying a log value by a constant is unusual — warn in label
        label = f"{label} {sa}"

    return label

display_label = _build_display_label(
    args.label,
    args.log_before_agg,
    args.scale_factor_before_agg,
    args.log_after_agg,
    args.scale_factor_after_agg,
    pseudocount=args.pseudocount,
)

# Figure layout
fig_w = 6.5 * n_plot + (2.0 if use_shared else 0)   # extra room for shared colorbar
fig, axes = plt.subplots(1, n_plot, figsize=(fig_w, 5.5), squeeze=False)
axes = axes[0]   # shape (n_plot,)

# Tick labels in bins (same for all subplots)
size = valid_results[0][1]["apa"].shape[0]
window    = size // 2
tick_step = max(1, size // 2)
tick_pos  = np.arange(0, size, tick_step)
tick_labels = tick_pos - window   # offset from the anchor, in bins

im_last = None

for ax_idx, (_, r) in enumerate(valid_results):
    ax   = axes[ax_idx]
    apa  = r["apa"]

    # Per-subplot vmin/vmax
    if use_shared:
        vmin, vmax = global_vmin, global_vmax
    else:
        vmin = args.vmin if args.vmin is not None else float(np.nanpercentile(apa, 1))
        _vmax_pct = float(np.nanpercentile(apa, 99))
        # Ensure vmax covers the center pixel so the annotation is never outside the colorbar
        _ci_vv = apa.shape[0] // 2
        _cpx   = apa[_ci_vv, _ci_vv]
        vmax = args.vmax if args.vmax is not None else (
            max(_vmax_pct, float(_cpx)) if np.isfinite(_cpx) else _vmax_pct
        )

    if vmin >= vmax:
        vmax = vmin + 1e-6

    norm = None
    if args.color_center is not None:
        if vmin < args.color_center < vmax:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=args.color_center, vmax=vmax)
        else:
            print(f"[WARNING] {r['sname']}: --color_center {args.color_center} is outside "
                  f"[vmin={vmin:.3g}, vmax={vmax:.3g}]; using a linear scale instead.")

    im = ax.imshow(
        apa,
        cmap=args.color,
        origin="upper",
        interpolation="none",
        vmin=None if norm else vmin,
        vmax=None if norm else vmax,
        norm=norm,
    )
    im_last = im

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=22)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels, fontsize=22)
    ax.tick_params(axis="x", pad=10)
    ax.tick_params(axis="y", pad=10)

    # Title = sample name
    ax.set_title(r["sname"], fontsize=20, pad=8)

    # Annotation (n= and center statistic from --central_stat)
    cv  = r["center_val"]
    cv_str = f"{cv:.2f}" if (cv is not None and np.isfinite(cv)) else "NA"
    if args.central_source == "tsv":
        ann = f"n={r['n_used']}, center({args.central_stat})={cv_str}"
    else:
        k = args.central_size
        ann = f"n={r['n_used']}, center px({k}×{k})={cv_str}"
    print(f"[{r['sname']}] annotation: {ann}")
    ax.text(
        0.03, 0.97, ann,
        transform=ax.transAxes,
        fontsize=16,
        verticalalignment="top",
        horizontalalignment="left",
        bbox=dict(boxstyle="square", facecolor="white", alpha=0.6),
    )

    # Individual colorbar only when scale is NOT shared
    if not use_shared:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, shrink=0.85)
        cbar.set_label(display_label, fontsize=18)
        cbar.ax.tick_params(labelsize=14)

plt.tight_layout()

# Shared colorbar: placed explicitly to the right of all subplots
if use_shared and im_last is not None:
    plt.subplots_adjust(right=0.87)
    # [left, bottom, width, height] in figure coordinates
    cax  = fig.add_axes([0.895, 0.12, 0.018, 0.74])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label(display_label, fontsize=20, labelpad=12)
    cbar.ax.tick_params(labelsize=16)

plt.savefig(f"{args.output_prefix}.pdf", bbox_inches="tight")

plt.close(fig)

print()
print("=" * 100)
print("APA plotting complete!")
print(f"--> Saved: {args.output_prefix}.pdf")
print(f"--> Subplots: {n_plot} sample(s) side by side")
print("-" * 100)
