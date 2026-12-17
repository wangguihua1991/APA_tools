#!/usr/bin/env python3
"""
APA_stack.py

Extraction of APA snippets from a contact matrix (.cool; e.g. Hi-C, Micro-C, HiChIP).

For each anchor pair, extracts the contact submatrix of +/- --window bins
around the pair and computes its central value (mean of the central
--central_size square, or pooled O/E). Output: {prefix}.npy (one snippet
per pair) and {prefix}.tsv (pair coordinates and central_value), the
inputs of APA_pileup.py and APA_grid.py.

Usage
-----
  python APA_stack.py \\
      --contact_cool sample1.cool --balanced \\
      --anchor_pair anchor_pairs.bedpe \\
      --window 20 \\
      --output_prefix sample1

  O/E with pooled central value and SV exclusion:
  python APA_stack.py \\
      --contact_cool sample1.cool --balanced \\
      --anchor_pair anchor_pairs.bedpe \\
      --OE --cis_expect cis.tsv --trans_expect trans.tsv --central_OE pooled \\
      --structural_variation sv.bedpe \\
      --output_prefix sample1_oe
"""
import argparse
import sys
import cooler
import numpy as np
import pandas as pd
# ============================================================
# Argument parsing
# ============================================================
parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
# ------------------------------------------------------------
# Input files
# ------------------------------------------------------------
parser.add_argument(
    "--contact_cool",
    required=True,
    help=(
        "Path to contact matrix (.cool). [required]."
    ),
)
parser.add_argument(
    "--anchor_pair",
    required=True,
    help=(
        "Anchor pairs (.bedpe, no header): chr1 start1 end1 chr2 start2 end2. "
        "Anchor1 (left) = heatmap rows (left), anchor2 (right) = columns (bottom). [required]"
    ),
)
parser.add_argument(
    "--badbin_cool",
    required=False,
    help=(
        "Path to cool file used to identify bad bins (.cool). "
        "Bins with a NaN balancing weight (column set by --badbin_cool_weight) are treated as bad bins "
        "due to poor mappability, high repeat content, or exclusion during normalization. "
        "Any row or column within each snippet window that overlaps a bad bin is set to NaN "
        "(1D pixel-level masking). The badbin_cool must have the same bin layout as contact_cool."
    ),
)
parser.add_argument(
    "--badbin_cool_weight",
    default="weight",
    help=(
        "Column name of the balancing weights in --badbin_cool whose NaN values mark "
        "bad bins. Default: weight."
    ),
)
parser.add_argument(
    "--structural_variation",
    required=False,
    help=(
        "Structural variation (.bedpe, no header): chr1 start1 end1 chr2 start2 end2, "
        "one junction per line (e.g. breakpoints). A pair is excluded if anchor1 and "
        "anchor2 are within --sv_buffer of the two sides of the same SV."
    ),
)
parser.add_argument(
    "--sv_buffer",
    type=float,
    default=None,
    metavar="KB",
    help=(
        "Extend each SV breakpoint interval by this many kb on both sides before "
        "matching. Default: window x bin size (e.g. 20 bins x 10 kb = 200 kb), the "
        "smallest buffer that excludes every pair whose APA window contains the "
        "junction. Breakpoint calls are narrow but ectopic contacts spread from the "
        "junction, so also try larger values (e.g. 500, 1000) to check stability."
    ),
)
parser.add_argument(
    "--balanced",
    action="store_true",
    help=(
        "Use balanced contact matrix."
    ),
)
parser.add_argument(
    "--weight",
    default="weight",
    help=(
        "Column name for balancing weights in contact matrix. Default: weight."
    ),
)
# ------------------------------------------------------------
# Output
# ------------------------------------------------------------
parser.add_argument(
    "--output_prefix",
    required=True,
    help=(
        "Prefix for the outputs: {prefix}.npy (APA stack, one snippet per pair) and "
        "{prefix}.tsv (pair coordinates and central_value). [required]"
    ),
)
# ------------------------------------------------------------
# Stacking options
# ------------------------------------------------------------
parser.add_argument(
    "--window",
    type=int,
    default=20,
    help=(
        "Window size around anchor (half). Default: 20."
    ),
)
parser.add_argument(
    "--central_size",
    type=int,
    default=3,
    help=(
        "Size of the central square (must be odd) used to calculate the mean contact at the center of each APA snippet. Default: 3."
    ),
)
parser.add_argument(
    "--central_valid_fraction",
    type=float,
    default=1.0,
    help=(
        "Minimum fraction of valid (non-NA) pixels required to compute the mean contact at the center of each APA snippet. Default: 1.0."
    ),
)
parser.add_argument(
    "--matrix_loading",
    choices=["lazy", "preload"],
    default="lazy",
    help=(
        "'lazy': loads matrix on demand "
        "'preload': loads full matrix into RAM, high RAM usage (high memory usage). Default: lazy."
    ),
)
# ------------------------------------------------------------
# Diagonal masking
# ------------------------------------------------------------
parser.add_argument(
    "--diagonal",
    type=int,
    default=None,
    metavar="N",
    help=(
        "Number of bins to mask on each side of the main diagonal "
        "in cis APA snippets. N=0 masks only the exact diagonal; "
        "N>0 masks a buffer of N bins on both sides. "
        "Only applied to cis pairs. Default: None (no masking)."
    ),
)
# ------------------------------------------------------------
# Observed / Expected options
# ------------------------------------------------------------
parser.add_argument(
    "--OE",
    action="store_true",
    help=(
        "Transform submatrices to Observed/Expected (O/E) before extracting stack and values."
    ),
)
parser.add_argument(
    "--cis_expect",
    required=False,
    help=(
        "Path to cooltools expected-cis output (.tsv)."
    ),
)
parser.add_argument(
    "--cis_expect_col",
    default="balanced.avg",
    help=(
        "Column name in expected-cis file. Default: balanced.avg."
    ),
)
parser.add_argument(
    "--trans_expect",
    required=False,
    help=(
        "Path to cooltools expected-trans output (.tsv)."
    ),
)
parser.add_argument(
    "--trans_expect_col",
    default="balanced.avg",
    help=(
        "Column name in expected-trans file. Default: balanced.avg."
    ),
)
parser.add_argument(
    "--central_OE",
    choices=["mean", "pooled"],
    default="mean",
    help=(
        "With --OE: how each pair's central value is computed from its central square. "
        "'mean' (default): mean of the per-pixel O/E ratios. "
        "'pooled': sum(O) / sum(E), which weights pixels by expected count "
        "and is more robust for sparse pixels (high resolution, low depth, trans). "
    ),
)
parser.add_argument(
    "--pseudocount_O",
    type=float,
    default=0.0,
    help=(
        "Pseudocount added to observed before O/E: "
        "(O + pseudocount_O) / (E + pseudocount_E). Default: 0.0."
    ),
)
parser.add_argument(
    "--pseudocount_E",
    type=float,
    default=0.0,
    help=(
        "Pseudocount added to expected before O/E: "
        "(O + pseudocount_O) / (E + pseudocount_E). Default: 0.0."
    ),
)
# ------------------------------------------------------------
# Log transformation
# ------------------------------------------------------------
parser.add_argument(
    "--log",
    choices=["log2", "log10"],
    help=(
        "Log-transform each snippet (and its central value) before saving."
    ),
)
parser.add_argument(
    "--pseudocount_log",
    type=float,
    default=0.0,
    help=(
        "Pseudocount added prior to log transformation. Default: 0.0."
    ),
)

args = parser.parse_args()

out_stack   = f"{args.output_prefix}.npy"
out_contact = f"{args.output_prefix}.tsv"
# ============================================================
# Basic sanity checks
# ============================================================
if args.window < 0:
    sys.exit("[ERROR] window must be non-negative.")

if args.central_size <= 0:
    sys.exit("[ERROR] central_size must be positive.")

if args.central_size % 2 == 0:
    sys.exit("[ERROR] central_size must be odd.")

apa_size = 2 * args.window + 1

if args.central_size > apa_size:
    sys.exit(
        f"[ERROR] central_size ({args.central_size}) cannot be "
        f"larger than APA snippet size ({apa_size})."
    )

if not (0 < args.central_valid_fraction <= 1):
    sys.exit(
        "[ERROR] central_valid_fraction must be in (0, 1]."
    )

for _name in ("pseudocount_O", "pseudocount_E"):
    if getattr(args, _name) < 0:
        sys.exit(f"[ERROR] {_name} must be non-negative.")

if args.pseudocount_log < 0:
    sys.exit(
        "[ERROR] pseudocount_log must be non-negative."
    )

if args.sv_buffer is not None and args.sv_buffer < 0:
    sys.exit("[ERROR] --sv_buffer must be non-negative.")

if args.diagonal is not None and args.diagonal < 0:
    sys.exit(
        "[ERROR] --diagonal N must be non-negative."
    )

pooled_OE = args.central_OE == "pooled"

if pooled_OE and not args.OE:
    sys.exit("[ERROR] --central_OE pooled requires --OE.")

if args.OE:
    if not args.cis_expect or not args.trans_expect:
        sys.exit(
            "[ERROR] Both --cis_expect and --trans_expect "
            "must be provided when --OE is enabled."
        )
    # Observed and expected must be on the same scale
    for _col in sorted({args.cis_expect_col, args.trans_expect_col}):
        if args.balanced and _col.startswith("count"):
            print(f"[WARNING] --balanced is set but expected column '{_col}' "
                  "is raw counts. O/E will be off-scale.")
        if not args.balanced and _col.startswith("balanced"):
            print(f"[WARNING] Raw counts are used (no --balanced) but expected "
                  f"column '{_col}' is balanced. O/E will be off-scale; use "
                  "--balanced or count.avg.")
# ============================================================
# Start
# ============================================================
print("-" * 100)
print("Generating Aggregate Peak Analysis (APA) stack...")
# ============================================================
# Load contact matrix
# ============================================================
c_contact = cooler.Cooler(args.contact_cool)
n_bins = c_contact.shape[0]

print(f"--> Matrix bins: {n_bins}")

balance_option = args.weight if args.balanced else False

if balance_option:
    if balance_option not in c_contact.bins().columns:
        sys.exit(
            f"[ERROR] Balancing weight column "
            f"'{balance_option}' not found in contact matrix."
        )

matrix = c_contact.matrix(balance=balance_option)

if args.matrix_loading == "preload":
    _gb = n_bins * n_bins * 8 / 1e9
    print(
        f"--> Preloading full dense matrix into memory "
        f"({n_bins:,} x {n_bins:,} bins = about {_gb:,.1f} GB)..."
    )
    if _gb > 16:
        print("[WARNING] This needs more memory than most machines have; "
              "use --matrix_loading lazy (default) unless you are sure.")
    matrix = matrix[:]
else:
    print("--> Using lazy loading...")
# ============================================================
# Load expected tables
# ============================================================
cis_exp_map = {}
trans_dict = {}

if args.OE:

    print("--> Loading CIS and TRANS expected tables...")
    # --------------------------------------------------------
    # CIS expected
    # --------------------------------------------------------
    _name_cols = {c: str for c in ["region1", "region2", "chrom1", "chrom2", "region", "chrom"]}
    cis_df = pd.read_csv(
        args.cis_expect,
        sep="\t",
        comment="#",
        dtype=_name_cols,
    )

    cis_chrom_col = (
        "region1" if "region1" in cis_df.columns else "chrom1"
    )

    required_cis_cols = {
        cis_chrom_col,
        "dist_bp",
        args.cis_expect_col,
    }

    missing_cis_cols = (
        required_cis_cols - set(cis_df.columns)
    )

    if missing_cis_cols:
        sys.exit(
            "[ERROR] Missing required columns in cis expected "
            f"file: {sorted(missing_cis_cols)}"
        )

    for chrom, group in cis_df.groupby(
        cis_chrom_col,
        observed=False,
    ):

        group_valid = group[
            group["dist_bp"].notna()
            & group[args.cis_expect_col].notna()
        ].copy()

        if len(group_valid) == 0:
            print(
                f"[WARNING] No valid expected values found for {chrom}."
            )
            continue

        cis_exp_map[chrom] = dict(
            zip(
                group_valid["dist_bp"],
                group_valid[args.cis_expect_col],
            )
        )
    # --------------------------------------------------------
    # TRANS expected
    # --------------------------------------------------------
    trans_df = pd.read_csv(
        args.trans_expect,
        sep="\t",
        comment="#",
        dtype=_name_cols,
    )

    t_c1 = (
        "region1" if "region1" in trans_df.columns else "chrom1"
    )

    t_c2 = (
        "region2" if "region2" in trans_df.columns else "chrom2"
    )

    required_trans_cols = {
        t_c1,
        t_c2,
        args.trans_expect_col,
    }

    missing_trans_cols = (
        required_trans_cols - set(trans_df.columns)
    )

    if missing_trans_cols:
        sys.exit(
            "[ERROR] Missing required columns in trans expected "
            f"file: {sorted(missing_trans_cols)}"
        )

    for _, row in trans_df.iterrows():

        c1 = row[t_c1]
        c2 = row[t_c2]
        val = row[args.trans_expect_col]

        if pd.isna(val):
            continue

        trans_dict[(c1, c2)] = val
        trans_dict[(c2, c1)] = val

    print(
        f"--> Loaded CIS expected values for "
        f"{len(cis_exp_map)} chromosomes."
    )

    print(
        f"--> Loaded TRANS expected values for "
        f"{len(trans_dict) // 2} chromosome pairs."
    )
# ============================================================
# Load anchor pairs
# ============================================================
# usecols=range(6): extra BEDPE columns (name, score, strand...) are ignored
# instead of silently shifting columns into the index.
# dtype=str for chromosome columns: names like "1", "X" must match cooler's.
df_anchor_pair = pd.read_csv(
    args.anchor_pair,
    sep="\t",
    header=None,
    comment="#",
    usecols=range(6),
    names=[
        "chr1",
        "start1",
        "end1",
        "chr2",
        "start2",
        "end2",
    ],
    dtype={"chr1": str, "chr2": str},
)

for col in ["start1", "end1", "start2", "end2"]:
    df_anchor_pair[col] = pd.to_numeric(df_anchor_pair[col], errors="coerce")
_bad = df_anchor_pair[["start1", "end1", "start2", "end2"]].isna().any(axis=1)
if _bad.any():
    sys.exit(
        f"[ERROR] {int(_bad.sum())} anchor line(s) have non-numeric coordinates, e.g. "
        f"line(s) {(np.flatnonzero(_bad.to_numpy())[:3] + 1).tolist()}. "
        "The BEDPE must have no header line (or start it with #)."
    )

print(f"--> Input anchor pairs: {len(df_anchor_pair)}")
# ============================================================
# Mapping anchor pairs to bins
# ============================================================
print("--> Mapping anchor pairs to bins...")

bins_df = c_contact.bins()[:]
bins_df["bin_id"] = bins_df.index

bin_dict = {}

for chrom, group in bins_df.groupby(
    "chrom",
    observed=False,
):
    bin_dict[chrom] = {
        "starts": group["start"].to_numpy(),
        "ends": group["end"].to_numpy(),
        "bin_ids": group["bin_id"].to_numpy(),
    }
# ------------------------------------------------------------
# Anchor midpoints
# ------------------------------------------------------------
df_anchor_pair["mid1"] = (
    (df_anchor_pair["start1"] + df_anchor_pair["end1"]) // 2
).astype(int)

df_anchor_pair["mid2"] = (
    (df_anchor_pair["start2"] + df_anchor_pair["end2"]) // 2
).astype(int)

df_anchor_pair["bin1"] = np.nan
df_anchor_pair["bin2"] = np.nan
# ------------------------------------------------------------
# Map anchor 1
# ------------------------------------------------------------
for chrom, idx in df_anchor_pair.groupby("chr1").groups.items():

    if chrom not in bin_dict:
        continue

    starts = bin_dict[chrom]["starts"]
    ends = bin_dict[chrom]["ends"]
    bin_ids = bin_dict[chrom]["bin_ids"]

    positions = (
        df_anchor_pair.loc[idx, "mid1"].to_numpy()
    )

    pos_idx = (
        np.searchsorted(
            starts,
            positions,
            side="right",
        )
        - 1
    )

    safe_idx = np.clip(
        pos_idx,
        0,
        len(ends) - 1,
    )

    valid = (
        (pos_idx >= 0)
        & (pos_idx < len(bin_ids))
        & (positions < ends[safe_idx])
    )

    resolved = np.full(
        len(positions),
        np.nan,
    )

    resolved[valid] = bin_ids[pos_idx[valid]]

    df_anchor_pair.loc[idx, "bin1"] = resolved
# ------------------------------------------------------------
# Map anchor 2
# ------------------------------------------------------------
for chrom, idx in df_anchor_pair.groupby("chr2").groups.items():

    if chrom not in bin_dict:
        continue

    starts = bin_dict[chrom]["starts"]
    ends = bin_dict[chrom]["ends"]
    bin_ids = bin_dict[chrom]["bin_ids"]

    positions = (
        df_anchor_pair.loc[idx, "mid2"].to_numpy()
    )

    pos_idx = (
        np.searchsorted(
            starts,
            positions,
            side="right",
        )
        - 1
    )

    safe_idx = np.clip(
        pos_idx,
        0,
        len(ends) - 1,
    )

    valid = (
        (pos_idx >= 0)
        & (pos_idx < len(bin_ids))
        & (positions < ends[safe_idx])
    )

    resolved = np.full(
        len(positions),
        np.nan,
    )

    resolved[valid] = bin_ids[pos_idx[valid]]

    df_anchor_pair.loc[idx, "bin2"] = resolved
# ------------------------------------------------------------
# Remove unmapped anchors
# ------------------------------------------------------------
n_before_mapping = len(df_anchor_pair)
_input_chroms = set(df_anchor_pair["chr1"]) | set(df_anchor_pair["chr2"])

df_anchor_pair = df_anchor_pair.dropna(
    subset=["bin1", "bin2"]
).copy()

n_after_mapping = len(df_anchor_pair)

print(
    f"--> Successfully mapped: "
    f"{n_after_mapping}/{n_before_mapping} anchor pairs"
)

if n_after_mapping < n_before_mapping:
    print(
        f"[WARNING] Removed "
        f"{n_before_mapping - n_after_mapping} "
        f"anchor pairs that could not be mapped to valid bins."
    )
    _missing = sorted(_input_chroms - set(bin_dict))
    if _missing:
        print(f"[WARNING] BEDPE chromosomes not in the contact matrix: {_missing[:5]} "
              f"(cooler uses e.g. {list(bin_dict)[:3]})")

if n_after_mapping == 0:
    sys.exit(
        "[ERROR] No anchor pairs could be mapped. Check that BEDPE chromosome names "
        f"match the cooler (BEDPE: {sorted(_input_chroms)[:3]}, cooler: {list(bin_dict)[:3]})."
    )

df_anchor_pair["bin1"] = (
    df_anchor_pair["bin1"].astype(int)
)

df_anchor_pair["bin2"] = (
    df_anchor_pair["bin2"].astype(int)
)
# ============================================================
# Pair orientation: BEDPE order is kept
# ============================================================
# Snippet rows = anchor1 (left axis of the heatmap), columns =
# anchor2 (bottom axis). Pairs with anchor1 downstream of anchor2
# are taken from the lower triangle (transposed view).
# ============================================================
# Replace anchor coordinates with actual bin coordinates
# ============================================================
bins_start_arr = bins_df["start"].to_numpy()
bins_end_arr = bins_df["end"].to_numpy()

bin1_idx = df_anchor_pair["bin1"].to_numpy()
bin2_idx = df_anchor_pair["bin2"].to_numpy()

df_anchor_pair["start1"] = bins_start_arr[bin1_idx]
df_anchor_pair["end1"] = bins_end_arr[bin1_idx]

df_anchor_pair["start2"] = bins_start_arr[bin2_idx]
df_anchor_pair["end2"] = bins_end_arr[bin2_idx]

df_anchor_pair = (
    df_anchor_pair
    .drop(columns=["mid1", "mid2"])
    .drop_duplicates(subset=["bin1", "bin2"])
    .copy()
)

print(
    f"--> Unique bin pairs after deduplication: "
    f"{len(df_anchor_pair)}"
)

# Same two bins listed in both orders are kept as two pairs
_fwd = set(zip(df_anchor_pair["bin1"], df_anchor_pair["bin2"]))
_n_both = sum(1 for a, b in _fwd if a < b and (b, a) in _fwd)
if _n_both:
    print(
        f"[WARNING] {_n_both} bin pair(s) appear in both orders (A-B and B-A); "
        "each is stacked twice, once per orientation."
    )
# ============================================================
# Load bad bins (ICE weights only — 1D global masking)
# ============================================================
use_badbin_mask = (
    args.badbin_cool is not None
)

if use_badbin_mask:

    # print message
    print(f"--> Building bad bin mask from '{args.badbin_cool_weight}' "
          "column of badbin_cool...")

    bad_bins = np.zeros(
        n_bins,
        dtype=bool,
    )
    # --------------------------------------------------------
    # Bad bins from cooler
    # --------------------------------------------------------
    if args.badbin_cool is not None:

        c_bad = cooler.Cooler(
            args.badbin_cool
        )

        # validate bin layout matches contact_cool
        if c_bad.shape[0] != n_bins:
            sys.exit(
                f"[ERROR] badbin_cool has {c_bad.shape[0]} bins "
                f"but contact_cool has {n_bins} bins. "
                "Both files must have the same bin layout."
            )

        bad_col = args.badbin_cool_weight

        if bad_col in c_bad.bins().columns:

            bad_bins |= (
                c_bad.bins()[:][bad_col]
                .isna()
                .to_numpy()
            )

        else:

            sys.exit(
                f"[ERROR] Column '{bad_col}' not found in badbin_cool. "
                f"Available columns: {list(c_bad.bins().columns)}"
            )

    # print only when masking is actually active
    print(
        f"--> Total masked bins: "
        f"{bad_bins.sum()}/{n_bins}"
    )

else:

    bad_bins = np.zeros(
        n_bins,
        dtype=bool,
    )

# ============================================================
# Load structural variation (pair-aware)
# ============================================================
# Each SV entry (one junction) is extended by --sv_buffer (kb) on
# both sides and matched to anchor pairs on the same chromosome pair.
#
# Exclusion (AND): exclude a pair entirely when BOTH the central
# bins of anchor1 overlap buffered side1 AND the central bins of
# anchor2 overlap buffered side2 (same SV entry). With a buffer of
# at least window x bin size, no kept snippet contains a junction.
# No pixel masking: kept pairs are left intact.
#
# Note: ICE bad bin masking (above) remains global and 1D.
# SV masking is pair-specific and applied per snippet in the
# main loop.
# ============================================================
sv_by_chrpair = {}

if args.structural_variation:

    print("--> Loading structural variation (pair-aware)...")

    SV_df = pd.read_csv(
        args.structural_variation,
        sep="\t",
        header=None,
        comment="#",
        usecols=range(6),
        dtype={"chr1": str, "chr2": str},
        names=[
            "chr1",
            "start1",
            "end1",
            "chr2",
            "start2",
            "end2",
        ],
    )

    # Validate coordinates (catches files in a different column layout)
    for col in ["start1", "end1", "start2", "end2"]:
        SV_df[col] = pd.to_numeric(SV_df[col], errors="coerce")
    bad_rows = (
        SV_df[["start1", "end1", "start2", "end2"]].isna().any(axis=1)
        | (SV_df["end1"] < SV_df["start1"])
        | (SV_df["end2"] < SV_df["start2"])
    )
    if bad_rows.any():
        sys.exit(
            f"[ERROR] {int(bad_rows.sum())} SV line(s) have non-numeric or "
            "start > end coordinates, e.g. line(s) "
            f"{(np.flatnonzero(bad_rows.to_numpy())[:3] + 1).tolist()}. "
            "Expected BEDPE: chr1 start1 end1 chr2 start2 end2."
        )

    unknown = (set(SV_df["chr1"]) | set(SV_df["chr2"])) - set(bin_dict)
    if unknown:
        print(f"[WARNING] SV chromosomes not in the contact matrix "
              f"(entries ignored): {sorted(unknown)[:5]}")

    binsize_sv = c_contact.binsize
    min_buf_bp = args.window * binsize_sv if binsize_sv else None

    if args.sv_buffer is None:
        if min_buf_bp is None:
            sys.exit(
                "[ERROR] Contact matrix has variable bin sizes; "
                "set --sv_buffer (kb) explicitly."
            )
        buf = int(min_buf_bp)
        print(f"--> SV buffer: {buf / 1000:g} kb (default = window "
              f"{args.window} bins x {binsize_sv / 1000:g} kb)")
    else:
        buf = int(round(args.sv_buffer * 1000))
        print(f"--> SV buffer: {buf / 1000:g} kb on each side")
        if min_buf_bp is not None and buf < min_buf_bp:
            print(
                f"[WARNING] --sv_buffer {buf / 1000:g} kb is smaller than the "
                f"APA window ({args.window} bins x {binsize_sv / 1000:g} kb = "
                f"{min_buf_bp / 1000:g} kb). Pairs whose window contains an SV "
                "junction can be kept, so ectopic contacts may enter the pile-up."
            )

    for _, row in SV_df.iterrows():

        c1 = row["chr1"]
        s1 = max(int(row["start1"]) - buf, 0)
        e1 = int(row["end1"]) + buf
        c2 = row["chr2"]
        s2 = max(int(row["start2"]) - buf, 0)
        e2 = int(row["end2"]) + buf

        # Store in both chromosome-pair orientations.
        # For the swapped key (c2, c1), sides are also swapped
        # so that side1 always corresponds to chr1 of the key.
        for key, ss1, se1, ss2, se2 in [
            ((c1, c2), s1, e1, s2, e2),
            ((c2, c1), s2, e2, s1, e1),
        ]:

            if key not in sv_by_chrpair:
                sv_by_chrpair[key] = {
                    "starts1": [],
                    "ends1":   [],
                    "starts2": [],
                    "ends2":   [],
                }

            sv_by_chrpair[key]["starts1"].append(ss1)
            sv_by_chrpair[key]["ends1"].append(se1)
            sv_by_chrpair[key]["starts2"].append(ss2)
            sv_by_chrpair[key]["ends2"].append(se2)

    # Convert lists to numpy arrays for vectorised overlap checks
    for key in sv_by_chrpair:
        for k in ["starts1", "ends1", "starts2", "ends2"]:
            sv_by_chrpair[key][k] = np.array(
                sv_by_chrpair[key][k],
                dtype=np.int64,
            )

    print(
        f"--> Loaded {len(SV_df)} SV entries covering "
        f"{len({frozenset(k) for k in sv_by_chrpair})} chromosome pairs."
    )

# ============================================================
# Precompute CIS expected by bin distance
# ============================================================
cis_exp_by_bindist = {}

if args.OE:

    binsize = c_contact.binsize

    if not binsize:
        sys.exit(
            "[ERROR] --OE requires a fixed-binsize "
            "contact matrix."
        )

    print(
        f"--> Contact matrix binsize: {binsize} bp"
    )

    for chrom, dist_val_map in cis_exp_map.items():

        if chrom not in bin_dict:
            continue

        n_chrom_bins = len(
            bin_dict[chrom]["starts"]
        )

        arr = np.full(
            n_chrom_bins,
            np.nan,
            dtype=np.float32,
        )

        for dist_bp, val in dist_val_map.items():

            if pd.isna(dist_bp) or pd.isna(val):
                continue

            bin_dist_float = (
                float(dist_bp) / binsize
            )

            bin_dist = int(
                round(bin_dist_float)
            )

            if not np.isclose(
                bin_dist_float,
                bin_dist,
                atol=1e-6,
            ):
                print(
                    f"[WARNING] {chrom}: dist_bp={dist_bp} "
                    f"is not an exact multiple of binsize={binsize}."
                )
                continue

            if 0 <= bin_dist < n_chrom_bins:
                arr[bin_dist] = val

        cis_exp_by_bindist[chrom] = arr
# ============================================================
# APA window
# ============================================================
window = args.window
size = 2 * window + 1
central_size = args.central_size
half_central = central_size // 2

i_array = df_anchor_pair["bin1"].to_numpy()
j_array = df_anchor_pair["bin2"].to_numpy()

c1_array = df_anchor_pair["chr1"].to_numpy()
c2_array = df_anchor_pair["chr2"].to_numpy()

n_pairs = len(df_anchor_pair)
# ============================================================
# APA WINDOW CALCULATION
# (windows are clipped at chromosome ends; outside = NaN)
# ============================================================
print("--> Calculating APA windows...")

i_min_array = np.empty(
    n_pairs,
    dtype=int,
)

i_max_array = np.empty(
    n_pairs,
    dtype=int,
)

j_min_array = np.empty(
    n_pairs,
    dtype=int,
)

j_max_array = np.empty(
    n_pairs,
    dtype=int,
)

sub_i_start_array = np.empty(
    n_pairs,
    dtype=int,
)

sub_j_start_array = np.empty(
    n_pairs,
    dtype=int,
)


for idx in range(n_pairs):

    chr1 = c1_array[idx]
    chr2 = c2_array[idx]

    if chr1 not in bin_dict:
        sys.exit(
            f"[ERROR] Chromosome '{chr1}' not found in contact matrix."
        )

    if chr2 not in bin_dict:
        sys.exit(
            f"[ERROR] Chromosome '{chr2}' not found in contact matrix."
        )

    chr1_min = bin_dict[chr1]["bin_ids"].min()
    chr1_max = bin_dict[chr1]["bin_ids"].max() + 1

    chr2_min = bin_dict[chr2]["bin_ids"].min()
    chr2_max = bin_dict[chr2]["bin_ids"].max() + 1

    # --------------------------------------------------------
    # CRITICAL:
    # Restrict each APA window to its own chromosome.
    # Any missing portion remains NaN in the output stack.
    # --------------------------------------------------------
    i_min_array[idx] = max(
        i_array[idx] - window,
        chr1_min,
    )

    i_max_array[idx] = min(
        i_array[idx] + window + 1,
        chr1_max,
    )

    j_min_array[idx] = max(
        j_array[idx] - window,
        chr2_min,
    )

    j_max_array[idx] = min(
        j_array[idx] + window + 1,
        chr2_max,
    )

    sub_i_start_array[idx] = (
        window
        - (i_array[idx] - i_min_array[idx])
    )

    sub_j_start_array[idx] = (
        window
        - (j_array[idx] - j_min_array[idx])
    )
# ============================================================
# Preallocate APA stack
# ============================================================
stack = np.full(
    (
        n_pairs,
        size,
        size,
    ),
    np.nan,
    dtype=np.float32,
)

n_sv_excluded = 0
missing_cis_exp = set()     # chromosomes with no cis expected
missing_trans_exp = set()   # chromosome pairs with no trans expected

# Central O and E sums for pooled O/E (only used with --central_OE pooled)
if pooled_OE:
    central_sum_O = np.full(n_pairs, np.nan, dtype=np.float64)
    central_sum_E = np.full(n_pairs, np.nan, dtype=np.float64)
    central_n_valid = np.zeros(n_pairs, dtype=np.int64)
# ============================================================
# Fill APA stack
# ============================================================
print("--> Extracting submatrices...")

for idx in range(n_pairs):

    i_min = i_min_array[idx]
    i_max = i_max_array[idx]

    j_min = j_min_array[idx]
    j_max = j_max_array[idx]

    sub_i_start = sub_i_start_array[idx]
    sub_j_start = sub_j_start_array[idx]

    chr1 = c1_array[idx]
    chr2 = c2_array[idx]

    # ========================================================
    # SV pair-aware processing (before matrix fetch)
    # ========================================================
    sv_excluded = False

    matched_sv = sv_by_chrpair.get((chr1, chr2))

    if matched_sv is not None:

        sv_starts1 = matched_sv["starts1"]
        sv_ends1   = matched_sv["ends1"]
        sv_starts2 = matched_sv["starts2"]
        sv_ends2   = matched_sv["ends2"]

        # Central bin global index ranges (clamped to window)
        c_i_lo = max(i_array[idx] - half_central, i_min)
        c_i_hi = min(i_array[idx] + half_central + 1, i_max)

        c_j_lo = max(j_array[idx] - half_central, j_min)
        c_j_hi = min(j_array[idx] + half_central + 1, j_max)

        # Genomic coordinates of central bins
        cb_starts1 = bins_start_arr[c_i_lo:c_i_hi]
        cb_ends1   = bins_end_arr[c_i_lo:c_i_hi]

        cb_starts2 = bins_start_arr[c_j_lo:c_j_hi]
        cb_ends2   = bins_end_arr[c_j_lo:c_j_hi]

        # AND exclusion check, all SV entries at once: exclude only if
        # BOTH central regions overlap their sides of the SAME SV entry.
        central_hit1 = (
            (cb_starts1[None, :] < sv_ends1[:, None])
            & (cb_ends1[None, :] > sv_starts1[:, None])
        ).any(axis=1)
        central_hit2 = (
            (cb_starts2[None, :] < sv_ends2[:, None])
            & (cb_ends2[None, :] > sv_starts2[:, None])
        ).any(axis=1)

        sv_excluded = bool(np.any(central_hit1 & central_hit2))

    if sv_excluded:
        n_sv_excluded += 1
        continue  # leave stack[idx] as NaN


    subregion = matrix[
        i_min:i_max,
        j_min:j_max,
    ]

    if args.matrix_loading == "preload":
        subregion = subregion.copy()

    subregion = subregion.astype(
        float,
        copy=False,
    )
    # --------------------------------------------------------
    # Mask bad bins (pixel-level NaN masking)
    # --------------------------------------------------------
    bad_rows = bad_bins[i_min:i_max]
    bad_cols = bad_bins[j_min:j_max]

    if np.any(bad_rows):
        subregion[bad_rows, :] = np.nan

    if np.any(bad_cols):
        subregion[:, bad_cols] = np.nan
    # ========================================================
    # Diagonal masking
    # ========================================================
    if args.diagonal is not None and chr1 == chr2:

        row_bins_diag = np.arange(
            i_min,
            i_max,
        )

        col_bins_diag = np.arange(
            j_min,
            j_max,
        )

        # Signed distance: positive = col is to the right of row
        signed_dist_mat = (
            col_bins_diag[None, :]
            - row_bins_diag[:, None]
        )

        # Mask all pixels within N bins of the main diagonal
        # (symmetric: both sides)
        beyond_diag = np.abs(signed_dist_mat) <= args.diagonal

        subregion[beyond_diag] = np.nan
    # ========================================================
    # O/E
    # ========================================================
    if args.OE:

        exp_subregion = np.full(
            subregion.shape,
            np.nan,
            dtype=np.float32,
        )

        if chr1 == chr2:

            arr = cis_exp_by_bindist.get(chr1)

            if arr is None or len(arr) == 0:
                missing_cis_exp.add(chr1)

            if arr is not None and len(arr) > 0:

                row_bins = np.arange(
                    i_min,
                    i_max,
                )

                col_bins = np.arange(
                    j_min,
                    j_max,
                )

                bin_dist_mat = np.abs(
                    row_bins[:, None]
                    - col_bins[None, :]
                )

                # replace silent clipping with NaN
                # for distances beyond the expected table range.
                # Clipping was silently extrapolating E at the
                # chromosome boundary for all far-diagonal pixels.
                valid_dist = bin_dist_mat < len(arr)
                exp_subregion[valid_dist] = (
                    arr[bin_dist_mat[valid_dist]]
                    .astype(np.float32)
                )

        else:

            exp_val = trans_dict.get(
                (chr1, chr2),
                np.nan,
            )

            if pd.isna(exp_val):
                missing_trans_exp.add((chr1, chr2))

            exp_subregion.fill(exp_val)

        # -- Pooled O/E: central O and E, after masking, before O/E and log --
        if pooled_OE:
            ci = i_array[idx] - i_min
            cj = j_array[idx] - j_min
            ri0 = max(ci - half_central, 0)
            ri1 = min(ci + half_central + 1, subregion.shape[0])
            rj0 = max(cj - half_central, 0)
            rj1 = min(cj + half_central + 1, subregion.shape[1])
            o_blk = (
                subregion[ri0:ri1, rj0:rj1].astype(np.float64)
                + args.pseudocount_O
            )
            e_blk = (
                exp_subregion[ri0:ri1, rj0:rj1].astype(np.float64)
                + args.pseudocount_E
            )
            valid_oe = (
                np.isfinite(o_blk)
                & np.isfinite(e_blk)
                & (e_blk > 0)
            )
            central_n_valid[idx] = int(valid_oe.sum())
            if np.any(valid_oe):
                central_sum_O[idx] = np.sum(o_blk[valid_oe])
                central_sum_E[idx] = np.sum(e_blk[valid_oe])

        with np.errstate(
            divide="ignore",
            invalid="ignore",
        ):

            subregion = (
                subregion
                + args.pseudocount_O
            ) / (
                exp_subregion
                + args.pseudocount_E
            )

            subregion[
                ~np.isfinite(subregion)
            ] = np.nan
    # ========================================================
    # Log transformation
    # ========================================================
    if args.log:

        with np.errstate(
            divide="ignore",
            invalid="ignore",
        ):

            subregion = (
                subregion
                + args.pseudocount_log
            )

            if args.log == "log2":
                subregion = np.log2(subregion)

            else:
                subregion = np.log10(subregion)

            subregion[
                ~np.isfinite(subregion)
            ] = np.nan
    # ========================================================
    # Place submatrix into full APA array
    # ========================================================
    sub_i_end = (
        sub_i_start
        + (i_max - i_min)
    )

    sub_j_end = (
        sub_j_start
        + (j_max - j_min)
    )

    stack[
        idx,
        sub_i_start:sub_i_end,
        sub_j_start:sub_j_end,
    ] = subregion
# ============================================================
# Compute central contact value
# ============================================================
central_slice = slice(
    window - central_size // 2,
    window + central_size // 2 + 1,
)

central_block = stack[
    :,
    central_slice,
    central_slice,
]

valid_mask = ~np.isnan(central_block)

valid_fraction = valid_mask.mean(
    axis=(1, 2)
)

enough_valid = (
    valid_fraction
    >= args.central_valid_fraction
)

contact_values = np.full(
    n_pairs,
    np.nan,
    dtype=np.float32,
)

if pooled_OE:
    # Pooled O/E: sum(O) / sum(E) over valid central pixels.
    # Validity is judged on the same pixels that enter the sums (before log),
    # out of central_size**2, so a pixel with O = 0 (NaN after log) still counts.
    enough_valid = (
        central_n_valid / central_size**2
        >= args.central_valid_fraction
    )
    oe_finite = (
        enough_valid
        & np.isfinite(central_sum_O)
        & np.isfinite(central_sum_E)
    )
    pooled = np.full(n_pairs, np.nan)
    pooled[oe_finite] = central_sum_O[oe_finite] / central_sum_E[oe_finite]

    # Put the pooled value in the same space as the stack
    if args.log:
        with np.errstate(divide="ignore", invalid="ignore"):
            pooled = pooled + args.pseudocount_log
            pooled = np.log2(pooled) if args.log == "log2" else np.log10(pooled)
        pooled[~np.isfinite(pooled)] = np.nan

    contact_values[:] = pooled.astype(np.float32)

elif np.any(enough_valid):

    contact_values[
        enough_valid
    ] = np.nanmean(
        central_block[enough_valid],
        axis=(1, 2),
    )
# ============================================================
# Output dataframe
# ============================================================
contacts_df = df_anchor_pair.loc[
    :,
    [
        "chr1",
        "start1",
        "end1",
        "chr2",
        "start2",
        "end2",
        "bin1",
        "bin2",
    ],
].copy()

contacts_df["central_value"] = contact_values

# ============================================================
# Save outputs
# ============================================================
np.save(
    out_stack,
    stack,
)

contacts_df.to_csv(
    out_contact,
    sep="\t",
    index=False,
    na_rep="NA",
)
# ============================================================
# Report
# ============================================================
print()
print("APA stacking complete!")
print(f"--> Pairs processed: {n_pairs}")
print(
    f"--> APA window: {size} x {size} "
    f"(+/-{window} bins)"
)
print(
    f"--> Central region: "
    f"{central_size} x {central_size}"
)
print(
    "--> Central value: "
    + ("pooled O/E = sum(O)/sum(E)" + (f" ({args.log})" if args.log else "")
       if pooled_OE else "mean of central square")
)
print(
    f"--> Central valid fraction threshold: "
    f"{args.central_valid_fraction}"
)
print(
    f"--> Diagonal masking: "
    + (f"N={args.diagonal} bins" if args.diagonal is not None else "disabled")
)
if args.structural_variation:
    print(
        f"--> SV excluded pairs (buffer {buf / 1000:g} kb): "
        f"{n_sv_excluded}/{n_pairs}"
    )
if missing_cis_exp:
    print(
        f"[WARNING] No cis expected for {sorted(missing_cis_exp)}: "
        "those snippets are all NaN. Check that the expected file's "
        "region names match the cooler's chromosome names."
    )
if missing_trans_exp:
    print(
        f"[WARNING] No trans expected for {len(missing_trans_exp)} "
        f"chromosome pair(s), e.g. {sorted(missing_trans_exp)[:3]}: "
        "those snippets are all NaN."
    )
print(
    f"--> Central values available: "
    f"{np.sum(~np.isnan(contact_values))}/{n_pairs}"
)
print(
    f"--> Final stack shape: {stack.shape}"
)
print(f"--> Saved: {out_stack}")
print(f"--> Saved: {out_contact}")
print("-" * 100)
