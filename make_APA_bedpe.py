#!/usr/bin/env python3
"""
make_APA_bedpe.py

Generation of anchor-pair BEDPE files for APA_stack.py from anchor BED files
and a TAD annotation.

All left x right anchor pairs are generated and split into three BEDPE files:
  {prefix}.inter_chr.bedpe   anchors on different chromosomes
  {prefix}.intra_TAD.bedpe   same chromosome, both anchors inside the same TAD
  {prefix}.inter_TAD.bedpe   same chromosome, different TADs, or at least one
                             anchor not fully inside a TAD
Same-chromosome pairs with anchor midpoints closer than --min_dist are removed.

Anchor1 (left) = heatmap rows (left axis), anchor2 (right) = columns (bottom
axis) in APA_stack.py. When --left_anchor and --right_anchor are the same
file, each unordered pair is written once (no self-pairs), with the upstream
anchor (or the anchor on the first chromosome) as anchor1.

Usage
-----
  Enhancer (rows) vs promoter (columns):
  python make_APA_bedpe.py \\
      --left_anchor enhancer.bed --right_anchor promoter.bed \\
      --tad tads.bed \\
      --output_prefix E_P

  Enhancer vs enhancer, keeping intermediate files:
  python make_APA_bedpe.py \\
      --left_anchor enhancer.bed --right_anchor enhancer.bed \\
      --tad tads.bed --min_dist 50000 \\
      --output_prefix E_E --keep_temp
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BEDPE_COLS = ["chr1", "start1", "end1", "chr2", "start2", "end2"]
LARGE_PAIR_WARNING = 50_000_000


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _read_intervals(path, ncols, names, what):
    """Read the first `ncols` columns of a BED-like file; clean error if malformed."""
    if not path.exists():
        sys.exit(f"[ERROR] {what} file not found: {path}")
    try:
        df = pd.read_csv(path, sep="\t", header=None, comment="#",
                         usecols=list(range(ncols)), names=names,
                         dtype={names[0]: str})
    except (ValueError, pd.errors.ParserError) as e:
        sys.exit(f"[ERROR] {what} file {path} must be tab-separated with at least "
                 f"{ncols} columns ({' '.join(names)}): {e}")
    except pd.errors.EmptyDataError:
        sys.exit(f"[ERROR] {what} file is empty: {path}")
    for c in ("start", "end"):
        num = pd.to_numeric(df[c], errors="coerce")
        if num.isna().any():
            row = int(num.isna().idxmax())
            sys.exit(f"[ERROR] {what} file {path}: non-numeric '{c}' at data line "
                     f"{row + 1} (chr = '{df.iloc[row, 0]}'). Remove header/track lines "
                     f"or start them with '#'.")
        df[c] = num.astype(np.int64)
    bad = df["end"] < df["start"]
    if bad.any():
        sys.exit(f"[ERROR] {what} file {path}: {int(bad.sum())} interval(s) with end < start.")
    return df.reset_index(drop=True)


def load_bed(path):
    """Anchor BED: chr start end (extra columns ignored)."""
    return _read_intervals(path, 3, ["chr", "start", "end"], "Anchor")


def load_tads(path):
    """TAD BED: chr start end tad_id (extra columns ignored)."""
    df = _read_intervals(path, 4, ["chr", "start", "end", "tad_id"], "TAD")
    df["tad_id"] = df["tad_id"].astype(str)
    if df["tad_id"].duplicated().any():
        print(f"[WARNING] {int(df['tad_id'].duplicated().sum())} duplicated tad_id(s) in "
              f"{path}: anchors in different TADs with the same ID would be called intra-TAD.")
    return df


def save_bedpe(df, path, header=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df[BEDPE_COLS].to_csv(path, sep="\t", header=header, index=False)


def _natural_chrom_key(c):
    name = c[3:] if c.lower().startswith("chr") else c
    if name.isdigit():
        return (0, int(name), "")
    special = {"X": 1, "Y": 2, "M": 3, "MT": 3}
    if name.upper() in special:
        return (1, special[name.upper()], "")
    return (2, 0, c)


def sort_anchors(df):
    """Sort anchors by chromosome (1..22, X, Y, M, others), then start, end."""
    key = df["chr"].map(_natural_chrom_key)
    order = sorted(range(len(df)),
                   key=lambda i: (key.iat[i], df["start"].iat[i], df["end"].iat[i]))
    return df.iloc[order].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------

def generate_pairs(left_df, right_df, same_file):
    """
    same_file=True : each unordered pair once (i < j on sorted anchors), no self-pairs;
                     anchor1 is the upstream anchor (or on the first chromosome).
    same_file=False: all N x M pairs; left anchors are always anchor1.
    """
    if same_file:
        ii, jj = np.triu_indices(len(left_df), k=1)
    else:
        ii = np.repeat(np.arange(len(left_df)), len(right_df))
        jj = np.tile(np.arange(len(right_df)), len(left_df))
    return pd.DataFrame({
        "chr1": left_df["chr"].values[ii],
        "start1": left_df["start"].values[ii],
        "end1": left_df["end"].values[ii],
        "chr2": right_df["chr"].values[jj],
        "start2": right_df["start"].values[jj],
        "end2": right_df["end"].values[jj],
    })


def filter_short_intra(intra, min_dist):
    """Drop same-chromosome pairs whose anchor midpoints are closer than min_dist bp."""
    mid1 = (intra["start1"] + intra["end1"]) / 2
    mid2 = (intra["start2"] + intra["end2"]) / 2
    return intra[(mid1 - mid2).abs() >= min_dist].copy()


# ---------------------------------------------------------------------------
# TADs
# ---------------------------------------------------------------------------

def build_tad_index(tad_df):
    """Sorted TADs per chromosome; warns if TADs overlap (assumed non-overlapping)."""
    index = {}
    n_overlap = 0
    for chrom, grp in tad_df.groupby("chr"):
        grp = grp.sort_values(["start", "end"]).reset_index(drop=True)
        starts, ends = grp["start"].values, grp["end"].values
        n_overlap += int((starts[1:] < ends[:-1]).sum())
        index[chrom] = {"starts": starts, "ends": ends, "tad_ids": grp["tad_id"].values}
    if n_overlap:
        print(f"[WARNING] {n_overlap} overlapping/nested TAD(s). TADs are assumed "
              f"non-overlapping: an anchor is assigned only to the TAD with the closest "
              f"start upstream of it, so some intra-TAD pairs may be called inter-TAD.")
    return index


def assign_tads(chrom, start, end, tad_index):
    """TAD ID fully containing each interval, or None (outside, or across a boundary)."""
    result = np.full(len(chrom), None, dtype=object)
    for c, d in tad_index.items():
        mask = chrom == c
        if not mask.any():
            continue
        idx = np.searchsorted(d["starts"], start[mask], side="right") - 1
        safe = np.maximum(idx, 0)
        inside = (idx >= 0) & (d["ends"][safe] >= end[mask])
        result[mask] = np.where(inside, d["tad_ids"][safe], None)
    return result


def classify_tad_pairs(intra, tad_index):
    """Split same-chromosome pairs into (intra_TAD, inter_TAD, n_pairs_outside_TAD)."""
    t1 = assign_tads(intra["chr1"].values, intra["start1"].values,
                     intra["end1"].values, tad_index)
    t2 = assign_tads(intra["chr2"].values, intra["start2"].values,
                     intra["end2"].values, tad_index)
    t1s, t2s = pd.Series(t1, index=intra.index), pd.Series(t2, index=intra.index)
    both = t1s.notna() & t2s.notna()
    same = both & (t1s == t2s)
    return intra[same].copy(), intra[~same].copy(), int((~both).sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left_anchor", required=True, metavar="BED",
                        help="Left anchor BED (chr start end): anchor1 = heatmap rows "
                             "(left) in APA_stack.py. [required]")
    parser.add_argument("--right_anchor", required=True, metavar="BED",
                        help="Right anchor BED (chr start end): anchor2 = heatmap columns "
                             "(bottom). May be the same file as --left_anchor. [required]")
    parser.add_argument("--tad", required=True, metavar="BED",
                        help="TAD BED (chr start end tad_id), non-overlapping. [required]")
    parser.add_argument("--output_prefix", required=True,
                        help="Writes {prefix}.inter_chr.bedpe, {prefix}.intra_TAD.bedpe "
                             "and {prefix}.inter_TAD.bedpe. [required]")
    parser.add_argument("--min_dist", type=int, default=20000, metavar="BP",
                        help="Minimum distance between anchor midpoints for same-chromosome "
                             "pairs, in bp (default: 20000).")
    parser.add_argument("--keep_temp", action="store_true",
                        help="Also write intermediate BEDPE files (with header) for checking.")
    parser.add_argument("--temp_dir", default=None, metavar="DIR",
                        help="Directory for intermediate files (default: output directory).")
    args = parser.parse_args()

    if args.min_dist < 0:
        sys.exit("[ERROR] --min_dist must be non-negative.")

    prefix = Path(args.output_prefix)
    temp_dir = Path(args.temp_dir) if args.temp_dir else prefix.parent
    temp_base = temp_dir / prefix.name

    def keep(df, step):
        if args.keep_temp:
            path = Path(f"{temp_base}.temp.{step}.bedpe")
            save_bedpe(df, path, header=True)
            print(f"    [temp] {len(df):>12,} pairs  {path}")

    left_path, right_path = Path(args.left_anchor), Path(args.right_anchor)
    same_file = left_path.exists() and right_path.exists() and \
        left_path.resolve() == right_path.resolve()

    tad_df = load_tads(Path(args.tad))
    left_df = sort_anchors(load_bed(left_path)) if same_file else load_bed(left_path)
    right_df = left_df if same_file else load_bed(right_path)

    print(f"TADs  : {args.tad}  ({len(tad_df):,})")
    print(f"Left  : {left_path}  ({len(left_df):,} anchors)")
    print(f"Right : {right_path}  ({len(right_df):,} anchors)")
    print(f"Mode  : {'same file: each unordered pair once, upstream anchor = anchor1' if same_file else 'two files: all left x right pairs'}")

    # Checks before building pairs
    if same_file:
        n_dup = int(left_df.duplicated(["chr", "start", "end"]).sum())
        if n_dup:
            print(f"[WARNING] {n_dup} duplicated anchor(s) in {left_path}: they form "
                  f"zero-distance pairs (removed by --min_dist > 0).")
    anchor_chroms = set(left_df["chr"]) | set(right_df["chr"])
    missing = sorted(anchor_chroms - set(tad_df["chr"]), key=_natural_chrom_key)
    if missing:
        print(f"[WARNING] Anchor chromosome(s) not in the TAD file (their same-chromosome "
              f"pairs all become inter-TAD; check chr naming): "
              f"{', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}")
    n_left, n_right = len(left_df), len(right_df)
    n_expected = n_left * (n_left - 1) // 2 if same_file else n_left * n_right
    if n_expected > LARGE_PAIR_WARNING:
        print(f"[WARNING] {n_expected:,} pairs will be generated (~{n_expected * 60 / 1e9:.1f} "
              f"GB in memory); most are inter-chromosomal.")

    tad_index = build_tad_index(tad_df)

    # 1. All pairs
    pairs = generate_pairs(left_df, right_df, same_file)
    print(f"\n[1] All pairs              : {len(pairs):>12,}")
    keep(pairs, "1.all_pairs")

    # 2. Inter / intra chromosome
    same_chr = pairs["chr1"].values == pairs["chr2"].values
    intra, inter_chr = pairs[same_chr].copy(), pairs[~same_chr].copy()
    del pairs
    print(f"[2] Inter-chromosomal      : {len(inter_chr):>12,}")
    print(f"    Intra-chromosomal      : {len(intra):>12,}")
    keep(intra, "2.intra_chr")

    # 3. Distance filter
    intra_filt = filter_short_intra(intra, args.min_dist)
    print(f"[3] Midpoint distance >= {args.min_dist:,} bp: {len(intra_filt):>12,}  "
          f"(removed {len(intra) - len(intra_filt):,})")
    keep(intra_filt, "3.intra_chr_min_dist")

    # 4. TAD classification
    intra_tad, inter_tad, n_outside = classify_tad_pairs(intra_filt, tad_index)
    print(f"[4] Intra-TAD              : {len(intra_tad):>12,}")
    print(f"    Inter-TAD              : {len(inter_tad):>12,}  "
          f"({n_outside:,} with an anchor not fully inside a TAD)")

    print("\nOutputs:")
    for df, tag in ((inter_chr, "inter_chr"), (intra_tad, "intra_TAD"), (inter_tad, "inter_TAD")):
        path = Path(f"{prefix}.{tag}.bedpe")
        save_bedpe(df, path)
        print(f"    {len(df):>12,} pairs  {path}")
        if len(df) == 0:
            print(f"[WARNING] {path} is empty.")
    print("Done.")


if __name__ == "__main__":
    main()
