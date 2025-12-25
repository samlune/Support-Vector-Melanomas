#!/usr/bin/env python3
import argparse
import pandas as pd
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser(description="Subsample a BED")
    ap.add_argument("--in", dest="inp", required=True, help="input .bed path")
    ap.add_argument("--out", dest="out", required=True, help="output .bed path")
    ap.add_argument("-n", "--nrows", type=int, default=10000, help="rows to sample")
    ap.add_argument("--seed", type=int, default=2, help="random seed")
    ap.add_argument("--by-chrom", action="store_true", help="sample per-chrom proportional (keeps rare chroms)")
    return ap.parse_args()

def main():
    args = parse_args()
    df = pd.read_csv(args.inp, sep="\t", header=None, comment="#")
    if args.by_chrom:
        parts = []
        for _, g in df.groupby(0):
            k = min(len(g), max(1, int(round(len(g) * args.nrows / max(1, len(df))))))
            parts.append(g.sample(n=k, random_state=args.seed))
        out = pd.concat(parts, ignore_index=True)
    else:
        k = min(args.nrows, len(df))
        out = df.sample(n=k, random_state=args.seed)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, sep="\t", header=False, index=False)
    print(f"Wrote {len(out):,} rows: {args.out}")

if __name__ == "__main__":
    main()
