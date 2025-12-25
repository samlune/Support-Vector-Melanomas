#!/usr/bin/env python3
import argparse
import os
import sys
import pandas as pd

def summarize_csv(path, expect_cols=None, key_col=None):
    if not os.path.exists(path):
        print(f"{os.path.basename(path)}: missing")
        return None
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"{os.path.basename(path)}: read_error: {e}")
        return None

    print(os.path.basename(path))
    print(f"rows={len(df)} cols={len(df.columns)}")
    print("columns:", ", ".join(df.columns))

    if "class" in df.columns:
        vc = df["class"].value_counts(dropna=False).to_dict()
        pos = vc.get(1, 0)
        neg = vc.get(0, 0)
        tot = len(df)
        frac_pos = (pos / tot) if tot else 0.0
        print(f"class_counts: pos={pos} neg={neg} other={tot-pos-neg}")
        print(f"class_pos_frac: {frac_pos:.4f}")

    if len(df) > 0:
        nulls = df.isna().sum()
        nonzero = nulls[nulls > 0]
        if len(nonzero):
            print("null_counts:", ", ".join(f"{k}={int(v)}" for k, v in nonzero.items()))
        else:
            print("null_counts: none")
    else:
        print("null_counts: n/a (empty)")

    if expect_cols:
        missing = [c for c in expect_cols if c not in df.columns]
        if missing:
            print("missing_expected_cols:", ", ".join(missing))
        else:
            print("missing_expected_cols: none")

    if key_col and key_col in df.columns:
        dups = df.duplicated(subset=[key_col]).sum()
        print(f"duplicate_{key_col}: {int(dups)}")

        if key_col == "seq_std" and len(df) > 0:
            lengths = df["seq_std"].dropna().astype(str).map(len)
            if not lengths.empty:
                lens_vc = lengths.value_counts().sort_index()
                lens_str = ", ".join(f"{k}:{v}" for k, v in lens_vc.items())
                print(f"seq_std_lengths: {lens_str}")

    print()
    return df

def split_leak_report(dfa, dfb, key_col="seq_std"):
    if dfa is None or dfb is None:
        return
    if key_col not in dfa.columns or key_col not in dfb.columns:
        return
    a = set(dfa[key_col].dropna().astype(str))
    b = set(dfb[key_col].dropna().astype(str))
    inter = a & b
    print(f"split_overlap_{key_col}: {len(inter)}")
    print()

def main():
    p = argparse.ArgumentParser(description="summarize heuristic/agnostic T/V/T outputs")
    p.add_argument("--outdir", required=True, help="directory with *_train.csv, *_validation.csv, *_test.csv")
    p.add_argument("--check_leaks", action="store_true", help="check seq_std overlaps across splits (agnostic only)")
    args = p.parse_args()

    outdir = args.outdir
    if not os.path.isdir(outdir):
        print("bad outdir")
        sys.exit(1)

    files = {
        "heuristic_train": os.path.join(outdir, "heuristic_train.csv"),
        "heuristic_validation": os.path.join(outdir, "heuristic_validation.csv"),
        "heuristic_test": os.path.join(outdir, "heuristic_test.csv"),
        "agnostic_train": os.path.join(outdir, "agnostic_train.csv"),
        "agnostic_validation": os.path.join(outdir, "agnostic_validation.csv"),
        "agnostic_test": os.path.join(outdir, "agnostic_test.csv"),
    }

    heur_expect = ["class", "fiveprime_pyr", "threeprime_g", "gc_frac_10"]
    agno_expect = ["class", "seq_std"]

    print("heuristic")
    ht = summarize_csv(files["heuristic_train"], expect_cols=heur_expect, key_col=None)
    hv = summarize_csv(files["heuristic_validation"], expect_cols=heur_expect, key_col=None)
    he = summarize_csv(files["heuristic_test"], expect_cols=heur_expect, key_col=None)

    for name, df in [("heuristic_train", ht), ("heuristic_validation", hv), ("heuristic_test", he)]:
        if df is not None:
            yy_cols = [c for c in df.columns if c.startswith("yy_")]
            if yy_cols:
                print(f"{name}: yy_cols: " + ", ".join(sorted(yy_cols)))
            else:
                print(f"{name}: yy_cols: none")
    print()

    print("agnostic")
    print("--------")
    at = summarize_csv(files["agnostic_train"], expect_cols=agno_expect, key_col="seq_std")
    av = summarize_csv(files["agnostic_validation"], expect_cols=agno_expect, key_col="seq_std")
    ae = summarize_csv(files["agnostic_test"], expect_cols=agno_expect, key_col="seq_std")

    if args.check_leaks:
        print("split_overlap_checks (agnostic, key=seq_std)")
        print("-------------------------------------------")
        split_leak_report(at, av, key_col="seq_std")
        split_leak_report(at, ae, key_col="seq_std")
        split_leak_report(av, ae, key_col="seq_std")

if __name__ == "__main__":
    main()
