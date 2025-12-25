#!/usr/bin/env python3

'''
# ## Deliverable for Nov. 5
# ### Description
# *Parse .bed files from GSM2585687/8 , extract string literal 10-mers from hg19, sequence-standardize to (5′ → 3′), build the positives and negatives datasets, engineer feature columns for biochemical heuristics, and split by chromosome into train / validation / test with downsampling to ≈ 1:1 class ratio.*
# ### Milestone
# Demonstrate a reproducible preprocessing pipeline that takes .fa and .bed files and returns finalized CSVs for modeling.
# ### Items
# 
# 
# 1.   Reproducible and function pipeline
# 2.   Code writeup
# 3.   Google drive folder with:
#   3a. hg19.fa, raw .bed files for NHF1A and B
#   3b. output T/V/T .csvs for for SVM and logit models
#   3c. config files for runs


##### Index of code: #####
1. Prep
    1.1 Library import
    1.2 Paths
    1.3 Globals
    1.4 Input
        1.4.1 .bed to DF
        1.4.2 FASTA in
    1.5 Misc helpers
        1.5.1 logging
        1.5.2 ok
        1.5.3 pause
2. QC
    2.1 Summarize genomes
    2.2 Check and fix off-by-one frame errs in g1, g2
    2.3 Verify 10-mer centers are good (YY-positive) for >95% of reads in g1, g2
3. Internal helper funcs
    3.1 Get string literals from hg19 for .bed coords
    3.2 Check for base problems
        3.2.1 Check for poison
        3.2.2 Check for ambiguity
        3.2.3 Check for good length
    3.3 Reverse complement
    3.4 Check center type and orientation
    3.5 Seq-std, les-idx
    3.6 Deduplication
        3.6.1 By coord
        3.6.2 By string
        3.6.3 By seq_std
        *3.6.4 Wrapper*
    3.7 Add target col
    3.8 Remove paradoxical negatives
4. Output building
    4.1 Build full table
    4.2 Heuristic functions
        4.2.1 yy_subtype one-hot
        4.2.2 fiveprime_pyr
        4.2.3 threeprime_g
        4.2.4 gc_frac_10
        4.2.5 Wrapper
        4.2.6 Double wrapper
5. Writing the positive datasets
    5.1 Force bed merge
    5.2 Force to valid chromosomes
    5.3 Pool
    5.4 Keep the keeps and drop the drops
6. Writing the negative datasets
    6.1 Pre-masking positives
        6.1.1 Chrom length
        6.1.2 Expand merge intervals
        6.1.3 Build out the blocked regions
    6.2 FASTA sweep
    6.3 Mark paradoxical negatives
    6.4 Drop all bad negative candidates
    6.5 Build negative tables
    6.6 Build local negatives
7. Final data prep
    7.1 Global exclusion filter
    7.2 Downsampling
8. Partitioning
    8.1 Chromosomal splitting
        8.1.1 Assign each datum to a set
        8.1.2 Split df
        8.1.3 Single-pass wrapper
    8.2 Hash splitting
        8.2.1 Hash seeding
        8.2.2 Bin keying
        8.2.3 Bucket from hash
        8.2.4 Split df
9. Master auditing
    9.1 Getting audit cols
        9.1.1 Shared audit ordering
        9.1.2 Enrichment check
        9.1.3 Reorder
    9.2 Master audit
10. Final preprocessing
    10.1 Strip non-modeling columns
        10.1.1 To heuristics (logit)
        10.1.2 To standard sequence (agnostic SVM)
    10.2 Concat +/- and shuffle
11. Output funcs
    11.1 To .csv
    11.2 Describe
    11.3 Quick counts
    11.4 Attach assignments
    11.5 Create run info
    11.6 Append to run info
    11.7 splits per block
    11.8 Save audits
12. Main function
    12.1 argparse
    12.2 configs
        12.2.1 load YAML in
        12.2.2 coalesce
        12.2.3 resolve conflicts between CLI and YAML
        12.2.4 environment setup
        12.2.5 export ultimate configs
    12.3 universal seeding
    12.4 main()
    12.5 .ipynb main() [ONLY IN IPYNB]

##### Pipeline: #####

[Import raw data, set globals, libraries, roots]
↓
[Validate, correct, and verify NHF1s]
↓
[Pool then deduplicate g1, g2 into g]
↓
[Build positives table]
↓
[Get blocked regions of the genome per the pos exclusion filter]
↓
[hg19 sweep for candidate negatives]
↓
[Verify and validate candidate negatives]
↓
[Build negatives table]
↓
[Clear paradoxical sequences]
↓
[Enrich both datasets w/heuristic features]
↓
[Write audit master]
↓
[Split by chromosomes]
↓
[Downsample to desired ratio]
↓
[Strip into heuristic/agnostic model space copies]
↓
[Concat positives and negative for each set under heuristic and agnostic]
↓
[Shuffle datasets]
↓
[Write out]

##### Notes: #####

'Genome forward' means 'in the same order it was in hg19'

'''

##### 1. | Prep #####

# 1.1 | Libraries

from pathlib import Path
import argparse
import pandas as pd
from pyfaidx import Fasta
import numpy as np
import time
import datetime
import random
from typing import Any, Dict, Optional, Tuple
import yaml
import json
import os
import hashlib

# 1.2 | Paths

def _find_project_root():
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        if (p / "Data").exists():
            return p
    return here

DIR_BASE = _find_project_root()
DIR_DATA = DIR_BASE / "Data"
DIR_OUTPUT = DIR_BASE / "outputs"
DIR_OUTPUT_T = DIR_BASE / "test_output"

DIR_BED_A = DIR_DATA / "NHF1_CPD_10J_0h_A.sampled.bed"
DIR_BED_B = DIR_DATA / "NHF1_CPD_10J_0h_B.sampled.bed"
DIR_HG19 = DIR_DATA / "hg19.fa"

# 1.3 | Globals

DNAN = set("ACGTN")
PYR = {"C","T"}
PUR = {"A","G"}
COMP = str.maketrans("ACGTN","TGCAN")

VALID_CHROMS = [f"chr{i}" for i in range(1,23)] + ["chrX"]
CHROMS = VALID_CHROMS

RANDOM_STATE = 2
SAMPLE = 500
K = 10

KILOBASE = 1000

SPLIT_SCHEME = {
    "train": [f'chr{i}' for i in range(1,18)],
    "validation": ['chr19', 'chr20', 'chr22'],
    "test": ['chr18', 'chr21', 'chrX']
}

BED_COLS = ["chrom","start","end","name"]

## 1.4 | Inputs

# 1.4.1 | .bed in

def load_bed(path):
    return pd.read_csv(path, sep="\t", header=None, comment="#",names=BED_COLS, usecols=[0,1,2,3], engine="c")  

# 1.4.2 | FASTA in

def load_fasta(path):
    return Fasta(path, rebuild=False, as_raw=True, sequence_always_upper=True)

## 1.5 | Misc

# 1.5.1 | Logging 
def log(msg, *, level="info"): 
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S") 
    print(f"[{ts}] [{level}] {msg}", flush=True)

# 1.5.2 | Ok
    
def ok(msg, *, t=3):
    log(msg)
    time.sleep(t)

def step_start(name: str) -> float:
    """Log the start of a major step and return a timestamp."""
    log(f"[step] {name} ...")
    return time.time()

def step_end(name: str, t0: float):
    """Log completion time of a major step."""
    dt = time.time() - t0
    if dt < 60:
        log(f"[step] {name} done in {dt:.1f} s")
    else:
        log(f"[step] {name} done in {dt/60:.2f} min ({dt:.1f} s)")

# 1.5.3 | Pause

def section_pause(msg, *, t=6):
    log(msg)
    time.sleep(t)

##### 2. | QC #####

# 2.1 | Summarize

def summarize(df):
    n = len(df)
    lengths = (df["end"] - df["start"])
    vc = lengths.value_counts().sort_values(ascending=False).head(10)
    dups = df.duplicated(subset=["chrom","start","end"]).sum()
    nan_rows = df.isna().any(axis=1).sum()
    neg_starts = (df["start"] < 0).sum()
    inverted = (df["end"] <= df["start"]).sum()

    print(".bed summary")
    print(f"rows: {n}")
    print(f"columns: {list(df.columns)}")
    print(f"Expected chromosomes: {', '.join(CHROMS)}")
    print(f"Chromosomes in df: {df['chrom'].nunique()}")
    print(f"starts: min={int(df['start'].min())} max={int(df['start'].max())}")
    print(f"ends: min={int(df['end'].min())} max={int(df['end'].max())}")
    print("interval lengths:", list(zip(vc.index.tolist(), vc.values.tolist())))

    if (lengths == K).any():
        pct10 = 100.0 * (lengths == K).sum() / n
        print(f"% reads of length 10bp: {pct10:.2f}%")
    if dups:
        print(f"{dups} duplicate reads.")
    if nan_rows:
        print(f" {nan_rows} rows w/ NaN values.")
    if neg_starts:
        print(f"{neg_starts} reads w/ negative start coordinates.")
    if inverted:
        print(f"{inverted} reads w/ backwards start/end coordinates.")
    print("end of summary\n")

# 2.2 | Check/repair coordinate errs

def correct_frame_offset(bed_df, fa, sample=SAMPLE):
    pairs=[(2,3),(3,4),(4,5),(5,6),(6,7)]
    counts={p:[0,0] for p in pairs}
    sub=bed_df.sample(n=sample,random_state=RANDOM_STATE) if 0<sample<len(bed_df) else bed_df
    for _,r in sub.iterrows():
        s,e=int(r.start),int(r.end)
        seq=str(fa[r.chrom][s:e]).upper()
        if len(seq)<8 or "N" in seq: 
            continue
        for i,j in pairs:
            counts[(i,j)][1]+=1
            if seq[i] in PYR and seq[j] in PYR: 
                counts[(i,j)][0]+=1
    rates={pair: hits/max(1,tot) for pair,(hits,tot) in counts.items()}
    best_pair = max(rates, key=rates.get)
    offset=0
    if best_pair == (3,4):
        offset=+1
    elif best_pair == (5,6):
        offset=-1
    if offset==0:
        return bed_df, pd.DataFrame(columns=bed_df.columns), 0, rates, offset
    df2 = bed_df.copy()
    audit = df2.copy()[["chrom","start","end"]]
    audit = audit.rename(columns={"start":"start_old","end":"end_old"})
    df2["start"] = (df2["start"] + offset).clip(lower=0).astype(int)
    df2["end"] = (df2["end"]   + offset).astype(int)
    audit = audit.join(df2[["start","end"]]).assign(offset_applied=offset)
    return df2, audit, len(df2), rates, offset


# 2.3 | Verify read centers are good (YY+)

def validate_by_centers(df, fa):
    n = min(SAMPLE, len(df))
    df_sub = df.sample(n=n, random_state=RANDOM_STATE) if n > 0 else df
    good = 0
    total = len(df_sub)
    bad = []
    for _, r in df_sub.iterrows():
        start, end = int(r.start), int(r.end)
        seq = str(fa[r.chrom][start:end]).upper()
        if len(seq) <= 5:
            bad.append((r.chrom, start, end, seq))
            continue
        b1, b2 = seq[4], seq[5]
        if ((b1 in PYR and b2 in PYR) or (b1 in PUR and b2 in PUR)):
            good += 1
        else:
            bad.append((r.chrom, start, end, seq))
    print("Good center dimers under hg19 order:")
    print(f"Total: {total}; pass: {good}/{total} ({100.0*good/max(1,total):.1f}%)")
    if bad[:5]:
        print("fails:")
        for ex in bad[:5]:
            print(ex)
    if good/total * 100.0 <= 95:
        print("subpar .bed read")

##### 3. | Internal helpers #####

# 3.1 | Extract string literals of reads

def _get_seq_from_fasta(fa, chrom, start, end):
    return str(fa[chrom][int(start):int(end)]).upper()

## 3.2 | Read verification

# 3.2.1 | Poison characters

def _has_poison_chars(read):
    ru = read.upper()
    return any(b not in DNAN for b in ru)

# 3.2.2 | Ambiguous bases

def _is_ambiguous_ATGCN(read):
    ru = read.upper()
    return "N" in ru

# 3.2.3 | Check for faulty read length

def _is_valid_length(read):
    return len(read) == K

# 3.3 | Reverse complement

def _reverse_complement(read):
    return read.translate(COMP)[::-1]

# 3.4 | Check center orientation and type

def _detect_center_and_direction(read):
    if len(read) < 6:
        return None, None
    center = read[4:6]
    if center[0] in PYR and center[1] in PYR:
        return center, 'forward'
    if center[0] in PUR and center[1] in PUR:
        return center, 'reverse'
    else:
        return center, None

# 3.5 | Seq-standardize and lesion index

def _standardize_and_lesion_index(read):
    # Returns standardized seq, original seq, standardized center, original center, direction, keep y/n, why
    if not isinstance(read, str):
        return None, read, None, None, None, False, "Bad dtype"

    read_upper = read.upper()
    if len(read_upper) != K:
        return None, read_upper, None, None, None, False, "Bad length"

    if _has_poison_chars(read_upper):
        return None, read_upper, None, None, None, False, "Poison characters"

    if _is_ambiguous_ATGCN(read_upper):
        return None, read_upper, None, None, None, False, "Ambiguous bases"

    center_orig, direction = _detect_center_and_direction(read_upper)

    if not direction:
        return None, read_upper, None, center_orig, None, False, "Bad center"

    if direction == 'reverse':
        seq_std = _reverse_complement(read_upper)
        strand = '-'

    else:
        seq_std = read_upper
        strand = '+'

    center_std = seq_std[4:6]

    return seq_std, read_upper, center_std, center_orig, strand, True, "ok"

## 3.6 | Deduplicate

# 3.6.1 | By coordinates

def _deduplicate_by_coords(df, radius_bp=0):
# IMPORTANT!! THE FIRST DF RETURNED IS THE ONE TO CALL DOWNSTREAM!! THE SECOND IS FOR AUDITING!!
    if radius_bp == 0:
        deduped = df.sort_values(["chrom","start","end"], kind="mergesort").drop_duplicates(subset=["chrom","start","end"], keep="first")
        audit = df.loc[~df.index.isin(deduped.index)].copy()
        if not audit.empty:
            audit["reason"] = "exact_coord_duplicate"
        return deduped.reset_index(drop=True), audit.reset_index(drop=True), len(audit)
    else:
        df = df.sort_values(["chrom","start","end"], kind="mergesort")
        
    deduped_rows, dropped_rows = [], []
    prev_chrom, prev_start = None, -float("inf")
    for _, row in df.iterrows():
        if row["chrom"] != prev_chrom or row["start"] - prev_start > radius_bp:
            deduped_rows.append(row)
            prev_chrom, prev_start = row["chrom"], row["start"]
        else:
            dropped_rows.append(row)
    deduped_df = pd.DataFrame(deduped_rows).reset_index(drop=True)
    audit_df = pd.DataFrame(dropped_rows).reset_index(drop=True)
    if not audit_df.empty:
        audit_df["reason"] = f"within_radius_{radius_bp}_bp_of_prev"
    return deduped_df, audit_df, len(audit_df)

# 3.6.2 | By kmer

def _deduplicate_by_kmer(df):
    # IMPORTANT!! THE FIRST DF RETURNED IS THE ONE TO CALL DOWNSTREAM!! THE SECOND IS FOR AUDITING!!
    df = df.copy()
    len_before = len(df)
    mask = df.duplicated(subset=["seq_std"], keep="first")
    df_dedup = df[~mask].reset_index(drop=True)
    df_duplicates = df[mask].reset_index(drop=True)
    print(f"{len_before - len(df_dedup)} duplicates")
    return df_dedup, df_duplicates, len(df_duplicates)

# 3.6.3 | By seq std
def dedup_by_seq_std(df, who="df"):
# IMPORTANT!! THE FIRST DF RETURNED IS THE ONE TO CALL DOWNSTREAM!! THE SECOND IS FOR AUDITING!!
    df = df.copy()
    if "seq_std" not in df.columns:
        return df, df.iloc[0:0].copy(), 0
    mask = df.duplicated(subset=["seq_std"], keep="first")
    kept = df.loc[~mask].reset_index(drop=True)
    audit = df.loc[mask].copy()
    if not audit.empty:
        audit["reason"] = f"duplicate_seq_std_within_{who}"
    return kept, audit, int(mask.sum())

# 3.6.4 | Combined wrapper (NOT IN USE)

#def _deduplicate(df, mode = "coord"):
#    if mode == "coord":
#        return _deduplicate_by_coords(df)
#    elif mode == "kmer":
#        return _deduplicate_by_kmer(df)
#    else:
#        raise ValueError("bad mode")

# 3.7 | Add target var col

def _add_class(df, label):
    df = df.copy()
    df["class"] = np.full(len(df), label)
    return df

# 3.8 | Remove paradox negs

def remove_paradox_negatives_by_seq_std(neg_df, pos_df):
    if "seq_std" not in neg_df.columns or "seq_std" not in pos_df.columns:
        return neg_df, neg_df.iloc[0:0].copy(), 0
    pos_set = set(pos_df["seq_std"].dropna().unique())
    drop_mask = neg_df["seq_std"].isin(pos_set)
    kept = neg_df.loc[~drop_mask].reset_index(drop=True)
    audit = neg_df.loc[drop_mask].copy()
    if not audit.empty:
        audit["reason"] = "paradox_negative_seq_std_in_pos"
    return kept, audit, int(drop_mask.sum())

##### 4. | Output building #####

# 4.1 | Full table build

def feature_table_from_bed(bed_df, fa, flank=2, k=10, pos_col="start"):
    rows = []

    for chrom, g in bed_df.groupby("chrom", sort=False):

        chrom_seq = str(fa[chrom][:]).upper()
        chrom_len = len(chrom_seq)

        starts = g[pos_col].to_numpy()

        for s in starts:
            center = int(s)
            start = center - flank
            end = center + flank + 2

            if start < 0 or end > chrom_len:
                continue

            seq_full = chrom_seq[center - k//2 : center + k//2]
            if len(seq_full) != k or "N" in seq_full:
                continue

            rows.append({
                "chrom": chrom,
                "start": center,
                "end": center + 1,
                "seq_genome": seq_full,
                "center_genome": seq_full[4:6],
                "seq_std": seq_full,
                "center_std": seq_full[4:6],
                "class": 1
            })

    return pd.DataFrame(rows)


## 4.2 | Heuristic functions

# 4.2.1 | yy_subtype

def _encode_yy_subtype(df, col_center="center_std", drop_tt=False):
    df = df.copy()
    yys = ["TT", "TC", "CT", "CC"]
    df[col_center] = (
        df[col_center]
        .str.upper()
        .astype(pd.CategoricalDtype(categories=yys))
    )
    df = df[df[col_center].notna()].reset_index(drop=True)

    dummies = pd.get_dummies(df[col_center], prefix="yy", dtype=int)

    if drop_tt and "yy_TT" in dummies.columns:
        dummies = dummies.drop(columns=["yy_TT"])

    want = [f"yy_{y}" for y in yys if not (drop_tt and y == "TT")]
    for c in want:
        if c not in dummies:
            dummies[c] = 0

    df = pd.concat([df, dummies[want]], axis=1)
    return df

# 4.2.2 | fiveprime_pyr

def fiveprime_pyr(seq):
    s = seq.upper()
    return s[3] in PYR

# 4.2.3 | threeprime_g

def threeprime_g(seq):
    s = seq.upper()
    return s[6] == 'G'

# 4.2.4 | gc_frac_10

def gc_frac_10(seq):
    s = seq.upper()
    return (s.count('C') + s.count('G'))/K

# 4.2.5 | Heuristics wrapper

def add_heuristics(df, seq_col="seq_std"):
    df = df.copy()
    if seq_col not in df.columns:
        raise ValueError(f"no {seq_col!r}")
    df = df[df[seq_col].notna()].reset_index(drop=True)
    df["fiveprime_pyr"] = df[seq_col].map(fiveprime_pyr)
    df["threeprime_g"] = df[seq_col].map(threeprime_g)
    df["gc_frac_10"] = df[seq_col].map(gc_frac_10)
    return df

# 4.2.6 | Double wrapper

def enrich(df):
    df = df.copy()

    # Ensure we have a center_std column
    if "center_std" not in df.columns:
        if "seq_std" in df.columns:
            # 10-mer with center at positions 4 and 5
            df["center_std"] = df["seq_std"].str[4:6]
        elif "center_genome" in df.columns:
            # Fallback if only genome-based center is available
            df["center_std"] = df["center_genome"]
        else:
            raise ValueError(
                "enrich(df): df must contain either 'center_std', 'seq_std', "
                "or 'center_genome' to derive the YY center."
            )

    df = _encode_yy_subtype(df, "center_std")
    df = add_heuristics(df, "seq_std")
    return df

##### 5. | Writing pos dataset P #####

# 5.1 | Force beds to play nice

def _coerce_bed_types(df):
    df1 = df.copy()
    df1["chrom"] = df1["chrom"].astype(str)
    df1["start"] = pd.to_numeric(df1["start"], errors="coerce").astype("Int64")
    df1["end"] = pd.to_numeric(df1["end"], errors="coerce").astype("Int64")

    ok_mask = df1[["chrom","start","end"]].notna().all(axis=1)
    kept = df1.loc[ok_mask].reset_index(drop=True)
    audit = df1.loc[~ok_mask].copy()
    if not audit.empty:
        audit["reason"] = "bad_types_or_nan"
    return kept, audit, len(audit)

# 5.2 | Force to valid chromosomes

def filter_to_valid_chroms(df, valid=VALID_CHROMS, name="df"):
    bad_mask = ~df["chrom"].isin(valid)
    audit = df.loc[bad_mask].copy()
    if not audit.empty:
        audit["reason"] = "noncanonical_chrom"
        print(f"[warn] {name}: dropping non-canonical chroms: {sorted(audit['chrom'].unique())}")
    kept = df.loc[~bad_mask].reset_index(drop=True)
    return kept, audit, len(audit)

# 5.3 | Pool

def pool(*dfs):
    return pd.concat(dfs, ignore_index=True)

# 5.4 | Keep only good

def _keep_only_good(df):
    df = df.copy()

    if "keep" not in df.columns:
        kept = df.reset_index(drop=True)
        audit = df.iloc[0:0].copy()
        return kept, audit, 0

    k = df["keep"]
    if k.dtype != "bool":
        k = k.astype("boolean")

    bad_mask = ~k.fillna(False).to_numpy()

    audit = df.loc[bad_mask].copy()
    if not audit.empty:
        if "drop_reason" in audit.columns:
            audit["reason"] = audit["drop_reason"].where(
                audit["drop_reason"].notna(), "keep_false_or_invalid"
            )
        else:
            audit["reason"] = "keep_false_or_invalid"

    kept = df.loc[~bad_mask].reset_index(drop=True)
    return kept, audit.reset_index(drop=True), int(bad_mask.sum())


##### 6. | Writing neg dataset N #####

## 6.1 | Pre-masking positives for optimization

# 6.1.1 | Get chrom len

def _chrom_len(fa, chrom):
    return len(fa[chrom][:])

# 6.1.2 | Expand the merge intervals with the kilobase filter

def _expand_and_merge_intervals(df, pad, chrom_len):
    if df.empty:
        return np.empty((0, 2), dtype=np.int64)

    arr = df[["start", "end"]].to_numpy(np.int64)
    arr[:, 0] = np.maximum(0, arr[:, 0] - pad)
    arr[:, 1] = np.minimum(chrom_len, arr[:, 1] + pad)

    order = np.argsort(arr[:, 0], kind="mergesort")
    arr = arr[order]

    merged = []
    for s, e in arr:
        if not merged or s > merged[-1][1]:
            merged.append([int(s), int(e)])
        else:
            if e > merged[-1][1]:
                merged[-1][1] = int(e)
    return np.asarray(merged, dtype=np.int64)

def build_blocked_regions(pos_df, fa, pad):
    blocked = {}
    for chrom, g in pos_df.groupby("chrom", sort=False):
        clen = _chrom_len(fa, chrom)
        merged = _expand_and_merge_intervals(g, pad=pad, chrom_len=clen)
        blocked[chrom] = merged
    return blocked

# 6.2 | Sweep hg19

def sweep_hg19_yy(fa, stride=1, k=10):
    rows = []

    for chrom in fa.keys():
        chrom_seq = str(fa[chrom][:]).upper()
        chrom_len = len(chrom_seq)

        seq_arr = np.frombuffer(chrom_seq.encode("ascii"), dtype="S1")
        is_Y = np.isin(seq_arr, [b"C", b"T"])

        yy_idx = np.where(is_Y[:-1] & is_Y[1:])[0]

        for pos in yy_idx[::stride]:
            start = pos - (k//2 - 1)
            end = start + k

            if start < 0 or end > chrom_len:
                continue

            seq = chrom_seq[start:end]
            if "N" in seq:
                continue

            rows.append({
                "chrom": chrom,
                "start": start,
                "end": end,
                "seq_genome": seq,
                "center_genome": seq[4:6],
                "seq_std": seq,
                "center_std": seq[4:6],
                "class": 0  # will be filtered later
            })

    return pd.DataFrame(rows)


# 6.3 | Remove negatives that occupy the same slice of hg19 as a positive

def remove_pos_neg_dupes(neg_df, pos_df):
    pos_map = (
        pos_df.groupby("chrom")["start"]
        .apply(lambda x: sorted(x.tolist()))
        .to_dict()
    )

    keep_mask = []
    dropped_records = []

    for idx, r in neg_df.iterrows():
        chrom = r.chrom
        ns, ne = int(r.start), int(r.end)

        if chrom not in pos_map:
            keep_mask.append(True)
            continue

        bad = False
        for ps in pos_map[chrom]:
            if ns <= ps < ne: 
                bad = True
                break

        if bad:
            keep_mask.append(False)
            dropped_records.append(idx)
        else:
            keep_mask.append(True)

    filtered = neg_df[pd.Series(keep_mask, index=neg_df.index)].reset_index(drop=True)

    dropped_df = neg_df.loc[dropped_records].copy()
    dropped_df["reason"] = "overlaps_positive_slice"

    return filtered, dropped_df, len(dropped_records)


# 6.4 | Drop bad negatives

def clean_negatives(neg_cands):
    neg_cands = neg_cands.copy()
    neg_cands = neg_cands[(neg_cands["keep"] == True) & neg_cands["seq_std"].notna()].reset_index(drop=True)
    neg_clean, paradoxes, paradox_count = _deduplicate_by_kmer(neg_cands)
    return neg_clean, paradoxes, paradox_count

# 6.5 | Build tables

def build_negatives(fa,pos_df, chroms, k = K, stride = 1, max_per_chrom = None, pad = KILOBASE):
    blocked = build_blocked_regions(pos_df, fa, pad=pad)
    neg_cands = sweep_hg19_yy(fa, stride=stride, k=k)
    neg_cands, overlaps, overlap_count = remove_pos_neg_dupes(neg_cands, pos_df)
    neg_clean, paradoxes, paradox_count = clean_negatives(neg_cands)
    neg_final = _add_class(neg_clean, 0)
    return neg_final, overlaps, overlap_count, paradoxes, paradox_count

# 6.6 | Build local negatives

# def build_local_negatives(pos_df, fa, window=200, k=10):
#     rows = []

#     # --- NEW: Group positives by chromosome so we load each chromosome once ---
#     for chrom, g in pos_df.groupby("chrom", sort=False):

#         # --- NEW: preload chromosome sequence ONCE as a plain string ---
#         chrom_seq = str(fa[chrom][:]).upper()
#         chrom_len = len(chrom_seq)

#         # iterate over all positives on this chromosome
#         for _, r in g.iterrows():
#             center_start = int(r["start"])
#             center_end = int(r["end"])

#             # choose up/down direction
#             direction = np.random.choice(["up", "down"])

#             if direction == "up":
#                 start_min = max(0, center_start - window)
#                 start_max = max(0, center_start - k)
#             else:
#                 start_min = min(center_end, chrom_len - k)
#                 start_max = min(center_end + window, chrom_len - k)

#             if start_max <= start_min:
#                 continue

#             start = int(np.random.randint(start_min, start_max))
#             end = start + k

#             # --- NEW: FAST slice from cached string instead of fa[chrom][start:end] ---
#             seq = chrom_seq[start:end]
#             if "N" in seq or len(seq) != k:
#                 continue

#             rows.append({
#                 "source_id": "local_neg",
#                 "chrom": chrom,
#                 "start": start,
#                 "end": end,
#                 "seq_genome": seq,
#                 "center_genome": seq[4:6],
#                 "direction": "+",
#                 "seq_std": seq,
#                 "center_std": seq[4:6],
#                 "keep": True,
#                 "drop_reason": None,
#                 "class": 0
#             })

#     return pd.DataFrame(rows)

def build_local_negatives(pos_df, fa, window=200, k=10, negs_per_pos=1):
    rows = []
    total_pos = len(pos_df)
    pos_seen = 0

    log(f"[local_neg] starting build_local_negatives: {total_pos:,} positives, "
        f"window={window}, k={k}, negs_per_pos={negs_per_pos}")


    for chrom, g in pos_df.groupby("chrom", sort=False):
        chrom_seq = str(fa[chrom][:]).upper()
        chrom_len = len(chrom_seq)
        n_pos_chrom = len(g)

        log(f"[local_neg] chrom={chrom}: {n_pos_chrom:,} positives")

        n_neg_before = len(rows)

        for _, r in g.iterrows():
            center_start = int(r["start"])
            center_end = int(r["end"])

            for _ in range(negs_per_pos):
                direction = np.random.choice(["up", "down"])

                if direction == "up":
                    start_min = max(0, center_start - window)
                    start_max = max(0, center_start - k)
                else:
                    start_min = min(center_end, chrom_len - k)
                    start_max = min(center_end + window, chrom_len - k)

                if start_max <= start_min:
                    continue

                start = int(np.random.randint(start_min, start_max))
                end = start + k

                seq = chrom_seq[start:end]
                if "N" in seq or len(seq) != k:
                    continue

                rows.append({
                    "source_id": "local_neg",
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "seq_genome": seq,
                    "center_genome": seq[4:6],
                    "direction": "+",
                    "seq_std": seq,
                    "center_std": seq[4:6],
                    "keep": True,
                    "drop_reason": None,
                    "class": 0
                })
            pos_seen += 1
            if pos_seen % 100_000 == 0:
                log(f"[local_neg] processed {pos_seen:,}/{total_pos:,} positives "
                    f"({pos_seen/total_pos:5.1%}), total negatives so far={len(rows):,}")                            
        n_neg_after = len(rows)
        log(f"[local_neg] chrom={chrom}: generated {n_neg_after - n_neg_before:,} new negatives "
            f"(running total={n_neg_after:,})")
    neg_df = pd.DataFrame(rows)

    log(f"[local_neg] finished build_local_negatives: {len(neg_df):,} negatives total")

    return neg_df


##### 7. | Final data prep #####

# 7.1 | Exclude negs

def negative_exclusion_filter(neg_df, pos_df, pad=50):
    pos_starts = pos_df["start"].to_numpy() - pad
    pos_ends   = pos_df["end"].to_numpy() + pad

    neg_starts = neg_df["start"].to_numpy()
    neg_ends   = neg_df["end"].to_numpy()

    keep = np.ones(len(neg_df), dtype=bool)

    for ps, pe in zip(pos_starts, pos_ends):
        overlap = (neg_starts < pe) & (neg_ends > ps)
        keep &= ~overlap

    return neg_df[keep].copy()


# 7.2 | Downsample

def downsample_to_ratio(pos_df, neg_df, ratio_pos_to_neg = 1.0):
    n_pos = len(pos_df)
    n_neg = len(neg_df)
    if n_pos == 0 or n_neg == 0:
        return pos_df.reset_index(drop=True), neg_df.reset_index(drop=True)

    target_pos = int(round(ratio_pos_to_neg * n_neg))
    target_neg = int(round((1.0 / max(ratio_pos_to_neg, 1e-9)) * n_pos))

    if n_pos > target_pos:
        pos_df = pos_df.sample(n=target_pos, random_state=RANDOM_STATE)
    if n_neg > target_neg:
        neg_df = neg_df.sample(n=target_neg, random_state=RANDOM_STATE)

    return pos_df.reset_index(drop=True), neg_df.reset_index(drop=True)

##### 8. | Partition #####

## 8.1 | Chromosomal splitting

# 8.1.1 | Give each row an assignment

def assign_to_set(df, scheme = SPLIT_SCHEME, col = "set_assignment"):
    df = df.copy()
    rev = {c: split for split, chroms in scheme.items() for c in chroms}
    df['set_assignment'] = df["chrom"].map(rev).fillna("train")
    return df

# 8.1.2 | Actual splitter

def split_dfs(df, col):
    return {k: v.reset_index(drop=True) for k, v in df.groupby(col, sort=False)}

# 8.1.3 | One-pass T/V/T wrapper

def split_train_val_test(df, scheme = SPLIT_SCHEME):
    if "chrom" not in df.columns:
        raise ValueError("no chrom")

    df2 = assign_to_set(df, scheme=scheme)
    parts = split_dfs(df2, col= "set_assignment")
    empty = pd.DataFrame(columns=df.columns)

    train_df = parts.get("train", empty).reset_index(drop=True)
    val_df = parts.get("validation", empty).reset_index(drop=True)
    test_df = parts.get("test", empty).reset_index(drop=True)

    return train_df, val_df, test_df

## 8.2 | Bin-mode splitting

# 8.2.1 | Hash seed

def _hash01(s, seed = RANDOM_STATE):
    s2 = f"{seed}|{s}"
    h = hashlib.md5(s2.encode()).hexdigest()
    return (int(h, 16)%10000000)/10000000.0

# 8.2.2 | Bin keying

def assign_bin_key(chrom, pos, bin_mb):
    bin_idx = int(pos) // (bin_mb * 1000000)
    return f"{chrom}:{bin_idx}"

# 8.2.3 | Bucket from hash

def bucket_from_hash(r, train_p, val_p):
    if r < train_p:
        return "train"
    elif r < train_p + val_p:
        return "val"
    return "test"

# 8.2.4 | DF splitting 

def grouped_split_df(df, chrom_col, pos_col, bin_mb, train_p, val_p, seed):
    if chrom_col not in df.columns:
        raise ValueError('missing chrom col')
    if pos_col not in df.columns:
        raise ValueError('missing pos col')
    bin_keys = df[[chrom_col, pos_col]].apply(lambda r: assign_bin_key(str(r[chrom_col]), int(r[pos_col]), bin_mb), axis=1)
    uniq_bins = bin_keys.drop_duplicates().to_numpy()
    #bin_to_bucket = {bk: bucket_from_hash(_hash01(bk, seed), train_p, val_p) for bk in uniq_bins}

    hashes = np.array([_hash01(bucket, seed) for bucket in uniq_bins])
    order = np.argsort(hashes)
    n_train = int(round(train_p*(len(uniq_bins))))
    n_val = int(round(val_p*(len(uniq_bins))))

    labels = np.array(["test"] * (len(uniq_bins)), dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train:n_train + n_val]] = "val"

    lut = dict(zip(uniq_bins, labels))
    buckets = bin_keys.map(lut)

    train = df[buckets.eq("train")].copy()
    validation = df[buckets.eq("val")].copy()
    test = df[buckets.eq("test")].copy()
    return train, validation, test

##### 9. | Audit table builds #####

## 9.1 | Get audit cols in a list

# 9.1.1 | Shared audit ordering

def _audit_order(df):
    yy_cols = [c for c in df.columns if c.startswith("yy_")]
    base = [
        "seq_genome", "seq_std", "direction", "center_genome", "center_std",
        *sorted(yy_cols),
        "fiveprime_pyr", "threeprime_g", "gc_frac_10",
        "chrom", "start", "end",
        "class", "keep", "drop_reason",
        "set_assignment",
        "source_id"]
    return [c for c in base if c in df.columns]

# 9.1.2 | Check for enrichment

def _ensure_enriched(df):
    has_yy = any(c.startswith("yy_") for c in df.columns)
    has_heur = all(c in df.columns for c in ["fiveprime_pyr","threeprime_g","gc_frac_10"])
    if not (has_yy and has_heur):
        df = enrich(df)
    return df

# 9.1.3 | Reorder

def _reorder_for_audit(df):
    cols = _audit_order(df)
    return df.loc[:, cols].copy()

# 9.2 | Master audit

def build_audit_master(pos_df, neg_df, scheme=SPLIT_SCHEME, add_source=True):
    pos = _ensure_enriched(pos_df).copy()
    neg = _ensure_enriched(neg_df).copy()
    if add_source:
        if "source" not in pos.columns: pos["source"] = "pos"
        if "source" not in neg.columns: neg["source"] = "neg"
    pos = assign_to_set(pos, scheme=scheme)
    neg = assign_to_set(neg, scheme=scheme)

    audit = pd.concat([pos, neg], ignore_index=True)
    return _reorder_for_audit(audit)

##### 10. | Final preprocessings #####

## 10.1 | Strip non-modeling columns

# 10.1.1 | For logit

def strip_to_heuristic_space(df):
    df = df.copy()
    required = ["yy_TT", "yy_TC", "yy_CT", "yy_CC", "fiveprime_pyr", "threeprime_g", "gc_frac_10", "class"]
    for c in required:
        if c not in df.columns:
            df[c] = 0 if c.startswith("yy_") else (False if c in ("fiveprime_pyr","threeprime_g") else np.nan)
    for c in ["yy_TT","yy_TC","yy_CT","yy_CC"]:
        df[c] = df[c].astype(int)
    for c in ["fiveprime_pyr","threeprime_g"]:
        df[c] = df[c].astype(bool)
    if "gc_frac_10" in df:
        df["gc_frac_10"] = df["gc_frac_10"].astype(float)
    return df[required]


# 10.1.2 | For agnostic SVM

def strip_to_agnostic_space(df):
    keeps = ["seq_std", "class"]
    return df.loc[:, [c for c in keeps if c in df.columns]].copy()

# 10.2 | Concatenate and shuffle prepared data

def concat_and_shuffle(pos_df, neg_df, random_state = RANDOM_STATE, order = None):
    if order is None:
        common_cols = [c for c in pos_df.columns if c in neg_df.columns]
    else:
        common_cols = [c for c in order if c in pos_df.columns and c in neg_df.columns]

    pos_df = pos_df[common_cols].copy()
    neg_df = neg_df[common_cols].copy()
    df = pd.concat([pos_df, neg_df], ignore_index=True)
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df

##### 11. | Output functions #####

# 11.1 | CSV Output Helper

def save_csvs(dfs, outdir, gzip=False):
    outdir.mkdir(parents=True, exist_ok=True)
    for name, df in dfs.items():
        fp = outdir / (f"{name}.csv.gz" if gzip else f"{name}.csv")
        df.to_csv(fp, index=False, compression="gzip" if gzip else None)
        log(f"wrote {fp}")

# 11.2 | Describer

def describe_output(df, name):
    print(name)
    print(f"shape: {df.shape[0]}, {df.shape[1]} cols")
    print("cols:", list(df.columns))
    print(df["class"].value_counts(dropna=False) if "class" in df.columns else "(no class col)")
    if "chrom" in df.columns:
        print("chromosomes:", df["chrom"].nunique())
    print()

# 11.3 | Quick counts 
       
def quick_counts(tag, df):
    pos = int((df.get("class")==1).sum()) if "class" in df else 0
    neg = int((df.get("class")==0).sum()) if "class" in df else 0
    log(f"{tag}: rows={len(df):,} pos={pos:,} neg={neg:,}")

# 11.4 | Attach assignments
    
def attach_assignment(df, c_col, p_col, bin_mb_size, tr_p, val_p):
    bins = df[[c_col, p_col]].apply(lambda r: assign_bin_key(str(r[c_col]), int(r[p_col]), bin_mb_size), axis = 1)
    uniq = bins.drop_duplicates()
    lut = {bucket: bucket_from_hash(_hash01(bucket, RANDOM_STATE), tr_p, val_p) for bucket in uniq}
    return df.assign(set_assignment = bins.map(lut))

# 11.5 | run info

def _runinfo_path(outdir):
    p = Path(outdir) / "run_info.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p

# 11.6 | append run info

def _append_runinfo(outdir, text):
    rp = _runinfo_path(outdir)
    with open(rp, "a") as f:
        f.write(text.rstrip("\n") + "\n")

# 11.7 | splits per block
        
def _split_counts_block(title, splits):
    lines = [f"\n## {title}"]
    for name, (p, n) in splits.items():
        pos, neg = len(p), len(n)
        tot = pos + neg
        lines.append(f"- {name:<10} pos={pos:,}  neg={neg:,}  total={tot:,}")
    return "\n".join(lines) + "\n"

# 11.8 | audit saving
def _save_audits(outdir, gzip, **named_dfs):
    if any(v is None for v in named_dfs.values()):
        named_dfs = {k:v for k,v in named_dfs.items() if v is not None}
    if named_dfs:
        save_csvs(named_dfs, Path(outdir), gzip)

        
##### 12. | main() #####

# 12.1 | argparse

def parse_args():
    parser = argparse.ArgumentParser(description='construct T/V/T +/- .csv datasets from .fa and .bed inputs')
    parser.add_argument("--config", type=str, default=None,help="YAML config file with paths/params/flags")

    parser.add_argument("--bed_a", type=str, default=None, help="NHF1_CPD_10J_0h_A.bed path")
    parser.add_argument("--bed_b", type=str, default=None, help="NHF1_CPD_10J_0h_B.bed path")
    parser.add_argument("--fasta", type=str, default=None, help="hg19.fa path")
    parser.add_argument("--outdir", type=str, default=None, help="output directory (will be created)")

    parser.add_argument("--max_per_chrom", type=int, default=None, help="cap on negatives per chromosome")
    parser.add_argument("--stride", type=int, default=None, help="hg19 sweep step")
    parser.add_argument("--ratio", type=float, default=None, help="downsampling target ratio of pos/neg")
    parser.add_argument("--audit_path", type=str, default=None, help="explicit path for audit_master")
    parser.add_argument("--neg_pad", type=int, default=None, help="exclusion pad (bp) around positives")
    parser.add_argument("--pos_mask_frac", type=float, default=None, help="frac of pos used for exclusion mask")

    parser.add_argument("--random_state", type=int, default=None, help="RNG seed")

    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--gzip", action="store_true", help="write gzip CSVs")
    return parser.parse_args()

## 12.2 | configs

# 12.2.1 | load yaml in

def load_yaml_config(path):
    if not path:
        return {}
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

# 12.2.2 | coalesce

def coalesce(*vals):
    for v in vals:
        if v is not None:
            return v
    return None

#12.2.3 | resolve between cli and config

def resolve_config(cli):
    yml = load_yaml_config(cli.config)
    paths = yml.get("paths", {})
    params = yml.get("params", {})
    flags = yml.get("flags", {})
    meta = yml.get("resources", {})

    resolved_paths = {
        "bed_a": coalesce(cli.bed_a, paths.get("bed_a")),
        "bed_b": coalesce(cli.bed_b, paths.get("bed_b")),
        "fasta": coalesce(cli.fasta, paths.get("fasta")),
        "outdir": coalesce(cli.outdir, paths.get("outdir")),
        "audit_path": coalesce(cli.audit_path, paths.get("audit_path")),
    }

    resolved_params = {
        "stride": coalesce(cli.stride, params.get("stride", 1)),
        "neg_pad": coalesce(cli.neg_pad, params.get("neg_pad", 100)),
        "pos_mask_frac": coalesce(cli.pos_mask_frac, params.get("pos_mask_frac", 0.05)),
        "ratio": coalesce(cli.ratio, params.get("ratio", 1.0)),
        "max_per_chrom": coalesce(cli.max_per_chrom, params.get("max_per_chrom")),
        "random_state": coalesce(cli.random_state, params.get("random_state", 0)),
        "split_mode": params.get("split_mode", "chrom"),
        "split_train": params.get("split_train", 0.88),
        "split_val": params.get("split_val", 0.06),
        "split_test": params.get("split_test", 0.06),
        "bin_mb": params.get("bin_mb", 5),
        "pos_col": params.get("pos_col", "start"),
        "dedup_radius_bp": params.get("dedup_radius_bp", 0),
        "negs_per_pos": params.get("negs_per_pos", 1),

    }

    resolved_flags = {
        "gzip": True if cli.gzip else bool(flags.get("gzip", False)),
        "verbose": True if cli.verbose else bool(flags.get("verbose", False)),
        "quiet": True if cli.quiet else bool(flags.get("quiet", False)),
    }

    resolved_resources = {
        "h_vmem": meta.get("h_vmem"),
        "h_rt": meta.get("h_rt"),
        "omp_slots": meta.get("omp_slots"),
    }

    resolved = {
        "paths": resolved_paths,
        "params": resolved_params,
        "flags": resolved_flags,
        "resources": resolved_resources,
    }

    for k in ("bed_a", "bed_b", "fasta", "outdir"):
        if not resolved_paths.get(k):
            raise ValueError(f"missing req'd path: {k} (set in YAML or CLI)")

    return resolved

# 12.2.4 | Environment setup

def set_thread_env_from_slots():
    n = int(os.environ.get("OMP_NUM_THREADS") or os.environ.get("NSLOTS", 1))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))

# 12.2.5 | output run-specific config

def write_resolved_config(outdir, cfg):
    outdir_p = Path(outdir)
    outdir_p.mkdir(parents=True, exist_ok=True)
    with open(outdir_p / "config_resolved.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    run_info = outdir_p / "run_info.txt"
    try:
        with open(run_info, "a") as f:
            f.write("\n\n# RESOLVED CONFIG (JSON)\n")
            f.write(json.dumps(cfg, indent=2))
            f.write("\n")
    except Exception:
        pass

# 12.3 | seed all randoms

def seed_all(random_state: int):
    np.random.seed(random_state)
    random.seed(random_state)

# 12.4 main()

def main():
    args = parse_args()
    cfg = resolve_config(args)

    set_thread_env_from_slots()
    global RANDOM_STATE
    RANDOM_STATE = int(cfg["params"]["random_state"])

    seed_all(RANDOM_STATE)
    write_resolved_config(cfg["paths"]["outdir"], cfg)

    OUTDIR = cfg["paths"]["outdir"]
    BED_A = cfg["paths"]["bed_a"]
    BED_B = cfg["paths"]["bed_b"]
    FASTA = cfg["paths"]["fasta"]
    AUDIT_PATH = cfg["paths"]["audit_path"]

    SPLIT_MODE = cfg["params"].get("split_mode","chrom")
    TRAIN_P = float(cfg["params"].get("split_train", 0.88))
    VAL_P = float(cfg["params"].get("split_val", 0.06))
    TEST_P = float(cfg["params"].get("split_test", 0.06))
    BIN_MB = float(cfg["params"].get("bin_mb", 5))
    POS_COL = str(cfg["params"].get("pos_col", "start"))
    CHROM_COL = 'chrom'

    STRIDE = int(cfg["params"]["stride"])
    NEG_PAD = int(cfg["params"]["neg_pad"])
    POS_MASK_FRAC = float(cfg["params"]["pos_mask_frac"])
    RATIO = float(cfg["params"]["ratio"])
    MAX_PER_CHROM = cfg["params"]["max_per_chrom"]
    DEDUP_RADIUS = int(cfg["params"].get("dedup_radius_bp", 0))
    RANDOM_STATE = int(cfg["params"]["random_state"])
    NEGS_PER_POS = int(cfg["params"].get("negs_per_pos", 1))

    GZIP = bool(cfg["flags"]["gzip"])
    VERBOSE = bool(cfg["flags"]["verbose"])
    QUIET = bool(cfg["flags"]["quiet"])

    log(f'with parameters:\n max hits per chromosome: {MAX_PER_CHROM}\n hg19 sweep stride: {STRIDE}\n intended |pos|/|neg| ratio: {RATIO}\n exclusion zone around positives: {NEG_PAD} bp\n proportion of positives to build exclusion zone: {POS_MASK_FRAC}\n writing outputs to {OUTDIR}\n')

    policy = {"split_mode": SPLIT_MODE,"split_train": TRAIN_P, "split_val": VAL_P, "split_test": TEST_P, "bin_mb": BIN_MB, "pos_col": POS_COL, "random_state": RANDOM_STATE}
    _append_runinfo(OUTDIR, "\n## SPLIT POLICY\n" + json.dumps(policy, indent=2))

    section_pause('beginning pipeline')

    log('retrieving g1, g2, hg19')
    g1_raw = load_bed(BED_A)
    g2_raw = load_bed(BED_B)

    g1_types, g1_types_audit, g1_types_drop = _coerce_bed_types(g1_raw)
    g2_types, g2_types_audit, g2_types_drop = _coerce_bed_types(g2_raw)
    ok(f'coerced bed types; g1 dropped {g1_types_drop}, g2 dropped {g2_types_drop}')
    _append_runinfo(OUTDIR, f'coerce_bed_types: g1_drop={g1_types_drop}, g2_drop={g2_types_drop}')
    _save_audits(OUTDIR, GZIP, g1_bad_types=g1_types_audit, g2_bad_types=g2_types_audit)

    g1, g1_chr_audit, g1_chr_drop = filter_to_valid_chroms(g1_types, name="g1")
    g2, g2_chr_audit, g2_chr_drop = filter_to_valid_chroms(g2_types, name="g2")
    ok(f'filtered to valid chroms; g1 drop {g1_chr_drop}, g2 drop {g2_chr_drop}')
    _append_runinfo(OUTDIR, f'filter_to_valid_chroms: g1_drop={g1_chr_drop}, g2_drop={g2_chr_drop}')
    _save_audits(OUTDIR, GZIP, g1_noncanonical=g1_chr_audit, g2_noncanonical=g2_chr_audit)

    fa = load_fasta(FASTA)
    ok('got hg19 ok')
    log('all data in')

    log('getting genome summaries')
    summarize(g1)
    summarize(g2)

    section_pause('beginning frame corrections and pooling')

    g1_corrected, g1_offset_audit, _, g1_offset_rates, g1_offset = correct_frame_offset(g1, fa)
    if g1_offset != 0:
        ok('g1 frame corrected ok')
        save_csvs({'g1_raw': g1, 'g1_corrected': g1_corrected}, Path(OUTDIR), GZIP)
        _append_runinfo(OUTDIR, f'g1 had OBO error, applied offset of {g1_offset}')
        _append_runinfo(OUTDIR, 'g1 offset rate table:\n' + json.dumps(g1_offset_rates, indent=2))
        _save_audits(OUTDIR, GZIP, g1_frame_shift_audit=g1_offset_audit)
    else:
        ok('no correction to g1')

    g2_corrected, g2_offset_audit, _, g2_offset_rates, g2_offset = correct_frame_offset(g2, fa)
    if g2_offset != 0:
        ok('g2 frame corrected ok')
        save_csvs({'g2_raw': g2, 'g2_corrected': g2_corrected}, Path(OUTDIR), GZIP)
        _append_runinfo(OUTDIR, f'g2 had OBO error, applied offset of {g2_offset}')
        _append_runinfo(OUTDIR, 'g2 offset rate table:\n' + json.dumps(g2_offset_rates, indent=2))
        _save_audits(OUTDIR, GZIP, g2_frame_shift_audit=g2_offset_audit)
    else:
        ok('no correction to g2')

    validate_by_centers(g1_corrected, fa)
    validate_by_centers(g2_corrected, fa)

    g = pool(g1_corrected, g2_corrected)
    ok('g1, g2 pooled ok')

    g, g_dedup_audit, dedup_count = _deduplicate_by_coords(g, radius_bp=DEDUP_RADIUS)
    ok(f'deduplicated g ok; {dedup_count} duplicates dropped')
    _append_runinfo(OUTDIR, f'dedup_by_coords: radius={DEDUP_RADIUS}, dropped={dedup_count}')
    _save_audits(OUTDIR, GZIP, genome_deduplication_audit=g_dedup_audit)

    log('got full genome')
    section_pause('began master positives build')

    pos = feature_table_from_bed(g, fa)
    pos["source_id"] = "NHF1_CPD_10J_0h"
    
    ok('initial pos table built ok')

    pos, pos_bad_audit, pos_bad_count = _keep_only_good(pos)
    ok(f'bad pos rows dropped ok ({pos_bad_count})')
    _append_runinfo(OUTDIR, f'keep_only_good: dropped={pos_bad_count}')
    _save_audits(OUTDIR, GZIP, pos_bad=pos_bad_audit)

    pos = _add_class(pos, 1)
    ok('pos target label added ok')

    pos_for_mask = pos.sample(frac=min(max(POS_MASK_FRAC, 0.0), 1.0), random_state=RANDOM_STATE) if POS_MASK_FRAC < 1.0 else pos
    ok('pos masked ok')

    log('finished master pos build')
    section_pause('began master negatives build')


    log("building local negatives")
    NEGS_PER_POS = int(cfg["params"].get("negs_per_pos", 1))
    neg = build_local_negatives(pos_for_mask, fa, window=NEG_PAD, k=K, negs_per_pos=NEGS_PER_POS)

    #neg = build_local_negatives(pos_for_mask, fa, window=NEG_PAD, k=K)
    ok(f"built {len(neg):,} local negatives")

    neg, pn_overlaps, pn_overlap_count = remove_pos_neg_dupes(neg, pos)
    ok(f"removed {pn_overlap_count} pos/neg coord overlaps")
    _save_audits(OUTDIR, GZIP, local_neg_pos_overlaps=pn_overlaps)

    neg, paradox_audit, paradox_count = remove_paradox_negatives_by_seq_std(neg, pos)
    ok(f"removed {paradox_count} paradox negatives")
    _save_audits(OUTDIR, GZIP, local_neg_paradoxes=paradox_audit)

    neg = _add_class(neg, 0)
    log("finished master neg build (LOCAL NEGATIVES)")
    section_pause("enriching datasets")

    log(f"pos columns: {sorted(pos.columns)}")
    log(f"neg columns: {sorted(neg.columns)}")
    log(f"neg shape: {neg.shape}")

    pos_enriched = enrich(pos)
    neg_enriched = enrich(neg)

    pos_enriched, pos_dups_kmer_audit, pos_dups_kmer = _deduplicate_by_kmer(pos_enriched)
    neg_enriched, neg_dups_kmer_audit, neg_dups_kmer = _deduplicate_by_kmer(neg_enriched)

    pos_enriched, pos_dups_seq_audit, pos_dups_seq = dedup_by_seq_std(pos_enriched, who="pos")
    neg_enriched, neg_dups_seq_audit, neg_dups_seq = dedup_by_seq_std(neg_enriched, who="neg")

    neg_enriched, paradox_audit2, paradox_count2 = remove_paradox_negatives_by_seq_std(neg_enriched, pos_enriched)
    ok('paradox cleaned again')

    _save_audits(OUTDIR, GZIP,
                 pos_kmer_duplicates=pos_dups_kmer_audit,
                 neg_kmer_duplicates=neg_dups_kmer_audit,
                 pos_seq_std_duplicates=pos_dups_seq_audit,
                 neg_seq_std_duplicates=neg_dups_seq_audit,
                 paradox_negatives_by_seq_std=paradox_audit2)

    section_pause('writing audit table')

    if SPLIT_MODE == "bins":
        pos_for_audit = attach_assignment(pos_enriched, CHROM_COL, POS_COL, BIN_MB, TRAIN_P, VAL_P)
        neg_for_audit = attach_assignment(neg_enriched, CHROM_COL, POS_COL, BIN_MB, TRAIN_P, VAL_P)
    else:
        pos_for_audit = assign_to_set(pos_enriched, scheme=SPLIT_SCHEME)
        neg_for_audit = assign_to_set(neg_enriched, scheme=SPLIT_SCHEME)

    audit_master = build_audit_master(pos_for_audit, neg_for_audit)
    audit_fp = Path(AUDIT_PATH) if AUDIT_PATH else Path(OUTDIR) / f"audit_master.csv{'.gz' if GZIP else ''}"
    audit_master.to_csv(audit_fp, index=False, compression="gzip" if GZIP else None)
    log(f"wrote audit master to {audit_fp}")

    section_pause('T/V/T splitting')
    if SPLIT_MODE == "bins":
        pos_train, pos_validation, pos_test = grouped_split_df(pos_enriched, CHROM_COL, POS_COL, BIN_MB, TRAIN_P, VAL_P, RANDOM_STATE)
        neg_train, neg_validation, neg_test = grouped_split_df(neg_enriched, CHROM_COL, POS_COL, BIN_MB, TRAIN_P, VAL_P, RANDOM_STATE)
    else:
        pos_train, pos_validation, pos_test = split_train_val_test(pos_enriched)
        neg_train, neg_validation, neg_test = split_train_val_test(neg_enriched)

    pre_block = _split_counts_block("SPLIT COUNTS (pre-downsample)",
                                   {"train": (pos_train, neg_train),
                                    "validation": (pos_validation, neg_validation),
                                    "test": (pos_test, neg_test)})
    print(pre_block, end="")
    _append_runinfo(OUTDIR, pre_block)

    section_pause('downsampling')

    pos_train, neg_train = downsample_to_ratio(pos_train, neg_train, ratio_pos_to_neg=RATIO)
    pos_validation, neg_validation = downsample_to_ratio(pos_validation, neg_validation, ratio_pos_to_neg=RATIO)
    pos_test, neg_test = downsample_to_ratio(pos_test, neg_test, ratio_pos_to_neg=RATIO)

    post_block = _split_counts_block("SPLIT COUNTS (post-downsample)",
                                    {"train": (pos_train, neg_train),
                                     "validation": (pos_validation, neg_validation),
                                     "test": (pos_test, neg_test)})
    print(post_block, end="")
    _append_runinfo(OUTDIR, post_block)

    section_pause('building heuristic/agnostic outputs')

    yy_cols = [c for c in pos_train.columns if c.startswith('yy_')]
    heur_order = yy_cols + ["fiveprime_pyr", "threeprime_g", "gc_frac_10", "class"]

    heuristic_train = concat_and_shuffle(strip_to_heuristic_space(pos_train),
                                         strip_to_heuristic_space(neg_train),
                                         random_state=RANDOM_STATE,
                                         order=heur_order)

    heuristic_validation = concat_and_shuffle(strip_to_heuristic_space(pos_validation),
                                              strip_to_heuristic_space(neg_validation),
                                              random_state=RANDOM_STATE,
                                              order=heur_order)

    heuristic_test = concat_and_shuffle(strip_to_heuristic_space(pos_test),
                                        strip_to_heuristic_space(neg_test),
                                        random_state=RANDOM_STATE,
                                        order=heur_order)

    agnostic_train = concat_and_shuffle(strip_to_agnostic_space(pos_train),
                                        strip_to_agnostic_space(neg_train),
                                        random_state=RANDOM_STATE)

    agnostic_validation = concat_and_shuffle(strip_to_agnostic_space(pos_validation),
                                             strip_to_agnostic_space(neg_validation),
                                             random_state=RANDOM_STATE)

    agnostic_test = concat_and_shuffle(strip_to_agnostic_space(pos_test),
                                       strip_to_agnostic_space(neg_test),
                                       random_state=RANDOM_STATE)

    outdir = Path(OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)

    save_csvs({
        "heuristic_train": heuristic_train,
        "heuristic_validation": heuristic_validation,
        "heuristic_test": heuristic_test,
        "agnostic_train": agnostic_train,
        "agnostic_validation": agnostic_validation,
        "agnostic_test": agnostic_test,
    }, outdir, gzip=False)

    log("run complete. outputs written.")

    log(f"good write to {outdir}")
    ok("good run")

    log(f"run complete. outputs in {outdir}")
    log(f"to summarize outputs, run:\npython3 src/summarize_outputs.py --outdir {outdir}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[aborted]")

##### THIS IS THE .PY VERSION; THE NOTEBOOK MAIN() IS OMITTED #####