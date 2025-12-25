*DS340 Final Project: UV dataset builder*

Course: DS340 Fall '25
Project: Does a feature-agnostic SVM outperform a heuristic logistic baseline at predicting DNA damage?


This Python pipeline builds train, test, and validation datasets for modeling UV-induced DNA damage, designed to work with NHF1 CPD .bed files and the hg19 reference genome hg19.fa. 

It standardizes 10-mer sequences, filters and deduplicates reads, constructs positive and negative examples for binary classification, enriches the data with engineered heuristic biochemical features, and outputs heuristic and agnostic datasets ready for use in models.

The full pipeline process is deterministically seeded, YAML or CLI-configurable, and designed for BU SCC, but works with any HPC

Required files:
NHF1_CPD_10J_0h_A.sampled.bed  OR  NHF1_CPD_10J_0h_A.bed
NHF1_CPD_10J_0h_B.sampled.bed  OR  NHF1_CPD_10J_0h_B.bed
hg19.fa
hg19.fa.fai (in same folder as hg19)

All paths are configurable: 
-through command line arguments
-through a YAML configuration file (better for SCC)

Two specific YAML configs are included under Root/configs/:
-config_small.yaml | for a small test run on subsamples of NHF1
-config_full.yaml | for the whole-NHF1 run


YAML structure: (* denotes a CLI argument --<param>)
 paths:
  -bed_a*
  -bed_b*
  -fasta*
  -outdir*
 params:
  -split_mode	# 'bins' or 'chrom', bins uses hashed genome bins
  -split_train
  -split_val
  -split_test
  -bin_mb	# bin size in megabases
  -pos_col	# positional col for hashing
  -stride*
  -neg_pad*
  -pos_mask_frac*
  -ratio*
  -max_per_chrom*
  -random_state
  -dedup_radius_bp
 flags:
  -gzip*
  -verbose
  -quiet

The script writes multiple CSVs under the --outdir:

-heuristic_train.csv
-heuristic_validation.csv
-heuristic_test.csv
-agnostic_train.csv
-agnostic_validation.csv
-agnostic_test.csv
-audit_master.csv.gz

Each file includes positive and negative examples in an approximately 1:1 ratio, with a T/V/T split of 0.92/0.04/0.04

Core steps:
1) Input loading: .bed files are parsed, validated, and appraised, then coerced into standardized format
2) QC: genomes are checked for off-by-one frame errors and invalid coordinates
3) Pooling and deduplicating: NHF1 A and B are merged and deduplicated
4) + data build: 10-mers extracted, standardized
5) - data build: hg19 swept for non-overlapping YY-centered dimers
6) Negative exclusion filter: removes negatives with +/- --neg_pad bp of a positive
7) Feature enrichment: YY subtype one-hots and biochemical feature heuristics are added
8) Audit creation: builds and outputs a maximally informational table of data
9) Splitting to T/V/T:
  9a) chromosome mode: traditional chromosome-based split
  9b) hash-based binning
10) Downsampling: trims +/- sets to a desired ratio
11) Feature space stripping: creates a heuristic (only enriched cols) and agnostic (only standardized sequence) version of the datasets
12) Output writing: all processed data saved as .csv

Command line arguments:
Argument | Description | Default
--bed_a | path to NHF1 A | Data/NHF1_CPD_10J_0h_A.sampled.bed
--bed_b | path to NHF1 B | Data/NHF1_CPD_10J_0h_B.sampled.bed
--fasta | path to hg19 FASTA | Data/hg19.fa
--outdir | output directory | outputs/
--stride | step size for hg19 sweep | 1
--neg_pad | exclusion zone around positives | 100
--pos_mask_frac | fraction of positives used for exclusion mask | 0.05
--max_per_chrom | cap on negatives per chromosome | None
--ratio | desired +/- ratio after downsampling | 1.0
--gzip | write compressed .csv.gz outputs | False

Example direct CLI run:
python3 src/pipeline_scc_final.py \
  --bed_a Data/NHF1_CPD_10J_0h_A.sampled.bed \
  --bed_b Data/NHF1_CPD_10J_0h_B.sampled.bed \
  --fasta Data/hg19.fa \
  --stride 50 \
  --neg_pad 100 \
  --pos_mask_frac 0.05 \
  --ratio 1.0 \
  --max_per_chrom 200000 \
  --outdir <output name>

Example run from YAML configs:
python3 src/pipeline_scc_final.py --config configs/config_small.yaml 2>&1 | tee outputs_final_small/run.log

Output verification:
After successful run confirmation, summarize:
python3 src/summarize_outputs.py --outdir <outdir name>

Dependencies:
-Python 3.10 or greater
-NumPy, pandas, pyfaidx, argparse, PyYAML
-venv install:
pip install numpy pandas pyfaidx pyyaml

Notes:
Random processes are deterministically seeded
Negative exclusion filter ensures negatives not in proximity w/positives
Runtime, memory heavily dependent on --stride and --max_per_chrom
Timestamped progress lines are saved to <outdir>/run.log iff:
-Save your command-line parameter arguments under CMD without running
-Do: echo "$CMD" >> "$OUTDIR/run_info.txt"
-Do: eval $CMD 2>&1 | tee "$OUTDIR/run.log"
Resolved configuration is auto-saved to <outdir>/config_resolved.yaml and appended to run_info.txt
Instead of assigning chromosomes to fixed splits, this mode divides each chromosome into fixed-size genomic bins (e.g., 5 Mb) and deterministically hashes each bin key (e.g., "chr3:42") into a 0–1 value via MD5.
Bins are assigned to train, validation, or test partitions based on these hashes, ensuring random yet reproducible genome-wide distribution and preventing spatial bias in model training.
