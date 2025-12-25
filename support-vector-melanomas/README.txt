# Support Vector Melanomas

## Overview

This repository contains an applied learning-theory investigation into the behavior of low-prior, feature-agnostic Support Vector Machine (SVM) models relative to heuristic logistic regression baselines on sequence-derived biological data.

The project is motivated by UV-induced DNA lesion detection, but is framed explicitly around questions of inductive bias, representation, and model geometry rather than domain-specific biological interpretation. Emphasis is placed on experimental control, data hygiene, and auditability, with the goal of understanding *why* particular modeling assumptions succeed or fail under realistic data constraints.

Rather than optimizing solely for predictive performance, the analysis compares linear and nonlinear SVM kernels and logistic baselines under controlled conditions, focusing on representational assumptions, kernel structure, and evaluation methodology. While the motivating data are biological, the methods and conclusions generalize to sequence classification problems in applied mathematics and machine learning.

---

## Key Questions

- How do low-prior, feature-agnostic SVMs compare to heuristic logistic baselines on sequence data?
- What role do kernel choice and representational assumptions play under limited and noisy data?
- How do data construction, deduplication, and negative example design affect evaluation outcomes?
- Which failure modes emerge under different inductive biases?

---

## Repository Structure

This repository follows a modular, reproducible layout designed to separate data construction, feature generation, model training, and evaluation. The structure prioritizes auditability and experimental clarity over convenience scripting.

support-vector-melanomas/
├── README.md
├── paper/
│   └── Support_Vector_Melanomas.pdf
├── pipeline/
│   ├── configs/
│   ├── src/
│   ├── cli_args_final_run_small.txt
│   ├── function_appendix.txt
│   └── README.md
├── modeling/
│   ├── notebooks/
│   └── plots/
├── evaluation/
│   ├── audits/
│   └── run_diagnostics/
└── figures/


This separation is intentional: it allows individual modeling decisions (e.g., kernel choice, feature representation, or negative construction) to be examined independently, reducing the risk of data leakage and making assumptions explicit.

---

## Data Availability

Raw genomic inputs (including hg19 reference genome files and BED lesion coordinates) are **not included** in this repository due to size and licensing constraints.

All data processing, filtering, deduplication, and splitting procedures are fully specified in the pipeline configuration files and scripts. Processed outputs, audit logs, and diagnostics are included to enable inspection of experimental assumptions and validation of reported results.

---

## Methods Summary

- Binary classification with strict train/validation/test separation
- Linear and nonlinear kernelized SVMs
- Logistic regression baselines with engineered features
- Explicit negative example construction
- Deduplication and leakage audits
- ROC-AUC–based evaluation and comparative analysis

---

## Scope and Generalization

Although the motivating application is biological sequence data, the modeling framework, pipeline structure, and evaluation strategy are domain-agnostic. The repository is intended to generalize to other sequence classification and representation-learning problems where inductive bias, model geometry, and data construction play a central role.

---

## Notes

This investigation was completed as a final project for an advanced machine learning course and reflects an emphasis on methodological rigor, reproducibility, and learning-theoretic reasoning rather than application-specific optimization.

Questions or comments are welcome.
