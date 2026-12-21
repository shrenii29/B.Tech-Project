# QEFS: Final Architecture and Project Plan

Quantum-Enhanced Feature Selection with Multimodal Deep Learning for Pneumonia Detection (MIMIC-CXR + MIMIC-IV)

Group 2621 | Guide: Dr. Varsha Mhaske | Team: Shreni Bandgar, Aarya Gaikwad, Tanvi Gaikwad | Version 1.0, 15 Dec 2026

## 1. Objective and research questions

Binary task: pneumonia vs no pneumonia, from one frontal chest X-ray plus pre-X-ray labs and demographics.

One pipeline, run twice. The only thing that differs between Run A (classical feature selection) and Run B (quantum feature selection) is how the tabular feature mask is produced. Data, splits, preprocessing, network, seeds, training and evaluation are identical.

- **RQ1 (formulation):** Does QUBO-based selection match classical selectors (mRMR, stability-selected L1)?
- **RQ2 (solver):** Does simulated QAOA find the same subsets as an exact solver on the same QUBO?
- **RQ3 (explanations):** Do the selected subsets differ in stability and explanation faithfulness?

**Expected outcome:** with a small tabular pool, all methods will perform within noise. We therefore test non-inferiority, not superiority. A well-supported null result is a valid result.

**Primary endpoint (fixed before any results):** AUPRC of the multimodal model at k = 12, QAOA mask (Q1) versus mRMR mask (C1), on pooled out-of-fold predictions. Q1 is non-inferior if the lower 95% CI bound of (Q1 minus C1) is above -0.02 (margin to be agreed with the guide).

**Claims we will not make:** quantum advantage, lower computational cost, real-hardware results (everything runs on a simulator), or improved clinical trust (no clinician evaluation).

## 2. Data and cohort

### 2.1 Sources

- MIMIC-CXR-JPG: images and `mimic-cxr-2.0.0-metadata.csv` (StudyDate, StudyTime, view position).
- MIMIC-IV hosp: `admissions`, `patients`, `diagnoses_icd`, `labevents`, `prescriptions`.
- CheXpert and NegBio labels are NOT used anywhere.

### 2.2 Label (from ICD codes only)

- **Positive (y = 1):** the admission has any pneumonia code.
  - ICD-9: 480 to 486, 487.0, 507.0
  - ICD-10: J12 to J18, J69.0
- **Negative (y = 0):** no pneumonia code on that admission. Negatives deliberately include heart failure, COPD, effusion and sepsis without pneumonia.
- **Late-onset fix:** MIMIC-IV has no present-on-admission flag, so a day-8 hospital-acquired pneumonia would look like a positive with a normal day-1 X-ray. Keep an ICD-positive admission only if an antibiotic order (curated drug list, `prescriptions.starttime`) starts within 72 hours of the X-ray. Antibiotics are used for cohort inclusion only and are never features.
- A sensitivity analysis repeats the main comparison without the antibiotic rule.

### 2.3 Cohort construction (in this order)

1. From the metadata, keep frontal views (AP/PA). Parse StudyDate + StudyTime into `t0`.
2. Link each CXR to an admission on `subject_id` with `t0` in \[admittime - 24h, admittime + 48h\].
3. **Index rule (label-independent):** per patient, take the earliest admission with an eligible CXR, and the earliest eligible CXR within it. The label is never used to pick the image.
4. Assign y by the ICD rule, then apply the antibiotic rule to positives.
5. Result: one row per patient (`subject_id`), so patient-level splitting is automatic.
6. Record a cohort-flow table with counts after every exclusion step, plus final positive and negative counts.

### 2.4 Tabular pool (about 24 features)

- Source: `labevents`, joined on `subject_id` + `charttime` (not `hadm_id`, because ED labs often lack one).
- Window: \[t0 - 48h, t0). Most recent value per variable, plus age and sex.
- Choose the pool clinically (infection, renal, metabolic, hematologic markers) before looking at labels.
- Keep it numeric. No one-hot encoding, no missingness indicators, to stay near n = 24.
- Coverage check: if the strict pre-X-ray window leaves most labs missing, widen the window end to t0 + 1h once, apply it to every row and document it.
- Per fold, drop features missing in more than 50% of fold-train.

## 3. Leak-proof split protocol

1. Cohort has one row per patient.
2. **Outer split:** stratified 80/20 on y into `dev` and `test`. Save IDs to `splits.json` and make it read-only. `test` is used once, at the very end.
3. **Inner CV:** 5-fold stratified on `dev`. Inside each fold-train, hold out 10% as `val` for early stopping.
4. **Preprocessing per fold:** fit winsorization limits, imputation values, scaler and MI quantile bins on fold-train only. Save the fitted parameters.
5. **QUBO matrices Q:** compute correlations, MI and CMI from preprocessed fold-train only.
6. **Feature selection** (classical or quantum) sees only fold-train data or Q. Never fold-val, `val` or `test`.
7. **Hyperparameters** (learning rate, dropout, weight decay) are tuned once on the full-feature model in CV, then frozen for every arm.
8. **Reporting:** primary statistics use pooled out-of-fold predictions. The holdout is confirmation only: average the 5 fold models on `test`, no refitting.
9. Write a SHA-256 manifest of splits, Q matrices, masks and cached embeddings.

**Automated leakage tests (run before any real result):**

- No `subject_id` overlap across splits.
- Max feature `charttime` is before `t0` (or within the documented window) for every row.
- Scaler, imputer and bins were fit on fold-train rows only.
- **Shuffled-label test:** permute y in fold-train and rerun everything including selection. Validation AUROC should be about 0.5.

## 4. Architecture

```text
MIMIC-CXR-JPG metadata + MIMIC-IV hosp
        | cohort.py (index CXR, ICD label, antibiotic rule, pre-X-ray labs)
        v
cohort.parquet (1 row per patient) -> splits.json (read-only)
        | per fold: fit clipping / imputation / scaling / bins on fold-train only
        v
Q matrices per fold (correlation, MI)          cached DenseNet maps (7x7x1024)
        |                                                  |
 RUN A: mRMR | stable-L1 | exact QUBO solver      RUN B: QAOA on the same Q
        +-----------> masks/{selector}/fold{i}_k{k}.json <-----------+
                                   |
             train_fusion.py --mask FILE (identical code, seeds, hyperparameters)
                                   |
                  evaluate.py + xai.py (identical for both runs)
```

**Mask contract:** each mask file holds selected feature indices and names, `k`, `n`, selector name, and metadata (QUBO energy, feasibility probability, runtime). Everything downstream reads only this file.

## 5. Image branch (frozen and cached)

- DenseNet-121 with ImageNet weights, or a CXR checkpoint only after verifying none of its training sets include MIMIC (several TorchXRayVision checkpoints do).
- Run once, cache the last-conv 7x7x1024 maps as float16. The backbone is never trained, so the mask is the only variable and compute stays small.
- No image augmentation (features are cached). State this in the report.

## 6. Feature selection arms

### 6.1 Classical (Run A)

- **C1, mRMR:** MI-based, greedy relevance minus mean redundancy. The conceptual twin of QUBO-MI.
- **C2, stability-selected L1 logistic regression:** rank features by selection frequency over about 100 subsamples, take the top k.
- **C3, exact QUBO solver:** enumerate all C(n,k) subsets of the same Q (C(24,12) is about 2.7M, trivial). Optionally also simulated annealing.

### 6.2 Quantum (Run B)

- **Q1, QAOA** on the same Q matrices, on the college simulator.

C3 versus Q1 isolates the solver effect. C1 and C2 versus Q1 give the formulation effect plus solver.

### 6.3 QUBO specification

- Objective: minimize x^T Q x + A (sum(x) - k)^2, with k in {8, 12, 17} (about 30%, 50%, 70% of n = 24).
- **Correlation QUBO:** use absolute Pearson |r|. Diagonal is minus alpha times relevance, off-diagonal is (1 - alpha) times redundancy, with alpha = 0.5. Normalize so max |Q| = 1. Signed r is an ablation only.
- **MI QUBO:** quantile-binned plug-in estimator with smoothing, bins fit on fold-train. CMI for off-diagonals.
- **SVC boosting QUBO:** only if time allows.
- **Penalty A:** sweep on a log grid and choose the smallest A whose exact ground state has Hamming weight exactly k (verifiable by enumeration).
- **Ising mapping:** x = (1 - z) / 2, constants dropped.

### 6.4 QAOA specification

- PennyLane `lightning.gpu`, exact expectation values (no shot noise), p in {1, 2, 3}.
- Gradient-based optimizer (adjoint differentiation with Adam or L-BFGS), linear-ramp initialization, at least 5 random restarts.
- **Select p and restarts by QUBO energy, never by downstream accuracy.**
- Final mask: the highest-probability bitstring with Hamming weight k. Post-select; do not repair silently. Log probability mass on feasible states.
- Log: approximation ratio, probability of the exact optimum, probability of feasibility, runtime.

## 7. Fusion model and training (identical for both runs)

- Tabular encoder: k to 256 (LayerNorm, dropout).
- Image projection: 1x1 conv, 1024 to 256 per patch.
- Cross-modal attention: the tabular vector queries the 49 patches. Gated fusion. Classifier head.
- **Fallback if time is tight:** gated fusion without cross-modal attention.
- BCE with `pos_weight`, AdamW, early stopping on `val` AUPRC, 3 seeds, modality dropout of about 15% so the network cannot ignore the tabular branch.

## 8. Evaluation and statistics

**Anchors:** image-only, tabular-only, full-feature fusion, and about 100 random-k masks per k (on the cheap tabular-only model) to show whether any selector beats chance.

**Second evaluation vehicle:** every mask also goes through a tabular-only logistic regression or gradient boosting model, where selection effects are most visible.

**Metrics:** AUPRC (primary), AUROC, sensitivity and specificity at a validation-chosen threshold, ECE, runtime, mask Jaccard and Kuncheva index across folds, and solver metrics (approximation ratio, P(optimum), P(feasible), mask overlap with C3).

**Statistics:**

- Average seeds per patient first, then use a patient-clustered paired bootstrap (about 2000 resamples) on pooled out-of-fold predictions.
- Primary endpoint tested for non-inferiority (Section 1). All other comparisons are exploratory with Holm correction.
- **Subgroup check:** AUROC on ICD-negatives carrying heart failure, COPD, effusion or sepsis codes. Also report how common these are among negatives.
- **Sensitivity analyses:** without the antibiotic rule, and signed-r QUBO.

## 9. Explainability

- **Tabular:** SHAP on the tabular-only model, permutation importance on the fusion model. Compare tracks at the same k, aggregated to clinical groups. Deletion and insertion curves, and across-fold rank stability.
- **Image:** Grad-CAM on the cached last-conv map, plus attention maps. No pneumonia boxes exist in MIMIC, so localization is qualitative. Run a model-randomization sanity check and 7x7 patch deletion.
- **Modality check:** zero out each modality at test time and report the AUROC drop, to validate the gate values.
- **Audit cohort:** about 20 test patients (TP, TN, FP, FN mix), fixed by seed before predictions are inspected. Radiology report text may be read for the audit only, never used as a feature or label.
- Clinical alignment needs a reference biomarker list from literature or a clinician.

## 10. The `qefs` library

```text
qefs/
  qubo/       correlation.py  mutual_info.py  boosting.py
  ising.py
  solvers/    exact.py  sa.py  qaoa_pennylane.py
  selector.py   (QEFSelector: fit, transform, get_support)
  tests/        brute-force agreement, QUBO-to-Ising energy equality, feasibility
```

One quantum backend only (PennyLane). Validate first on the OpenML datasets from Turati et al. (iris, breast-cancer, wine): QAOA must match brute force before touching MIMIC.

## 11. Three-week plan

Three parallel workstreams: **WS1** data and cohort, **WS2** `qefs` and quantum runs, **WS3** model, evaluation and XAI. Assign names in your first meeting.

### Week 1 (days 1 to 7)

- **WS1:** days 1 to 2 build the cohort and start downloading only the needed images. Day 3 tabular pool and coverage check. Day 4 splits, preprocessing and leakage tests. Day 5 cache DenseNet embeddings. Day 7 freeze the data and write the manifest.
- **WS2:** days 1 to 3 QUBO builders, Ising mapping, exact solver. Days 4 to 6 QAOA, validated against brute force on OpenML. Day 7 time one QAOA run at n = 24.
- **WS3:** days 1 to 4 write and test `train_fusion.py` and `evaluate.py`. Days 5 to 7 run image-only, tabular-only and full-feature anchors, plus the shuffled-label test.

### Week 2 (days 8 to 14)

- Days 8 to 9: classical masks (C1, C2, C3) for all folds and k.
- Days 8 to 12: QAOA masks (Q1) for all folds, k, p and restarts.
- Days 9 to 13: train the fusion model for every mask, 3 seeds, plus random-k anchors.
- Day 14: buffer and results table.

### Week 3 (days 15 to 21)

- Days 15 to 16: statistics and holdout confirmation.
- Days 16 to 18: XAI and the audit cohort.
- Days 18 to 20: report, figures, synopsis updates, `qefs` README.
- Day 21: reproduce results from the manifest and run final checks.

### Go / no-go gates

- **Day 3:** positive count adequate (aim for 1,000 or more). If not, relax windows or the antibiotic rule.
- **Day 7:** QAOA validated against brute force, and one n = 24 run timed. If too slow, shrink n to about 20 or cut p to 2.
- **Day 8:** data frozen. Nothing in `data/` changes after this.

## 12. Risks and fallbacks

| Risk | Fallback |
| :-- | :-- |
| Too few positives after cleaning | Relax index window or drop the antibiotic rule; report both |
| MIMIC linkage or download takes too long | Subsample negatives, keep all positives, state the altered prevalence |
| QAOA too slow at n = 24 | Reduce n to about 20 or p to at most 2, fewer restarts |
| Labs sparse in the pre-X-ray window | One-time widening to t0 + 1h, documented |
| All methods tie | Report as non-inferiority with solver-level metrics; this is the expected result |
| Image dominates, tabular adds nothing | Lean on tabular-only evaluation and modality dropout |
| Cross-modal attention unstable | Use gated fusion only |
| Simulator qubit or memory limit lower than expected | Lower n accordingly; confirm limit on Day 1 |

## 13. Deliverables

- `qefs` library with tests, README and the OpenML validation.
- Frozen cohort, splits and manifest, with the cohort-flow table.
- Benchmark: Run A versus Run B on the primary endpoint plus secondary metrics.
- Solver study: QAOA versus exact on QUBO energy, feasibility and mask overlap.
- XAI comparison and a 20-patient audit.
- Final report and updated synopsis.

## 14. Synopsis updates required

- Remove the clinical-text modality (ViT, BERT). Scope is image plus tabular.
- Remove quantum annealing, or label it as future work. Only gate-based QAOA on a simulator is used.
- Use PyTorch consistently (the synopsis says TensorFlow).
- Correct the hardware requirements (HPC and GPU, large storage for MIMIC-CXR-JPG).
- Fix the academic year and fill the Group ID.
- Rewrite the claims as research questions (no claim of lower complexity or higher accuracy).
- Complete the references: add Turati et al. 2022, MIMIC-CXR, MIMIC-IV, Farhi QAOA, Lucas QUBO to Ising, SHAP and Grad-CAM, and fix the placeholder entry.

## 15. Items to confirm now

1. Simulator maximum qubits and GPU memory (sets n).
2. Final tabular pool (about 24 features) and the antibiotic drug list.
3. Non-inferiority margin for the primary endpoint.
4. MIMIC data use agreement: confirm that Q matrices (aggregate statistics) may be used on any external platform, and that no patient data goes to external APIs.
5. Who owns each workstream.
