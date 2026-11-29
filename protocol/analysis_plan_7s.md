# Plan section 7s: check R30, refitted external transfer (post hoc)

Written on 28 November 2026 (local time, UTC+8). Every earlier result had been seen; R30 had not been computed. This plan
is not independently time-stamped: it has not been committed before the run.

## Question
Is the external discrimination of the fixed TCGA lung probes on CPTAC lung a property of the procedure (scaling plus
logistic regression on frozen embeddings), or of the single probe fitted on all 104 TCGA patients? Reviewers asked for
this because the published external CIs are conditional on that one fit.

## Data (saved files only; no image is read and no embedding is recomputed)
- Source: the 104 TCGA lung patients of the transfer analysis, labels as in results/08_transfer/real/transfer_scores.csv.gz.
  Embeddings come from results/05_image_check/cache/embeddings: full image (`original`) and background only.
- Targets:
  - CPTAC lung (73 patients), embeddings from results/08_transfer/cache/embeddings;
  - NSCLC Radiogenomics (199 patients), embeddings from results/07_screen_validation/cache/embeddings.
- The native-geometry embeddings of NSCLC-Radiomics and Lung-PET-CT-Dx are not stored locally, so these two cohorts are
  not included.
- Probes: CT-FM and Merlin, each on the full image and on the background only (four probes).

## Method
For b = 1, ..., 1000 (random generator seeded with [2026, b]):
1. Draw a class-stratified bootstrap sample of the 104 TCGA patients.
2. Refit the probe on it, with the paper's settings: StandardScaler, then LogisticRegression(C = 1, class_weight = balanced,
   max_iter = 5000).
3. Score every target patient with the log-odds, as in notebook 08.
4. Record the **refit-only AUC**: the AUC on the full target.
5. Draw an independent class-stratified bootstrap sample of the target patients and record the **joint AUC**.

## Reported
- For each probe and target: the refit-only median and 2.5th–97.5th percentiles, the share of refits with a
  refit-only AUC above 0.50, and the joint 95% interval (2.5th–97.5th percentiles of the joint AUC).
- For reference: the probe refitted once on all 104 patients with the stored embeddings, set beside the published
  value. The published values come from the Colab run, which reproduced exactly (results/09_transfer_posthoc/real/
  reproduction_check.csv).

## Reading, fixed before the run
- A probe's CPTAC discrimination is called **robust to refitting** if the 2.5th percentile of its joint interval exceeds
  0.50, and **not robust** otherwise.
- If the Merlin background-only probe is not robust, the Abstract and the Conclusions will say so.
- Each refit trains on about 63% unique patients, so the intervals are pessimistic, as in R8.

## Outputs
results/17_refit_transfer/r30_refit_transfer.csv (summary), r30_replicates.csv.gz, run_record.json (versions, SHA-256
of this plan and of the script, start and end times in UTC).
