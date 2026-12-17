# Defence outline (about 10 minutes, 9 slides)

Each slide has its talking points and the file to open live. The figures are in `reports/figures/`.

---

## 1. Task
- **Question:** will a credit-card client default on the October 2005 payment?
- **Data:** Kaggle *Default of Credit Card Clients* (CC0, UCI #350): 30,000 clients, 23 features, 22 % default.
- **User:** a credit-risk team that ranks clients for review and needs probabilities for expected loss.
- **Metric:** ROC-AUC, which ranks clients without a threshold and ignores the base rate. Brier score checks calibration.
- *Open:* `PROJECT.md` → Prediction task.

## 2. Data issues
- No missing values. Undocumented codes are merged: EDUCATION 0/5/6 → 4, MARRIAGE 0 → 3, and PAY −2/0 kept as ordinal.
- Money amounts are heavy-tailed and some bills are negative. A signed-log transform is used for the linear model only.
- The 22 % imbalance makes accuracy useless: predicting "never default" gives 0.78.
- *Figure:* `eda_signal.png` shows the default rate jumping from 14 % at PAY_0 ≤ 0 to 69 % at PAY_0 = 2 (development data).

## 3. Split and leakage
- The data are a cross-section: all clients share one time window and there is one row per client, so time or group splits do not apply. Default rate by ID decile is 0.19–0.26 with no trend.
- 20 % stratified **test holdout** (6,000), touched once. **5-fold stratified CV** on 24,000.
- Everything fitted (scalers, encoders, resamplers) sits inside the pipeline, so it is fitted on the training fold only. The threshold is chosen on out-of-fold predictions. Unit tests guard the split.
- *Open:* `src/credit_ml.py` → `make_pipeline`, `holdout_split`, `cv_folds`.

## 4. Baselines vs. models (same folds)
| model | CV AUC (mean ± sd) |
|---|---|
| dummy prior | 0.500 |
| rule: PAY_0 lookup | 0.711 ± 0.006 |
| logistic regression | 0.765 ± 0.008 |
| random forest | **0.787 ± 0.005** |
| LightGBM | 0.786 ± 0.006 |
- Trees beat linear in every fold because the risk effects are non-linear.
- *Figure:* `cv_auc_per_fold.png`.

## 5. One modelling choice, everything else fixed
- LightGBM `num_leaves` 4 / 15 / 63 / 255 gives AUC 0.785 / 0.786 / 0.779 / 0.770. Deeper trees are worse in 5/5 folds (overfitting).
- The logistic-regression penalty is irrelevant until very strong shrinkage: with 19k rows the data dominate the prior.
- **Trade-off:** more capacity does not help, because the signal is a few strong main effects.
- *Figure:* `cv_settings_sweep.png`.

## 6. Final result (held-out test, scored once)
- The **random forest**, chosen by CV AUC and then Brier, scores test **AUC 0.776 [0.762, 0.792]**, Brier 0.135, intercept −0.01 and slope 0.97 (well calibrated).
- That is 0.010 below CV but inside the CI. LightGBM scores 0.781 on test, but we do **not** re-select on test.
- *Figure:* `test_roc_calibration.png`.

## 7. Error analysis and limitation
- **Failure case:** defaulters who were *not late* in September make up 50 % of all defaulters. The model misses 82 % of them, and within that group AUC is only 0.68. Their features look like good payers'.
- The miss rate grows with credit limit (FNR 0.32 in Q1 vs 0.58 in Q4), but ranking does not get worse (AUC 0.750 vs 0.785). Sex shows no meaningful gap (AUC 0.771 vs 0.779).
- **Limitation:** the missing signal is in the data, not the model. The data cover one bank in 2005, so transfer to another period is untested.
- *Figure:* `test_group_errors.png`.

## 8. Paper (A level): van den Goorbergh et al., JAMIA 2022
- **Question:** do RUS, ROS or SMOTE help logistic-regression risk models?
- **Finding:** they do not improve AUROC, and they cause strong risk overestimation.
- **Our replication:** in-fold RUS, ROS and SMOTENC on the same CV folds, for LR and for the RF.
  - AUC moves by only −0.005 to +0.003. Intercept goes from 0 to −1.00…−1.30, and mean predicted risk rises from 0.22 to 0.38–0.44. Brier is +0.03…+0.06.
  - Matching the RUS sensitivity (0.635) by lowering the uncorrected LR's threshold gives the same specificity (0.775), so the gain is just a threshold shift.
- **Robustness (N = 2,500):** the harm persists, LR slopes fall to 0.84–0.88 (RF slopes 0.98–1.11), and the RF's RUS AUC cost grows (−0.003 → −0.005).
- **Differs:** LR gains +0.002–0.003 from RUS/ROS (model misspecification); the RF shifts less and its slopes stay near or above 1. SMOTE without feature scaling costs 0.017 AUC (with scaling, 0.004).
- *Figure:* `paper_auc_vs_calibration.png`. *Open:* `notebooks/04_paper_imbalance.ipynb`.

## 9. Reproduce live
```bash
source .venv/bin/activate
python scripts/download_data.py      # SHA-256 verified
python -m pytest -q tests            # 9 tests
bash scripts/run_all.sh              # all notebooks, about 5 min
```
- Seeds: `SEED = 42` (split, folds, models, samplers, bootstrap).
- Likely questions: why AUC and not accuracy; why not a time split; why not SMOTE; why not switch to LightGBM after the test; why is the rule baseline a lookup table.
