# Project report

## Submission details

- Project title: **Who will miss the next payment? Credit-card default risk, and whether class-imbalance corrections help**
- Target level (A, B, or D): **A**
- Kaggle competition or dataset URL: <https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset>
- Repository URL: <https://github.com/R1nlary/itb-3004-kaggle-final-project>

Follow the submission steps in [README.md](README.md).

## Prediction task and data

- **Question.** From a client's credit limit, demographics and the last six months (April–September 2005) of bills, payments and repayment status, predict whether the client **defaults on the next payment in October 2005**. This is binary classification.
- **Target.** `default.payment.next.month` (renamed to `default`): 1 = default, 0 = no default. 22.1 % of clients defaulted.
- **Unit of observation.** One credit-card client of a Taiwanese bank. There are 30,000 clients and 23 features after dropping `ID`.
- **Intended use.** A credit-risk team ranks the client base by risk, for example to choose accounts for review or limit changes, and uses the probabilities in expected-loss estimates. This is why both ranking quality and calibration matter.
- **Source and terms.** Kaggle dataset `uciml/default-of-credit-card-clients-dataset`, licence **CC0: Public Domain**. It re-hosts UCI Machine Learning Repository dataset #350 (I.-C. Yeh and C.-H. Lien, 2009, *Expert Systems with Applications* 36(2), 2473–2480). CC0 allows reuse and redistribution. The CSV is still not committed: `/data/` is git-ignored, and everyone downloads the same file.
- **How to get the data.** Run `python scripts/download_data.py`. It uses the Kaggle CLI if it is configured, otherwise Kaggle's public download URL, and it checks the SHA-256 of `UCI_Credit_Card.csv`. You can also download the CSV manually from the Kaggle page into `data/`.

## Data preparation and split

Details and plots are in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

- **Missing values.** None.
- **Duplicates.** 70 rows (35 pairs) have identical features and target but different `ID`s. They are mostly inactive accounts with zero bills, so they are plausible as distinct real clients and are kept (0.2 % of rows).
- **Undocumented codes.** `EDUCATION` 0/5/6 are merged into 4 ("others"), and `MARRIAGE` 0 into 3 ("others"). `PAY_*` uses the undocumented codes −2 and 0 (no credit use, revolving credit). The scale is ordinal, so these columns stay numeric, and we add `n_delays` and `max_delay`. All of these are fixed, row-wise recodings with no fitted statistics.
- **Outliers and skew.** Bill and payment amounts are heavy-tailed, and 590 clients have negative bills (credit balance). No rows are removed. The linear model uses a signed-log transform plus standardisation, and the trees use raw values. The exception is the SMOTE arm of the A-level experiment, where features are scaled for the neighbour search; this does not change trees.
- **Class imbalance.** 22 % positives. We do not use accuracy. Whether to *correct* the imbalance is tested experimentally in the A-level part (it should not be corrected).
- **Split.** Each client is observed over the same calendar window, so the rows are a cross-section, not a time series. There is one row per client and no group identifier. We checked the default rate across `ID`-order deciles: it ranges 0.19–0.26 with no trend. The file is not perfectly shuffled (chi-square p < 0.001), but we never split by position. This is why a **stratified random split** fits the use case of scoring today's client base:
  - **test holdout:** 6,000 clients (20 %, stratified, `random_state=42`), used **once** in [notebook 03](notebooks/03_final_evaluation.ipynb);
  - **development:** 24,000 clients, with **5-fold stratified CV** (`random_state=42`). Every model and experiment shares the same folds.
- **Leakage guards.**
  1. All fitted preprocessing (scaler, one-hot encoder, signed-log scaler) and every resampler sit inside an `imblearn`/`sklearn` `Pipeline`, so they are fitted on the training fold only.
  2. Feature engineering is row-wise and stateless.
  3. The target month (October) comes after the last feature month (September).
  4. The decision threshold is chosen on out-of-fold predictions, not on the test set.
  5. The credit-limit quartile edges for the group analysis come from development data.
  6. Target-related EDA (default rate by `PAY_0` and by credit limit) is computed on the development part only. The `ID`-decile check uses all rows, because it is what decided the split design, and no statistic from it is used by any model.
  7. [tests/test_credit_ml.py](tests/test_credit_ml.py) checks:
     - the holdout is disjoint by client `ID`, stratified, and identical to `holdout_split`;
     - the target and `ID` are not features;
     - with a spy estimator, an undersampler balances only the rows the model is fitted on and leaves prediction rows untouched;
     - the rule baseline learns its rates from training rows only.

## Metric, baseline, and experiments

Code and full tables are in [notebooks/02_models.ipynb](notebooks/02_models.ipynb), and the CSVs are in [reports/results/](reports/results/).

- **Metric.** The primary metric is **ROC-AUC (higher is better)**. The use case is ranking clients by risk, AUC is threshold-free, and it does not depend on the 22 % base rate. The secondary metrics are **Brier score (lower is better)**, because a bank needs trustworthy probabilities, and **PR-AUC**, for performance on the minority class. The A-level part adds the calibration intercept and slope.
- **Baselines.** `dummy_prior` predicts the training-fold default rate (AUC 0.5). `rule_PAY_0` is a one-feature lookup baseline: the training-fold default rate for each latest repayment status `PAY_0`.
- **Model families** (all fitted per training fold): L2 **logistic regression** (linear), **random forest** (bagged trees) and **LightGBM** (boosted trees).

**ROC-AUC per validation fold** (same 5 folds for every model):

| model | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | mean | sd | range | mean Brier |
|---|---|---|---|---|---|---|---|---|---|
| dummy_prior | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 | 0.000 | 0.172 |
| rule_PAY_0 | 0.709 | 0.712 | 0.702 | 0.720 | 0.712 | 0.711 | 0.006 | 0.018 | 0.141 |
| logreg (alpha=1) | 0.772 | 0.768 | 0.756 | 0.756 | 0.771 | 0.765 | 0.008 | 0.017 | 0.140 |
| random_forest | 0.786 | 0.789 | 0.778 | 0.791 | 0.789 | **0.787** | 0.005 | 0.013 | 0.133 |
| lightgbm (15 leaves) | 0.786 | 0.787 | 0.776 | 0.791 | 0.789 | 0.786 | 0.006 | 0.016 | 0.134 |

All three trained families beat both baselines in every fold. Logistic regression's AUC barely moves with the penalty (see below): the CV-best `alpha` = 100 gives 0.7653, compared with 0.7645 for `alpha` = 1. The held-out LR in the next section uses `alpha` = 100.

**Consequential setting, others fixed.**
- *LightGBM `num_leaves` ∈ {4, 15, 63, 255}:* mean AUC 0.785 / 0.786 / 0.779 / 0.770. Moving from 15 to 63 or 255 leaves lowers AUC in **5/5 folds** (−0.007 and −0.016) and worsens the Brier score, a clear sign of overfitting. 4 and 15 leaves are tied.
- *Logistic regression `alpha` (= 1/C) ∈ {10⁴, 10³, 100, 10, 1, 0.01}:* mean AUC 0.757 / 0.764 / 0.765 / 0.765 / 0.765 / 0.765. The penalty only matters at very strong shrinkage. With about 19k rows the mild-to-moderate L2 prior is irrelevant, which is a useful negative result.

**Variation.** Fold-to-fold sd is 0.005–0.008 AUC (range 0.013–0.017). That is larger than the gap between the two tree ensembles, so only differences that repeat in every fold are treated as real.

**Selection rule**, fixed before looking at the test set: take the highest mean CV AUC, and among candidates within one fold sd of the best, prefer the lowest mean Brier. The rule selects the **random forest** (400 trees, `min_samples_leaf=20`): AUC 0.787 ± 0.005, Brier 0.133. LightGBM with 15 or 4 leaves was within one sd, and the selection rule's Brier tie-break picked the forest. The review threshold was chosen to maximise F1 on out-of-fold predictions, giving 0.296.

## Final result and limitations

Code is in [notebooks/03_final_evaluation.ipynb](notebooks/03_final_evaluation.ipynb). Figures: [ROC and calibration](reports/figures/test_roc_calibration.png), [group errors](reports/figures/test_group_errors.png), [permutation importance](reports/figures/test_permutation_importance.png). The importance is computed per raw input: it includes features derived from that input and is shared across correlated monthly lags.

**Held-out test** (6,000 clients, model refitted on all 24,000 development clients, scored once):

| model | ROC-AUC [95 % bootstrap CI] | PR-AUC | Brier | cal. intercept | cal. slope |
|---|---|---|---|---|---|
| dummy_prior | 0.500 | 0.221 | 0.172 | 0.00 | – |
| rule_PAY_0 | 0.701 [0.684, 0.719] | 0.445 | 0.143 | 0.01 | 0.96 |
| logreg (alpha=100, CV-best) | 0.750 [0.734, 0.767] | 0.505 | 0.142 | 0.00 | 0.95 |
| lightgbm (15 leaves) | 0.781 [0.766, 0.796] | 0.562 | 0.135 | 0.00 | 0.95 |
| **random_forest (selected)** | **0.776 [0.762, 0.792]** | **0.554** | **0.135** | **−0.01** | **0.97** |

- The selected model's test AUC is 0.010 below its CV mean. The CV mean is still inside the test CI, so this is consistent with noise plus slight best-of-several optimism.
- LightGBM is marginally higher on the test set, with an overlapping CI. We do **not** re-select after seeing the test set, because that would make the test a second validation set.
- At the OOF threshold of 0.296, the model flags 23 % of clients, with recall 0.555 and precision 0.523. At 0.5 it has recall 0.360 and precision 0.654.

**Error comparison across groups** (test set, threshold 0.296; FNR is the share of defaulters missed):

| group | n | defaults | AUC | Brier | FNR |
|---|---|---|---|---|---|
| not late in Sept. (`PAY_0` ≤ 0) | 4,676 | 667 | 0.679 | 0.115 | **0.823** |
| late in Sept. (`PAY_0` ≥ 1) | 1,324 | 660 | 0.741 | 0.207 | 0.064 |
| credit limit Q1 (lowest) | 1,530 | 463 | 0.750 | 0.171 | 0.320 |
| credit limit Q4 (highest) | 1,458 | 248 | 0.785 | 0.111 | 0.585 |
| female | 3,598 | 766 | 0.779 | 0.130 | 0.449 |
| male | 2,402 | 561 | 0.771 | 0.143 | 0.440 |

All 12 groups (including credit-limit Q2–Q3 and four age bands) are in [reports/results/test_group_errors.csv](reports/results/test_group_errors.csv).

**What the comparison reveals.**
- Errors are driven by repayment history, not by demographics. The model catches almost every currently-late defaulter but **misses 82 % of defaulters who were not late in September**. Within that group the ranking AUC is only 0.68.
- About half (50 %) of all test defaulters belong to this "clean history" group.
- The miss rate at the fixed threshold grows with credit limit (FNR 0.32 in Q1 vs 0.58 in Q4), because high-limit clients receive lower scores. Ranking within the group does not get worse (AUC 0.750 in Q1 vs 0.785 in Q4), and Brier falls. A single threshold suits low-limit clients better than high-limit ones.
- Male and female clients have similar AUC (0.771 vs 0.779) and FNR (0.44 vs 0.45). The slightly higher male Brier score follows their higher base rate.

**Failure case / limitation.**
- The missed defaulters have median features almost identical to non-defaulters (no delays, similar limits and payments, predicted risk ≈ 0.15). Six months of billing aggregates do not contain the signal for a sudden default. Better recall there needs new information, such as income or other debts, not a bigger model.
- The data come from one bank in 2005, in the run-up to Taiwan's card-debt crisis. Performance on a later period or another market is untested, because there is no time-ordered data to test it on.

No Kaggle leaderboard applies (this is a dataset, not a competition).

## Reproduction steps

1. **Environment.** Python 3.12. Using [uv](https://docs.astral.sh/uv/):
   ```bash
   uv venv -p 3.12 .venv && source .venv/bin/activate
   uv pip install -r requirements.txt
   ```
   You can also use `python -m venv .venv && pip install -r requirements.txt`. Exact versions are pinned in [requirements.txt](requirements.txt).
2. **Data.** `python scripts/download_data.py` puts `data/UCI_Credit_Card.csv` in place and verifies its SHA-256.
3. **Run everything.** `bash scripts/run_all.sh` downloads the data, runs `pytest`, and executes the notebooks in order:
   1. [01_eda](notebooks/01_eda.ipynb) – EDA and split design
   2. [02_models](notebooks/02_models.ipynb) – baselines, model families, setting sweeps and selection; writes `reports/results/selected_model.json`
   3. [03_final_evaluation](notebooks/03_final_evaluation.ipynb) – one-time test evaluation and error analysis
   4. [04_paper_imbalance](notebooks/04_paper_imbalance.ipynb) – A-level replication and robustness check

   Notebook 03 reads the decision written by 02, so keep this order. The full run takes about 5 minutes on a laptop.
4. **Seeds.** `SEED = 42` in [src/credit_ml.py](src/credit_ml.py) drives the holdout split, the CV folds, all models and samplers, and the bootstrap. Each training fold in the reduced-data check is subsampled with seed `42 + fold`. Re-running gives identical numbers on the same package versions.

## Sources and assistance

- **Data.** Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Data via UCI #350 and the Kaggle mirror above (CC0).
- **Paper (A level).** Van den Goorbergh et al. (2022), see below.
- **Libraries.** scikit-learn, LightGBM, imbalanced-learn (RUS, ROS, SMOTENC), pandas, NumPy, SciPy, matplotlib, Jupyter, jupytext, pytest.
- **Calibration intercept and slope** follow the definitions used in the paper (logistic recalibration with `logit(p)` as offset or covariate). The implementation in `src/credit_ml.py` is our own and is unit-tested on simulated data.
- **No Kaggle notebooks or external code were copied.** The interpretation of the undocumented `PAY_*` codes (−2, 0) follows the common reading in the dataset's Kaggle discussion.
- **AI assistance.** An AI coding assistant (Claude, Anthropic) was used to help write and debug the code, design the experiments and draft this report. All results were produced by running the code in this repository, and I checked and can explain every modelling decision. An earlier dataset choice (UCI Bank Marketing) was dropped after a time-based split showed near-chance AUC caused by strong temporal drift. It is mentioned here for transparency and is not part of the results.

## Defence materials

- Deck / demo outline: [defence/outline.md](defence/outline.md)
- Key figures: [reports/figures/](reports/figures/)

## Related machine learning paper (A level)

**Citation.** van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: illustration and simulation using logistic regression. *Journal of the American Medical Informatics Association*, 29(9), 1525–1534. <https://doi.org/10.1093/jamia/ocac093> (preprint: <https://arxiv.org/abs/2202.09101>)

- **Research question.** Do random undersampling, random oversampling and SMOTE improve logistic-regression risk models in discrimination, calibration and classification?
- **Method.**
  - A simulation with event fractions of 1 %, 10 % and 30 %, N = 2,500 or 5,000, and 3–24 predictors.
  - A clinical case study (ovarian tumours, 20 % malignant).
  - Standard and ridge logistic regression, evaluated by AUROC, calibration intercept and slope, and sensitivity/specificity.
- **Key finding.** No correction improved AUROC. All corrections strongly overestimated risk: intercepts were about −0.7 or lower at a 30 % event fraction, and much lower at rarer events. Their gain in sensitivity equals what a lower threshold gives the uncorrected model.
- **Limitation.** Only logistic regression was studied, so we test whether the finding carries over to a random forest.

**Idea implemented.** The paper's three corrections (RUS, ROS, and SMOTE as `SMOTENC` so categorical codes are not interpolated) are applied **inside each training fold** through an `imblearn` pipeline. They are compared with no correction on the **same 5 CV folds and metrics**, for logistic regression (as in the paper) and for our selected random forest. Code: [notebooks/04_paper_imbalance.ipynb](notebooks/04_paper_imbalance.ipynb). In [src/credit_ml.py](src/credit_ml.py), RUS and ROS go through `make_pipeline(..., sampler=...)` and SMOTENC through `smote_model`, which scales features before the sampler.

**Hypothesis (stated before running).** Corrections will not raise AUC by more than 0.005. They will push the calibration intercept to about −0.7 to −2.1 (our 22 % event rate lies between the paper's 10 % and 30 % scenarios). They will worsen the Brier score, and they will raise sensitivity at 0.5 only as a threshold effect. With less training data the calibration harm will persist and the AUC cost of RUS will grow.

**Comparison 1: with vs without the idea** (full data, N ≈ 19,200 per training fold; means over 5 folds):

| model · correction | AUC | ΔAUC vs none (folds improved) | Brier | cal. intercept | cal. slope | mean pred. | sens@0.5 | spec@0.5 |
|---|---|---|---|---|---|---|---|---|
| LR · none | 0.765 | – | 0.140 | 0.00 | 0.99 | 0.22 | 0.31 | 0.95 |
| LR · RUS | 0.766 | +0.002 (5/5) | 0.190 | −1.27 | 0.95 | 0.44 | 0.64 | 0.77 |
| LR · ROS | 0.767 | +0.003 (5/5) | 0.189 | −1.26 | 0.96 | 0.44 | 0.64 | 0.78 |
| LR · SMOTE(NC) | 0.761 | −0.004 (2/5) | 0.190 | −1.25 | 0.92 | 0.43 | 0.63 | 0.78 |
| RF · none | 0.787 | – | 0.133 | −0.01 | 1.02 | 0.22 | 0.37 | 0.95 |
| RF · RUS | 0.784 | −0.003 (0/5) | 0.184 | −1.25 | 1.03 | 0.43 | 0.65 | 0.78 |
| RF · ROS | 0.784 | −0.003 (0/5) | 0.166 | −1.03 | 0.98 | 0.39 | 0.60 | 0.83 |
| RF · SMOTE(NC) | 0.783 | −0.004 (0/5) | 0.164 | −1.00 | 1.00 | 0.38 | 0.59 | 0.83 |

The observed default rate in the validation folds is 0.22. We shifted the uncorrected LR's threshold to 0.215, chosen to match the RUS model's sensitivity (0.635). It then gives specificity 0.775, the same as the RUS model at 0.5 (0.775), so the RUS "sensitivity gain" is equivalent to a threshold shift.

SMOTE's neighbour search runs on scaled features (`cm.smote_model`). As a side check, running it on raw features (money amounts dominate the distances) costs LR 0.017 AUC instead of 0.004, and is worse in 5/5 folds ([paper_smote_scaling_check.csv](reports/results/paper_smote_scaling_check.csv)).

**Comparison 2: robustness under less training data** (each training fold subsampled to N = 2,500, the paper's smallest size; validation folds unchanged):

| model · correction | AUC | ΔAUC vs none (folds improved) | Brier | cal. intercept | cal. slope | mean pred. |
|---|---|---|---|---|---|---|
| LR · none | 0.756 | – | 0.141 | −0.01 | 0.93 | 0.22 |
| LR · RUS | 0.756 | −0.000 (1/5) | 0.195 | −1.30 | 0.85 | 0.44 |
| LR · ROS | 0.756 | +0.000 (3/5) | 0.192 | −1.26 | 0.88 | 0.44 |
| LR · SMOTE(NC) | 0.750 | −0.005 (2/5) | 0.191 | −1.24 | 0.84 | 0.43 |
| RF · none | 0.776 | – | 0.137 | −0.01 | 1.04 | 0.22 |
| RF · RUS | 0.771 | −0.005 (0/5) | 0.191 | −1.24 | 1.11 | 0.44 |
| RF · ROS | 0.772 | −0.003 (1/5) | 0.172 | −1.04 | 0.98 | 0.39 |
| RF · SMOTE(NC) | 0.773 | −0.003 (1/5) | 0.169 | −1.01 | 1.00 | 0.39 |

The tables are generated from the CSVs by [scripts/report_tables.py](scripts/report_tables.py). Figure: [reports/figures/paper_auc_vs_calibration.png](reports/figures/paper_auc_vs_calibration.png). Per-fold numbers: [reports/results/paper_experiment_per_fold.csv](reports/results/paper_experiment_per_fold.csv).

**What this says about the paper's findings in our setting.**
- **Agrees.**
  - No correction improves discrimination in a way that matters: every ΔAUC lies between −0.005 and +0.003.
  - Every correction makes the model overestimate risk heavily. Mean predicted risk is 0.38–0.44 against an observed 0.22, with intercepts of −1.00 to −1.30, inside the predicted band. The Brier score worsens by 0.03–0.06.
  - The sensitivity "gain" is equivalent to a threshold shift.
  - Properly implemented SMOTE is roughly neutral for AUC.
  - With N = 2,500, the **LR** calibration slopes fall further below 1 (from 0.92–0.96 to 0.84–0.88), and the RF's RUS AUC cost grows (from −0.003 to −0.005).
  - The overestimation also holds for a random forest, which extends the paper beyond logistic regression.
- **Differs.**
  - **RUS and ROS give a tiny but consistent +0.002–0.003 AUC for logistic regression on full data** (5/5 folds). The paper's data were simulated from a correctly specified logistic model. Our data are non-linear, and reweighting can slightly change where a misspecified linear model fits best. The gain disappears at N = 2,500 and is negligible next to the calibration damage.
  - **For the forest, ROS and SMOTE shift risks less** than for LR (intercepts about −1.0 vs −1.26), and **the forest's calibration slopes stay near or above 1 (0.98–1.11)**, even at N = 2,500. Duplicates and synthetic rows probably interact with bootstrapping and the leaf-size limit.
  - **SMOTE's effect depends on feature scaling.** On raw features it costs 0.017 AUC, a sensitivity the paper does not discuss.
**Consequence.** The final model uses no imbalance correction. Higher recall is obtained by lowering the threshold, as the paper recommends.
