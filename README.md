# Credit-card default risk · ITB-3004 final project (target: A level)

**Report:** [PROJECT.md](PROJECT.md) · **Defence outline:** [defence/outline.md](defence/outline.md) · **Data:** [Kaggle – Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (CC0)

The project predicts whether a credit-card client defaults next month. It compares a dummy baseline and a rule baseline with logistic regression, random forest and LightGBM on shared stratified CV folds, then evaluates the selected model once on an untouched 20 % holdout. The A-level part replicates van den Goorbergh et al. (2022) on class-imbalance corrections.

| folder | contents |
|---|---|
| `src/credit_ml.py` | data loading, split, pipelines, metrics (shared by all notebooks) |
| `notebooks/01–04` | EDA → model comparison → final test → paper experiment (run in order) |
| `reports/results`, `reports/figures` | every table and plot produced by the notebooks |
| `scripts/` | `download_data.py` (SHA-256 checked), `run_all.sh` (full reproduction) |
| `tests/` | unit tests for the calibration metrics and leakage guards |

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
bash scripts/run_all.sh
```

---

*The original course instructions follow.*

# ITB-3004 Final Project · Kaggle challenge

**Deadline: 21 December 2026 at 23:59 (UTC+05:00).** The Final Project is worth 40% of the course grade.

| Component | Points |
| --- | ---: |
| Individual exam before the defence | 15 |
| Kaggle project and oral defence | 25 |
| **Total** | **40** |

Choose any Kaggle competition or public Kaggle dataset that supports a supervised classification or regression task. Use a dataset you can access under its terms. If you pick a dataset without an existing challenge, define a prediction question and identify the target column. A Kaggle leaderboard entry is optional.

## 1. Fork this repository

Sign in to GitHub, click **Fork**, and create a fork under your account. Do your work in that fork and push your final changes to its default branch. The fork is public, so keep API keys, personal information, restricted datasets, and outputs that expose restricted records out of every commit. Link to the Kaggle source and document how to get the data.

## 2. Build and document your project

1. Link the Kaggle source and explain the prediction task, target, who might use the result, and which metric you will use. Check the rules for data reuse and redistribution.
2. Explore the data and describe missing values, class imbalance or outliers where relevant. Choose and justify a split. Use a time-based or group-based split when the data demands it. Fit preprocessing and tuning on the training data only, using validation folds or a validation split to make choices. Keep an untouched test split for the final estimate. If Kaggle withholds test labels, create your own holdout from the labeled data.
3. Compare a simple baseline and at least one trained model on the same validation data. Evaluate the selected approach on the test split and explain at least one failure case or limitation.
4. Make your project reproducible. Include data access instructions, the environment or package versions, the commands or notebook order, and random seeds where applicable. Cite borrowed code, notebooks, and other assistance. Keep API keys, personal details, and restricted data out of GitHub.

### Project levels

- **D level.** Complete the four steps above. Show a runnable baseline and trained model, report a held-out result, and explain your split, metric, and one limitation during the defence.
- **B level.** Meet the D-level requirements. Compare the baseline with at least two meaningfully different trained model families using the same metric and validation folds or time windows. Fit preprocessing within each training fold or window. For at least one model, compare two or more settings of a consequential modelling choice while keeping the other choices fixed. Report the score for each fold or window and summarize how much performance varies. Select the final model using validation evidence, then report its held-out result. Compare errors across at least two meaningful groups or ranges, report their sample sizes, and explain what the comparison reveals.
- **A level.** Meet the B-level requirements and present a relevant machine learning paper during the defence. Cite it in `PROJECT.md` and explain its research question, method, and a key finding or limitation. Implement or adapt one specific idea from the paper and state what you expect it to change. Run a controlled comparison with and without that idea using the same evaluation setup. Test whether the finding holds under one justified change in conditions, such as less training data, added missingness, or a later validation window. Report both comparisons, explain where your result agrees with or differs from the paper, and show the code and evidence during the defence.

## 3. Complete the report and submit your fork

Push your completed work by the deadline. Open the latest commit in your fork and copy its URL. Send your **fork URL and commit URL** through the submission channel announced by the instructor. If a course pseudonym is requested, include it in that submission message.

Your submitted commit should contain:

- A completed `PROJECT.md` with every heading filled. For an inapplicable field, write `N/A` and explain why.
- An executable notebook or scripts, plus a dependency file or equivalent environment specification.
- A results table and a relevant plot or error analysis. These can live in the notebook or the project report.
- A short defence deck or demo outline covering the task, split, baseline, result, and one limitation.

In `PROJECT.md`, fill in the project title and links, prediction task and data, split and leakage checks, metric and experiments, final results and limitations, reproduction steps, sources and assistance, and the link to your defence materials. Check that all links work from the submitted commit.

State the level you are aiming for in `PROJECT.md`. Include your paper citation and project connection if you are aiming for A level.

## 4. Prepare for the exam and defence

The instructor will announce the exam and defence schedule. Prepare for the individual exam by reviewing data leakage, validation and test splits, how to choose a metric, and your own project's baseline and limitations. For the defence, be ready to open your submitted commit, show how to reproduce a result, and explain a modelling decision and its trade-off. If you are aiming for A level, present your paper during the defence.
