"""Shared code for the credit-card default project (ITB-3004 final project).

The notebooks import everything from here: data loading and cleaning, the
holdout split, the cross-validation folds, model pipelines, imbalance
corrections, and the evaluation metrics (including calibration).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "UCI_Credit_Card.csv"
RESULTS_DIR = ROOT / "reports" / "results"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5
TARGET = "default"

PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
RAW_NUMERIC = ["LIMIT_BAL", "AGE"] + PAY_STATUS + BILL + PAY_AMT
ENGINEERED = ["util_1", "pay_ratio_1", "n_delays", "max_delay"]
NUMERIC = RAW_NUMERIC + ENGINEERED


# --------------------------------------------------------------------------- data
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Kaggle CSV and apply documented, row-wise cleaning only.

    * ``ID`` is dropped (an identifier, not a feature).
    * ``EDUCATION`` codes 0, 5, 6 are undocumented/"unknown" -> merged into 4 ("others").
    * ``MARRIAGE`` code 0 is undocumented -> merged into 3 ("others").
    * The target is renamed to ``default`` (1 = defaulted in October 2005).

    No statistics are computed here, so nothing can leak from test to train.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    df = pd.read_csv(path)
    df = df.rename(columns={"default.payment.next.month": TARGET}).drop(columns=["ID"])
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def holdout_split(df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED):
    """Stratified random holdout. The test part is used exactly once, at the end."""
    dev, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    return dev.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame):
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy()


def cv_folds(n_folds: int = N_FOLDS, seed: int = SEED) -> StratifiedKFold:
    """The single fold definition shared by every experiment (same rows, same order)."""
    return StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)


# ------------------------------------------------------------------ preprocessing
def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise feature engineering (cannot leak across folds).

    util_1      latest bill / credit limit (credit utilisation)
    pay_ratio_1 latest payment / latest bill (0 when the bill is <= 0)
    n_delays    number of months (of 6) with a payment delay (PAY_* >= 1)
    max_delay   worst delay over the 6 months
    """
    X = X.copy()
    X["util_1"] = X["BILL_AMT1"] / X["LIMIT_BAL"]
    bill = X["BILL_AMT1"].where(X["BILL_AMT1"] > 0)
    X["pay_ratio_1"] = (X["PAY_AMT1"] / bill).fillna(0).clip(upper=10)
    X["n_delays"] = (X[PAY_STATUS] >= 1).sum(axis=1)
    X["max_delay"] = X[PAY_STATUS].max(axis=1).clip(lower=0)
    return X


def _signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def linear_preprocessor() -> ColumnTransformer:
    """Signed-log for heavy-tailed money columns, standardise, one-hot categoricals.
    All statistics are learned in ``fit`` -> inside each training fold only."""
    money = ["LIMIT_BAL"] + BILL + PAY_AMT
    other = [c for c in NUMERIC if c not in money]
    from sklearn.pipeline import make_pipeline as _mk

    return ColumnTransformer(
        [
            ("money", _mk(FunctionTransformer(_signed_log), StandardScaler()), money),
            ("num", StandardScaler(), other),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def tree_preprocessor() -> ColumnTransformer:
    """Trees need no scaling; categoricals are low-cardinality integer codes already."""
    return ColumnTransformer([("num", "passthrough", NUMERIC + CATEGORICAL)])


def make_pipeline(prep, model, sampler=None):
    """features -> [sampler] -> preprocessing -> model.

    The imbalanced-learn Pipeline applies ``sampler`` only during ``fit``, so
    resampling happens inside each training fold and never on validation/test.
    """
    from imblearn.pipeline import Pipeline

    steps = [("features", FunctionTransformer(add_features))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps += [("prep", prep), ("model", model)]
    return Pipeline(steps)


def _scaled_numeric_raw_categorical() -> ColumnTransformer:
    """Scale numeric columns (signed-log for money, then z-score), keep categorical
    codes as-is and put them LAST. Used before SMOTENC so its nearest-neighbour
    distances are not dominated by money amounts in raw NT dollars."""
    money = ["LIMIT_BAL"] + BILL + PAY_AMT
    other = [c for c in NUMERIC if c not in money]
    from sklearn.pipeline import make_pipeline as _mk

    return ColumnTransformer(
        [
            ("money", _mk(FunctionTransformer(_signed_log), StandardScaler()), money),
            ("num", StandardScaler(), other),
            ("cat", "passthrough", CATEGORICAL),
        ]
    )


def smote_model(kind: str, k_neighbors: int = 5, seed: int = SEED):
    """SMOTENC placed AFTER scaling (fitted on the training fold only).

    features -> scale numeric / keep categorical codes -> SMOTENC -> model-specific
    encoding -> model. For logistic regression the categorical codes are one-hot
    encoded after resampling (numeric columns are already scaled); trees use the
    scaled numeric columns directly (monotone transforms do not change trees).
    """
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline

    n_num = len(NUMERIC)
    cat_idx = list(range(n_num, n_num + len(CATEGORICAL)))
    if kind == "logreg":
        post = ColumnTransformer(
            [("num", "passthrough", list(range(n_num))),
             ("cat", OneHotEncoder(handle_unknown="ignore"), cat_idx)]
        )
        model = LogisticRegression(alpha=1.0, max_iter=5000)
    elif kind == "random_forest":
        post = "passthrough"
        model = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, max_features="sqrt", n_jobs=4, random_state=SEED
        )
    else:
        raise ValueError(kind)
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("scale", _scaled_numeric_raw_categorical()),
            ("sampler", SMOTENC(categorical_features=cat_idx, k_neighbors=k_neighbors, random_state=seed)),
            ("prep", post),
            ("model", model),
        ]
    )


# ------------------------------------------------------------------------ models
def baseline_model():
    """Predicts the training-fold default rate for everyone (AUC = 0.5)."""
    return make_pipeline(tree_preprocessor(), DummyClassifier(strategy="prior"))


class RuleScore:
    """Naive domain baseline with no model fitting beyond a lookup table:
    predicted risk = default rate of clients with the same latest repayment
    status ``PAY_0`` in the *training* data (training prior for unseen codes).
    Monotone in PAY_0 only through the data, and calibrated by construction."""

    def fit(self, X, y):
        s = pd.Series(np.asarray(y), index=np.asarray(X["PAY_0"]))
        self.prior_ = float(np.mean(y))
        self.table_ = s.groupby(level=0).mean().to_dict()
        return self

    def predict_proba(self, X):
        p = np.array([self.table_.get(v, self.prior_) for v in np.asarray(X["PAY_0"])], dtype=float)
        return np.column_stack([1 - p, p])


def logreg_model(alpha: float = 1.0, sampler=None, class_weight=None):
    """L2-regularised logistic regression. sklearn>=1.10 uses ``alpha`` (= 1 / C)."""
    return make_pipeline(
        linear_preprocessor(),
        LogisticRegression(alpha=alpha, max_iter=5000, class_weight=class_weight),
        sampler=sampler,
    )


def rf_model(min_samples_leaf: int = 20, sampler=None):
    return make_pipeline(
        tree_preprocessor(),
        RandomForestClassifier(
            n_estimators=400,
            min_samples_leaf=min_samples_leaf,
            max_features="sqrt",
            n_jobs=4,
            random_state=SEED,
        ),
        sampler=sampler,
    )


def lgbm_model(num_leaves: int = 15, sampler=None, **kw):
    from lightgbm import LGBMClassifier

    params = dict(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=num_leaves,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )
    params.update(kw)
    return make_pipeline(tree_preprocessor(), LGBMClassifier(**params), sampler=sampler)


# ----------------------------------------------------------------------- metrics
def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


def calibration_intercept(y, p) -> float:
    """Calibration-in-the-large: ``a`` in logit P(y=1) = a + logit(p) (offset model).

    Solved as the root of the score equation sum(y - sigmoid(a + logit p)) = 0,
    which is monotone in ``a``, with a bracketed root finder. 0 is ideal; a
    negative value means predicted risks are too high on average.
    """
    y = np.asarray(y, dtype=float)
    lp = _logit(p)

    def score(a):
        return np.sum(y - 1 / (1 + np.exp(-(a + lp))))

    return float(brentq(score, -30, 30, xtol=1e-10))


def calibration_slope(y, p) -> float:
    """``b`` in logit P(y=1) = c + b * logit(p). 1 is ideal; < 1 = too extreme.
    Returns NaN for constant predictions (slope undefined)."""
    lp = _logit(p)
    if np.ptp(lp) < 1e-12:
        return float("nan")
    lr = LogisticRegression(alpha=0.0, max_iter=1000)  # unpenalised
    lr.fit(lp.reshape(-1, 1), np.asarray(y))
    return float(lr.coef_[0, 0])


def score_all(y, p) -> dict:
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-8, 1 - 1e-8)),
        "cal_intercept": calibration_intercept(y, p),
        "cal_slope": calibration_slope(y, p),
        "sens@0.5": tp / max(1, int((y == 1).sum())),
        "spec@0.5": tn / max(1, int((y == 0).sum())),
        "mean_pred": float(p.mean()),
        "prevalence": float(y.mean()),
    }


# --------------------------------------------------------------------- CV harness
@dataclass
class CVResult:
    name: str
    folds: pd.DataFrame   # one row per fold
    oof: pd.DataFrame     # out-of-fold predictions for every development row

    def summary(self, metrics=("roc_auc", "pr_auc", "brier")) -> dict:
        out = {"model": self.name}
        for m in metrics:
            out[f"{m}_mean"] = self.folds[m].mean()
            out[f"{m}_std"] = self.folds[m].std(ddof=1)
            out[f"{m}_min"] = self.folds[m].min()
            out[f"{m}_max"] = self.folds[m].max()
        return out


def run_cv(
    name: str,
    make_model: Callable,
    X: pd.DataFrame,
    y: np.ndarray,
    folds=None,
    train_subset: Callable | None = None,
) -> CVResult:
    """Fit a fresh model per training fold, score its validation fold.

    ``train_subset(train_idx, y_train, fold) -> train_idx'`` may shrink the
    training rows (used for the reduced-data robustness check). Validation rows
    are never changed, so all variants are scored on identical data.
    """
    folds = folds or cv_folds()
    rows, oof = [], []
    for k, (tr, va) in enumerate(folds.split(X, y)):
        if train_subset is not None:
            tr = train_subset(tr, y[tr], k)
        model = make_model()
        model.fit(X.iloc[tr], y[tr])
        p = model.predict_proba(X.iloc[va])[:, 1]
        s = score_all(y[va], p)
        s.update(fold=k, n_train=len(tr), n_valid=len(va), pos_valid=int(y[va].sum()))
        rows.append(s)
        oof.append(pd.DataFrame({"row": va, "fold": k, "y": y[va], "p": p}))
    front = ["fold", "n_train", "n_valid", "pos_valid"]
    df = pd.DataFrame(rows)
    df = df[front + [c for c in df.columns if c not in front]]
    return CVResult(name, df, pd.concat(oof, ignore_index=True).sort_values("row"))


def stratified_subsample(n: int, seed: int = SEED):
    """Factory for ``train_subset``: keep ``n`` training rows, class ratio preserved."""

    def _f(tr, y_tr, fold):
        if n >= len(tr):
            return tr
        sub, _ = train_test_split(tr, train_size=n, stratify=y_tr, random_state=seed + fold)
        return np.sort(sub)

    return _f


def bootstrap_auc_ci(y, p, n_boot: int = 1000, seed: int = SEED, alpha: float = 0.05):
    """Percentile bootstrap CI for ROC-AUC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        stats.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
