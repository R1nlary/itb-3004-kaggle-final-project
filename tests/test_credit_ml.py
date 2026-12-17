"""Sanity tests for the evaluation code and the leakage guards."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import credit_ml as cm  # noqa: E402


def _simulate(n=200_000, shift=0.0, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    lp = rng.normal(-1.3, 1.0, n)                 # true log-odds
    y = rng.random(n) < 1 / (1 + np.exp(-lp))
    p = 1 / (1 + np.exp(-(scale * lp + shift)))   # predicted risk
    return y.astype(int), p


def test_perfectly_calibrated_gives_zero_and_one():
    y, p = _simulate()
    assert cm.calibration_intercept(y, p) == pytest.approx(0.0, abs=0.02)
    assert cm.calibration_slope(y, p) == pytest.approx(1.0, abs=0.02)


def test_recovers_known_logit_shift():
    # predictions shifted up by +1 on the logit scale -> intercept should be -1
    y, p = _simulate(shift=1.0)
    assert cm.calibration_intercept(y, p) == pytest.approx(-1.0, abs=0.03)


def test_overconfident_predictions_have_slope_below_one():
    y, p = _simulate(scale=2.0)
    assert cm.calibration_slope(y, p) == pytest.approx(0.5, abs=0.02)


def test_constant_predictions_slope_is_nan():
    y = np.array([0, 1, 0, 0, 1])
    assert np.isnan(cm.calibration_slope(y, np.full(5, 0.4)))


@pytest.fixture(scope="module")
def data():
    if not cm.DATA_PATH.exists():
        pytest.skip("data not downloaded")
    return cm.load_data()


def test_holdout_is_disjoint_and_stratified(data):
    raw = __import__("pandas").read_csv(cm.DATA_PATH)   # keeps ID to identify clients
    raw = raw.rename(columns={"default.payment.next.month": cm.TARGET})
    dev, test = cm.train_test_split(raw, test_size=cm.TEST_SIZE, stratify=raw[cm.TARGET],
                                    random_state=cm.SEED)
    assert set(dev["ID"]).isdisjoint(test["ID"])
    assert len(set(dev["ID"]) | set(test["ID"])) == len(raw)
    # holdout_split must produce exactly this partition (same rows, same order)
    dev2, test2 = cm.holdout_split(data)
    assert len(dev2) + len(test2) == len(data) and len(test2) == len(test)
    assert (dev2[cm.TARGET].to_numpy() == dev[cm.TARGET].to_numpy()).all()
    assert (dev2["LIMIT_BAL"].to_numpy() == dev["LIMIT_BAL"].to_numpy()).all()
    assert abs(dev2[cm.TARGET].mean() - test2[cm.TARGET].mean()) < 0.005


def test_target_not_in_features(data):
    X, _ = cm.xy(data)
    assert cm.TARGET not in X.columns and "ID" not in X.columns


from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402


class _Spy(ClassifierMixin, BaseEstimator):
    """Records what the final estimator sees in fit and predict."""

    def fit(self, X, y):
        self.n_fit_, self.rate_fit_ = len(y), float(np.mean(y))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        self.n_pred_ = X.shape[0]
        return np.tile([0.5, 0.5], (X.shape[0], 1))


def test_sampler_only_touches_training_data(data):
    """RUS must balance the rows the model is fitted on, and leave prediction rows alone."""
    from imblearn.under_sampling import RandomUnderSampler

    dev, test = cm.holdout_split(data)
    X, y = cm.xy(dev)
    Xt, _ = cm.xy(test)
    spy = _Spy()
    pipe = cm.make_pipeline(cm.tree_preprocessor(), spy, sampler=RandomUnderSampler(random_state=0))
    pipe.fit(X, y)
    assert spy.rate_fit_ == pytest.approx(0.5)            # training rows were resampled
    assert spy.n_fit_ == 2 * int(y.sum())
    pipe.predict_proba(Xt)
    assert spy.n_pred_ == len(Xt)                         # test rows untouched


def test_rule_baseline_learns_rates_from_training_rows_only(data):
    dev, test = cm.holdout_split(data)
    X, y = cm.xy(dev)
    rule = cm.RuleScore().fit(X, y)
    expected = dev.groupby("PAY_0")[cm.TARGET].mean()
    for code, rate in expected.items():
        assert rule.table_[code] == pytest.approx(rate)
    unseen = X.head(1).assign(PAY_0=99)
    assert rule.predict_proba(unseen)[0, 1] == pytest.approx(y.mean())


def test_smote_pipeline_runs_and_keeps_rows(data):
    dev, test = cm.holdout_split(data)
    X, y = cm.xy(dev.sample(3000, random_state=0))
    Xt, _ = cm.xy(test.head(100))
    for kind in ["logreg", "random_forest"]:
        assert cm.smote_model(kind).fit(X, y).predict_proba(Xt).shape == (100, 2)
