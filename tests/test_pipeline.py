import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import DataError, prepare
from src.evaluate import weighted_metrics


def sample(n=4):
    df = pd.DataFrame({c: np.ones(n) for c in config.FEATURES})
    df[config.TARGET] = [1, 3, np.nan, 5][:n]
    df[config.WEIGHT], df[config.GROUP] = 1.0, range(n)
    return df


def test_prepare_drops_unanswered_and_unranked_grades():
    df = sample()
    df["q87_self_reported_grades"] = [6, 7, 1, 2]
    out = prepare(df)
    assert len(out) == 3
    assert out["q87_self_reported_grades"].isna().sum() == 2


def test_missing_column_raises():
    with pytest.raises(DataError):
        prepare(sample().drop(columns="q1_age"))


def test_target_not_in_features():
    assert not any("q84" in f or "qn84" in f for f in config.FEATURES)


def test_weights_are_used():
    m = weighted_metrics([1, 5], [1, 1], [3, 1])
    assert m["MAE"] == pytest.approx(1.0)
