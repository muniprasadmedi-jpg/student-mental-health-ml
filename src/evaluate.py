"""Survey-weighted metrics and grouped nested cross-validation."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, ParameterGrid

from src import config


def weighted_metrics(y, pred, weight) -> dict:
    return {
        "MAE": mean_absolute_error(y, pred, sample_weight=weight),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred, sample_weight=weight))),
        "R2": r2_score(y, pred, sample_weight=weight),
    }


def fit(pipe, X, y, weight):
    return pipe.fit(X, y, model__sample_weight=weight)


def tune(pipe, grid, X, y, weight, groups) -> dict:
    """Pick parameters with the lowest weighted RMSE over grouped folds."""
    combos = list(ParameterGrid(grid))
    if len(combos) == 1:
        return combos[0]
    splits = list(GroupKFold(config.N_SPLITS).split(X, y, groups))
    scores = []
    for params in combos:
        pred = np.zeros(len(y))
        for tr, te in splits:
            model = clone(pipe).set_params(**params)
            fit(model, X.iloc[tr], y.iloc[tr], weight.iloc[tr])
            pred[te] = model.predict(X.iloc[te])
        scores.append(weighted_metrics(y, pred, weight)["RMSE"])
    return combos[int(np.argmin(scores))]


def nested_cv(pipe, grid, X, y, weight, groups):
    """Outer folds score, inner folds tune: an unbiased estimate."""
    folds, oof = [], np.zeros(len(y))
    for tr, te in GroupKFold(config.N_SPLITS).split(X, y, groups):
        Xtr, ytr, wtr = X.iloc[tr], y.iloc[tr], weight.iloc[tr]
        params = tune(pipe, grid, Xtr, ytr, wtr, groups.iloc[tr])
        model = fit(clone(pipe).set_params(**params), Xtr, ytr, wtr)
        oof[te] = model.predict(X.iloc[te])
        folds.append(weighted_metrics(y.iloc[te], oof[te], weight.iloc[te]))
    return folds, oof
