"""Preprocessing pipelines and candidate models with small search grids."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def build_pipeline(estimator) -> Pipeline:
    """Imputation and encoding live inside the pipeline, so no fold leakage."""
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([("ord", ordinal, config.ORDINAL),
                              ("nom", nominal, config.NOMINAL)])
    return Pipeline([("prep", prep), ("model", estimator)])


def candidates() -> dict:
    """name -> (estimator, parameter grid)."""
    seed = config.SEED
    return {
        "baseline_mean": (DummyRegressor(strategy="mean"), {}),
        "ridge": (Ridge(), {"model__alpha": [1, 10, 50, 200]}),
        "random_forest": (
            RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
            {"model__min_samples_leaf": [20, 50], "model__max_features": [0.3]}),
        "extra_trees": (
            ExtraTreesRegressor(n_estimators=100, random_state=seed, n_jobs=-1),
            {"model__min_samples_leaf": [10, 30], "model__max_features": [0.3]}),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(random_state=seed, early_stopping=False),
            {"model__learning_rate": [0.02, 0.05], "model__max_iter": [200],
             "model__max_leaf_nodes": [7, 15]}),
    }
