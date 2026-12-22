"""Compare models, select the best, save reports and the final model."""
import logging
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config
from src.data import DataError, load_dataset
from src.evaluate import fit, nested_cv, tune, weighted_metrics
from src.models import build_pipeline, candidates

log = logging.getLogger("train")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        df = load_dataset()
    except DataError as exc:
        log.error("%s", exc)
        return 1
    X, y = df[config.FEATURES], df[config.TARGET]
    w, groups = df[config.WEIGHT], df[config.GROUP]
    config.REPORTS_DIR.mkdir(exist_ok=True)
    config.MODELS_DIR.mkdir(exist_ok=True)

    rows = []
    for name, (estimator, grid) in candidates().items():
        folds, oof = nested_cv(build_pipeline(estimator), grid, X, y, w, groups)
        row = {"model": name, **weighted_metrics(y, oof, w),
               "RMSE_fold_std": pd.DataFrame(folds)["RMSE"].std()}
        rows.append(row)
        log.info("%s RMSE=%.4f R2=%.4f", name, row["RMSE"], row["R2"])

    table = pd.DataFrame(rows).set_index("model").sort_values("RMSE")
    base = table.loc["baseline_mean", "RMSE"]
    table["RMSE_reduction_%"] = 100 * (1 - table["RMSE"] / base)
    table.round(4).to_csv(config.REPORTS_DIR / "model_comparison.csv")

    best = table.index[0]
    estimator, grid = candidates()[best]
    pipe = build_pipeline(estimator)
    params = tune(pipe, grid, X, y, w, groups)
    final = fit(pipe.set_params(**params), X, y, w)
    joblib.dump(final, config.MODELS_DIR / "best_model.joblib")

    imp = permutation_importance(
        final, X, y, sample_weight=w, n_repeats=5, random_state=config.SEED,
        scoring="neg_root_mean_squared_error")
    series = pd.Series(imp.importances_mean, index=config.FEATURES).sort_values()
    series.tail(10).plot.barh(title="Top features (RMSE increase when shuffled)")
    plt.tight_layout()
    plt.savefig(config.REPORTS_DIR / "feature_importance.png", dpi=130)
    log.info("Best: %s %s\n%s", best, params, table.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
