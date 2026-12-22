"""Streamlit app:  streamlit run app.py"""
import logging

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import DataError, load_dataset
from src.evaluate import fit
from src.labels import QUESTIONS
from src.models import build_pipeline, candidates

# Best parameters found by train.py
BEST_PARAMS = {"model__learning_rate": 0.05, "model__max_iter": 200,
               "model__max_leaf_nodes": 7}

st.set_page_config(page_title="Student Mental Health Model", page_icon="📊")


@st.cache_data(show_spinner="Loading data...")
def get_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource(show_spinner="Training the best model...")
def get_model():
    df = get_data()
    estimator, _ = candidates()["hist_gradient_boosting"]
    pipe = build_pipeline(estimator).set_params(**BEST_PARAMS)
    return fit(pipe, df[config.FEATURES], df[config.TARGET], df[config.WEIGHT])


def predict_tab() -> None:
    st.caption("Answer any questions you like. Nothing you enter is saved.")
    with st.form("inputs"):
        answers = {}
        for column, (question, codes) in QUESTIONS.items():
            choice = st.selectbox(question, [None, *codes], key=column,
                                  format_func=lambda k, c=codes: c.get(k, "Not answered"))
            answers[column] = np.nan if choice is None else float(choice)
        submitted = st.form_submit_button("Predict")
    if submitted:
        row = pd.DataFrame([answers])[config.FEATURES]
        score = float(np.clip(get_model().predict(row)[0], 1, 5))
        st.metric("Predicted score (1 = Never, 5 = Always)", f"{score:.2f}")
        st.info("This is a group-level statistical estimate, not a diagnosis. "
                "If you are struggling, talk to a trusted adult or counsellor.")


def eda_tab() -> None:
    df = get_data()
    st.write(f"{len(df):,} students answered the target question.")
    st.subheader("Weighted share of each answer")
    share = df.groupby(config.TARGET)[config.WEIGHT].sum() / df[config.WEIGHT].sum()
    st.bar_chart(share)
    column = st.selectbox("Average score by", config.FEATURES,
                          format_func=lambda c: QUESTIONS[c][0])
    known = df.dropna(subset=[column])
    means = known.groupby(column)[[config.TARGET, config.WEIGHT]].apply(
        lambda g: np.average(g[config.TARGET], weights=g[config.WEIGHT]))
    means.index = [QUESTIONS[column][1].get(int(k), str(k)) for k in means.index]
    st.dataframe(means.rename("Weighted mean score").round(2))


def results_tab() -> None:
    table = config.REPORTS_DIR / "model_comparison.csv"
    if not table.is_file():
        st.warning("Run train.py first to create the reports.")
        return
    st.dataframe(pd.read_csv(table), hide_index=True)
    st.write("Selected: HistGradientBoosting (lowest RMSE).")
    image = config.REPORTS_DIR / "feature_importance.png"
    if image.is_file():
        st.image(str(image))


def main() -> None:
    st.title("📊 Student Mental Health Predictor")
    st.caption("YRBS 2023 · supervised regression · for learning, not diagnosis")
    try:
        get_data()
        for tab, render in zip(st.tabs(["Predict", "EDA", "Model results"]),
                               [predict_tab, eda_tab, results_tab]):
            with tab:
                render()
    except DataError as exc:
        st.error(str(exc))
    except Exception:
        logging.exception("Unexpected error")
        st.error("Something went wrong. Please try again.")


main()
