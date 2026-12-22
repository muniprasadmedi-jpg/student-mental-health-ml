# Predicting how often high school students report poor mental health

Supervised regression on YRBS 2023. Target: `q84_poor_mental_health_frequency` (1 = Never, 5 = Always), 20 inputs, 15,705 rows.

## Results (grouped nested 5-fold CV by `psu`, survey-weighted)

| Model | MAE | RMSE | R² | RMSE reduction vs mean |
|---|---|---|---|---|
| **HistGradientBoosting** | 0.867 | **1.071** | **0.211** | **11.2%** |
| Random Forest | 0.874 | 1.077 | 0.202 | 10.8% |
| Extra Trees | 0.875 | 1.080 | 0.197 | 10.5% |
| Ridge | 0.883 | 1.091 | 0.182 | 9.6% |
| Mean baseline | 1.006 | 1.207 | -0.002 | 0% |

The success criterion (at least 10% lower RMSE) is met.

## Why these metrics
- **RMSE** (primary, used for selection): penalises large misses; matches the success criterion.
- **MAE:** average error in scale points, easy to explain.
- **R²:** share of weighted variance explained.

## Model selection
The lowest nested-CV RMSE wins. The gap between tree models is smaller than the fold-to-fold standard deviation (about 0.05), so they perform similarly.

## EDA highlights (weighted mean of target)
- Female 3.15 vs male 2.42.
- 4 hours or less of sleep 3.20 vs 8 hours 2.41.
- Bullied at school 3.26 vs not 2.66.
- Strongly feel close to people at school 2.48 vs strongly disagree 3.45.

## Run
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python train.py                  # downloads data, verifies SHA-256, trains
    pytest -q
    jupyter notebook notebooks/eda.ipynb

## Structure
    src/config.py    settings and feature lists
    src/data.py      secure download, validation
    src/models.py    pipelines and candidates
    src/evaluate.py  weighted metrics, nested CV
    train.py         comparison, selection, reports

## Limitations
- Self-reported, cross-sectional survey: associations, not causes.
- Most variance is unexplained. Not for screening or diagnosing any student.
- Feature importance is computed on the training data.
- Ordinal codes are treated as evenly spaced.
- The model file is loaded with joblib; only load files you created.

Data: CDC YRBS 2023, packaged by Persistfolio (CC BY 4.0 for their work).

## Streamlit app
Run `streamlit run app.py`. Tabs: Predict, EDA, Model results.

## Streamlit app
Run `streamlit run app.py`. Tabs: Predict, EDA, Model results.
