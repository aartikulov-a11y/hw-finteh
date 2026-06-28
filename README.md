# Credit Scoring With SHAP

Reproducible credit scoring workflow for the Give Me Some Credit training data.

## Environment

This project uses an isolated Python 3.12 virtual environment:

```bash
.venv312/bin/python -m pip install -r requirements.txt
```

## Run

```bash
.venv312/bin/python -m src.credit_scoring_pipeline
```

The pipeline reads:

- `/Users/aartikulov/Downloads/cs-training.csv.zip`
- `/Users/aartikulov/Downloads/Data Dictionary.xls`

## Main artifacts

- `notebooks/credit_scoring_shap_workflow.ipynb`
- `notebooks/credit_scoring_report_with_plots.ipynb`
- `reports/credit_scoring_report.md`
- `models/credit_scoring_final_model.joblib`
- `outputs/model_metrics.csv`
- `outputs/business_sensitivity.csv`
- `outputs/shap_summary_bar.png`
- `outputs/shap_summary_beeswarm.png`
