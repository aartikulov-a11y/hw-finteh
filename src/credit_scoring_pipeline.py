from __future__ import annotations

import base64
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import GradientBoostingClassifier
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - compatibility with older scikit-learn
    FrozenEstimator = None
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("/Users/aartikulov/Downloads/cs-training.csv.zip")
DATA_DICTIONARY_PATH = Path("/Users/aartikulov/Downloads/Data Dictionary.xls")
TARGET = "SeriousDlqin2yrs"
ID_COLUMN = "Unnamed: 0"
RANDOM_STATE = 42

OUTPUT_DIR = PROJECT_ROOT / "outputs"
REPORT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

FEATURE_DESCRIPTIONS = {
    "RevolvingUtilizationOfUnsecuredLines": "Total unsecured revolving balance divided by total credit limits.",
    "age": "Age of borrower in years.",
    "NumberOfTime30-59DaysPastDueNotWorse": "Number of 30-59 days past due episodes in the last 2 years.",
    "DebtRatio": "Monthly debt payments, alimony, and living costs divided by monthly gross income.",
    "MonthlyIncome": "Monthly income.",
    "NumberOfOpenCreditLinesAndLoans": "Number of open installment loans and credit lines.",
    "NumberOfTimes90DaysLate": "Number of 90+ days past due episodes.",
    "NumberRealEstateLoansOrLines": "Number of mortgage and real estate loans including home equity lines.",
    "NumberOfTime60-89DaysPastDueNotWorse": "Number of 60-89 days past due episodes in the last 2 years.",
    "NumberOfDependents": "Number of dependents excluding the borrower.",
}


@dataclass
class SplitData:
    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


class CreditPreprocessor(BaseEstimator, TransformerMixin):
    """Median imputation, missing flags, and train-fitted quantile clipping."""

    def __init__(self, lower_quantile: float = 0.001, upper_quantile: float = 0.999):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None) -> "CreditPreprocessor":
        x = self._as_frame(x)
        self.columns_ = list(x.columns)
        self.missing_indicator_columns_ = [col for col in self.columns_ if x[col].isna().any()]
        self.medians_ = x.median(numeric_only=True)
        filled = x.fillna(self.medians_)
        self.lower_bounds_ = filled.quantile(self.lower_quantile)
        self.upper_bounds_ = filled.quantile(self.upper_quantile)
        self.feature_names_out_ = self.columns_ + [f"{col}_missing" for col in self.missing_indicator_columns_]
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        x = self._as_frame(x).copy()
        x = x[self.columns_]
        indicators = {
            f"{col}_missing": x[col].isna().astype(float)
            for col in self.missing_indicator_columns_
        }
        x = x.fillna(self.medians_)
        x = x.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)
        for name, values in indicators.items():
            x[name] = values
        return x[self.feature_names_out_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any | None = None) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)

    @staticmethod
    def _as_frame(x: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(x, pd.DataFrame):
            return x
        return pd.DataFrame(x)


def ensure_dirs() -> None:
    for path in [OUTPUT_DIR, REPORT_DIR, MODEL_DIR, NOTEBOOK_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def load_training_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Training archive not found: {data_path}")
    with zipfile.ZipFile(data_path) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected exactly one CSV in archive, found: {csv_names}")
        with archive.open(csv_names[0]) as csv_file:
            data = pd.read_csv(csv_file)
    return data


def validate_schema(data: pd.DataFrame) -> list[str]:
    expected = [ID_COLUMN, TARGET, *FEATURE_DESCRIPTIONS.keys()]
    missing = [col for col in expected if col not in data.columns]
    extra = [col for col in data.columns if col not in expected]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return extra


def make_splits(data: pd.DataFrame) -> SplitData:
    x = data.drop(columns=[ID_COLUMN, TARGET])
    y = data[TARGET].astype(int)
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=0.40,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )
    return SplitData(x_train, x_val, x_test, y_train, y_val, y_test)


def heuristic_score(x: pd.DataFrame) -> np.ndarray:
    rule = (
        (x["NumberOfTimes90DaysLate"] > 0)
        | (x["NumberOfTime60-89DaysPastDueNotWorse"] > 0)
        | (x["NumberOfTime30-59DaysPastDueNotWorse"] >= 2)
        | (x["RevolvingUtilizationOfUnsecuredLines"] > 0.90)
    )
    return rule.astype(float).to_numpy()


def build_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", CreditPreprocessor()),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocess", CreditPreprocessor()),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=120,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.80,
                        min_samples_leaf=80,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def expected_loss(y_true: np.ndarray, score: np.ndarray, threshold: float, fn_cost: float, fp_cost: float) -> float:
    pred_bad = score >= threshold
    false_negative = (y_true == 1) & ~pred_bad
    false_positive = (y_true == 0) & pred_bad
    return float((false_negative.sum() * fn_cost + false_positive.sum() * fp_cost) / len(y_true))


def find_best_threshold(y_true: np.ndarray, score: np.ndarray, fn_cost: float = 10.0, fp_cost: float = 1.0) -> tuple[float, float]:
    thresholds = np.unique(np.r_[np.linspace(0.0, 1.0, 501), score])
    losses = np.array([expected_loss(y_true, score, t, fn_cost, fp_cost) for t in thresholds])
    idx = int(np.argmin(losses))
    return float(thresholds[idx]), float(losses[idx])


def evaluate_classifier(
    name: str,
    y_true: pd.Series,
    score: np.ndarray,
    threshold: float,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> dict[str, Any]:
    y = y_true.to_numpy()
    pred_bad = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred_bad, labels=[0, 1]).ravel()
    approved = ~pred_bad
    rejected = pred_bad
    return {
        "model": name,
        "threshold": threshold,
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "brier_score": brier_score_loss(y, np.clip(score, 0, 1)),
        "expected_loss": expected_loss(y, score, threshold, fn_cost, fp_cost),
        "approval_rate": float(approved.mean()),
        "rejection_rate": float(rejected.mean()),
        "bad_rate_approved": float(y[approved].mean()) if approved.any() else math.nan,
        "bad_rate_rejected": float(y[rejected].mean()) if rejected.any() else math.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_decile_table(y_true: pd.Series, score: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"y": y_true.to_numpy(), "score": score})
    frame["score_decile"] = pd.qcut(frame["score"], 10, labels=False, duplicates="drop") + 1
    table = (
        frame.groupby("score_decile", observed=True)
        .agg(
            customers=("y", "size"),
            mean_score=("score", "mean"),
            observed_bad_rate=("y", "mean"),
            bads=("y", "sum"),
        )
        .reset_index()
        .sort_values("score_decile", ascending=False)
    )
    return table


def make_data_quality_report(data: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "dtype": data.dtypes.astype(str),
            "missing": data.isna().sum(),
            "missing_rate": data.isna().mean(),
            "mean": data.mean(numeric_only=True),
            "std": data.std(numeric_only=True),
            "min": data.min(numeric_only=True),
            "p01": data.quantile(0.01, numeric_only=True),
            "p50": data.quantile(0.50, numeric_only=True),
            "p99": data.quantile(0.99, numeric_only=True),
            "max": data.max(numeric_only=True),
        }
    )
    return report


def try_calibrate(model: Pipeline, split: SplitData) -> tuple[Any, str, dict[str, float]]:
    raw_val = probability(model, split.x_val)
    raw_brier = brier_score_loss(split.y_val, raw_val)
    try:
        calibrated = _fit_prefit_calibrator(model, split.x_val, split.y_val)
        cal_val = probability(calibrated, split.x_val)
        cal_brier = brier_score_loss(split.y_val, cal_val)
        if cal_brier <= raw_brier * 0.98:
            return calibrated, "выбрана isotonic calibration", {"raw_val_brier": raw_brier, "calibrated_val_brier": cal_brier}
        return model, "оставлены исходные вероятности; калибровка не дала существенного улучшения validation Brier score", {
            "raw_val_brier": raw_brier,
            "calibrated_val_brier": cal_brier,
        }
    except Exception as exc:
        return model, f"оставлены исходные вероятности; калибровка не сработала: {exc}", {"raw_val_brier": raw_brier}


def _fit_prefit_calibrator(model: Pipeline, x_val: pd.DataFrame, y_val: pd.Series) -> CalibratedClassifierCV:
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(model), method="isotonic")
        calibrator.fit(x_val, y_val)
        return calibrator
    try:
        calibrator = CalibratedClassifierCV(estimator=model, method="isotonic", cv="prefit")
    except TypeError:
        calibrator = CalibratedClassifierCV(base_estimator=model, method="isotonic", cv="prefit")
    calibrator.fit(x_val, y_val)
    return calibrator


def plot_core_metrics(y_true: pd.Series, scores: dict[str, np.ndarray]) -> list[Path]:
    paths: list[Path] = []
    y = y_true.to_numpy()

    plt.figure(figsize=(7, 5))
    for name, score in scores.items():
        fpr, tpr, _ = roc_curve(y, score)
        plt.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(y, score):.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="0.6")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curves")
    plt.legend()
    path = OUTPUT_DIR / "roc_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(path)

    plt.figure(figsize=(7, 5))
    for name, score in scores.items():
        precision, recall, _ = precision_recall_curve(y, score)
        plt.plot(recall, precision, label=f"{name} AP={average_precision_score(y, score):.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curves")
    plt.legend()
    path = OUTPUT_DIR / "precision_recall_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(path)

    plt.figure(figsize=(7, 5))
    for name, score in scores.items():
        prob_true, prob_pred = calibration_curve(y, np.clip(score, 0, 1), n_bins=10, strategy="quantile")
        plt.plot(prob_pred, prob_true, marker="o", label=name)
    plt.plot([0, 1], [0, 1], linestyle="--", color="0.6")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed bad rate")
    plt.title("Calibration by quantile bin")
    plt.legend()
    path = OUTPUT_DIR / "calibration_curves.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    paths.append(path)

    return paths


def create_shap_outputs(boosting_pipeline: Pipeline, final_score: np.ndarray, threshold: float, split: SplitData) -> tuple[pd.DataFrame, list[Path]]:
    preprocessor: CreditPreprocessor = boosting_pipeline.named_steps["preprocess"]
    model: GradientBoostingClassifier = boosting_pipeline.named_steps["model"]
    x_test_transformed = preprocessor.transform(split.x_test)
    feature_names = list(preprocessor.get_feature_names_out())

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(1200, len(split.x_test))
    sample_idx = rng.choice(len(split.x_test), size=sample_size, replace=False)
    x_sample = x_test_transformed[sample_idx]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(x_sample)
    shap_values = raw_shap[1] if isinstance(raw_shap, list) else raw_shap
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
    expected_value = normalize_expected_value(explainer.expected_value)

    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(OUTPUT_DIR / "shap_feature_importance.csv", index=False)

    paths: list[Path] = []
    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, x_sample, feature_names=feature_names, plot_type="bar", show=False, max_display=12)
    path = OUTPUT_DIR / "shap_summary_bar.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    paths.append(path)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, x_sample, feature_names=feature_names, show=False, max_display=12)
    path = OUTPUT_DIR / "shap_summary_beeswarm.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()
    paths.append(path)

    for feature in importance["feature"].head(3):
        plt.figure(figsize=(7, 5))
        shap.dependence_plot(feature, shap_values, x_sample, feature_names=feature_names, show=False)
        safe_name = feature.replace("/", "_").replace(" ", "_")
        path = OUTPUT_DIR / f"shap_dependence_{safe_name}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        paths.append(path)

    local_indices = representative_case_indices(split.y_test.to_numpy(), final_score, threshold)
    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.repeat(expected_value, sample_size),
        data=x_sample,
        feature_names=feature_names,
    )
    sample_position_lookup = {int(original): pos for pos, original in enumerate(sample_idx)}
    for label, original_idx in local_indices.items():
        if original_idx not in sample_position_lookup:
            nearest_pos = int(np.argmin(np.abs(sample_idx - original_idx)))
        else:
            nearest_pos = sample_position_lookup[original_idx]
        plt.figure(figsize=(8, 6))
        shap.plots.waterfall(explanation[nearest_pos], max_display=12, show=False)
        path = OUTPUT_DIR / f"shap_local_{label}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=160, bbox_inches="tight")
        plt.close()
        paths.append(path)

    return importance, paths


def representative_case_indices(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, int]:
    pred_bad = score >= threshold
    candidates = {
        "approved_low_risk": np.where(~pred_bad & (y == 0))[0],
        "rejected_high_risk": np.where(pred_bad & (y == 1))[0],
        "false_positive": np.where(pred_bad & (y == 0))[0],
        "false_negative": np.where(~pred_bad & (y == 1))[0],
    }
    chosen: dict[str, int] = {}
    for label, idx in candidates.items():
        if len(idx) == 0:
            continue
        if "low" in label:
            chosen[label] = int(idx[np.argmin(score[idx])])
        elif "high" in label:
            chosen[label] = int(idx[np.argmax(score[idx])])
        elif label == "false_positive":
            chosen[label] = int(idx[np.argmin(np.abs(score[idx] - threshold))])
        else:
            chosen[label] = int(idx[np.argmax(score[idx])])
    return chosen


def normalize_expected_value(expected_value: Any) -> float:
    values = np.asarray(expected_value).reshape(-1)
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    return float(values[1])


def sensitivity_table(y_val: pd.Series, y_test: pd.Series, val_score: np.ndarray, test_score: np.ndarray) -> pd.DataFrame:
    rows = []
    for fn_cost in [5.0, 10.0, 20.0]:
        threshold, val_loss = find_best_threshold(y_val.to_numpy(), val_score, fn_cost=fn_cost, fp_cost=1.0)
        test_loss = expected_loss(y_test.to_numpy(), test_score, threshold, fn_cost=fn_cost, fp_cost=1.0)
        pred_bad = test_score >= threshold
        rows.append(
            {
                "fn_fp_cost_ratio": f"{int(fn_cost)}:1",
                "selected_threshold": threshold,
                "validation_expected_loss": val_loss,
                "test_expected_loss": test_loss,
                "approval_rate": float((~pred_bad).mean()),
                "bad_rate_approved": float(y_test.to_numpy()[~pred_bad].mean()) if (~pred_bad).any() else math.nan,
            }
        )
    return pd.DataFrame(rows)


def write_report(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    sensitivity: pd.DataFrame,
    deciles: pd.DataFrame,
    shap_importance: pd.DataFrame,
    calibration_note: str,
    calibration_stats: dict[str, float],
    threshold: float,
) -> Path:
    best_row = metrics.loc[metrics["model"] == "final_gradient_boosting"].iloc[0]
    heuristic_row = metrics.loc[metrics["model"] == "heuristic_rule"].iloc[0]
    top_features = ", ".join(shap_importance["feature"].head(5).tolist())
    report = f"""# Отчет по модели кредитного скоринга

## Краткое резюме

Финальная модель — градиентный бустинг с imputation, индикаторами пропусков и квантильным clipping, обученными только на train-выборке. Модель прогнозирует `SeriousDlqin2yrs`: факт просрочки 90+ дней или хуже в течение двух лет.

Рабочий порог равен **{threshold:.4f}**. Он выбран на validation-выборке через минимизацию expected loss при стоимости false negative 10 и false positive 1. На holdout test модель достигает ROC-AUC **{best_row['roc_auc']:.3f}**, PR-AUC **{best_row['pr_auc']:.3f}**, expected loss **{best_row['expected_loss']:.3f}**, approval rate **{best_row['approval_rate']:.1%}** и bad rate среди одобренных **{best_row['bad_rate_approved']:.1%}**.

Модель лучше эвристики по основным ML-метрикам ранжирования и по бизнес-метрике expected loss. Test expected loss эвристики равен **{heuristic_row['expected_loss']:.3f}**, у финальной модели — **{best_row['expected_loss']:.3f}**.

## Данные

- Архив с данными: `{DATA_PATH}`
- Data dictionary: `{DATA_DICTIONARY_PATH}`
- Количество строк: {len(data):,}
- Доля bad-класса: {data[TARGET].mean():.2%}
- Пропуски: `MonthlyIncome` — {data['MonthlyIncome'].isna().mean():.1%}, `NumberOfDependents` — {data['NumberOfDependents'].isna().mean():.1%}.
- Важные особенности качества данных: минимальный возраст {data['age'].min():.0f}, экстремальные значения utilization/debt ratio/income и выбросы в счетчиках просрочек.

## Метрики

Главная ML-метрика — ROC-AUC, потому что скоринговая модель прежде всего ранжирует заемщиков по риску. PR-AUC указана как дополнительная ML-метрика, поскольку дефолтный класс редкий. Главная бизнес-метрика — expected loss: она переводит вероятностный score в стоимость решений после выбора порога.

ML-метрики и бизнес-метрика отвечают на разные вопросы. AUC может быть высоким, но конкретный порог все равно может давать слабую экономику. Expected loss зависит от выбранного отношения стоимости FN/FP и поэтому ближе к кредитной политике.

{metrics.to_markdown(index=False, floatfmt='.4f')}

## Чувствительность бизнес-метрики

{sensitivity.to_markdown(index=False, floatfmt='.4f')}

## Калибровка

{calibration_note}. Brier statistics на validation: `{json.dumps(calibration_stats, indent=2)}`.

## Скоринговые бэнды

{deciles.to_markdown(index=False, floatfmt='.4f')}

## SHAP-интерпретация

Самые важные SHAP-признаки: {top_features}. В основном они отражают историю недавних просрочек, unsecured revolving utilization, долговую нагрузку и прокси платежеспособности.

Сгенерированные SHAP-артефакты:

- `outputs/shap_summary_bar.png`
- `outputs/shap_summary_beeswarm.png`
- `outputs/shap_dependence_*.png`
- `outputs/shap_local_*.png`

## Анализ рисков модели

### Data drift

Для каждого входного признака нужно мониторить PSI, KS distance, изменение доли пропусков и долю выбросов. Счетчики просрочек, utilization, income и debt ratio особенно важны, потому что они сильно влияют на риск и чувствительны к сдвигам популяции или качества отчетности.

### Concept drift

Нужно отслеживать realized default rate по score band, calibration curves, Brier score, ROC-AUC, PR-AUC и компромисс approval rate / bad rate на будущих размеченных окнах. Изменения экономического режима могут поменять связь между признаками заемщика и вероятностью дефолта.

### Атаки и манипуляции

Возможные поверхности атаки: завышение дохода, временное снижение долговой нагрузки перед заявкой, синтетические личности, повторные заявки и adversarial-изменения признаков, на которые заявитель может влиять. Митигирующие меры: верификация источников, fraud-признаки, velocity checks, мониторинг и ручной review для пограничных решений с высоким влиянием.

### Регуляторные и governance-ограничения

Процесс должен поддерживать объяснимость, формирование adverse action reasons, документацию порога, версионирование модели и audit trail. Protected attributes отсутствуют, поэтому полноценный fairness-анализ здесь невозможен; proxy bias через age, dependents, income или credit history нужно проверить до production. Модель нельзя внедрять без утвержденной кредитной политики, владельцев мониторинга и регулярной валидации.

## Ограничения

В данных нет timestamp для temporal validation, protected attributes для fairness-тестов и exposure/LGD/EAD для денежной expected-loss модели. Поэтому cost matrix — прозрачное бизнес-допущение, а не оценка фактического P&L.
"""
    path = REPORT_DIR / "credit_scoring_report.md"
    path.write_text(report, encoding="utf-8")
    return path


def write_notebook() -> Path:
    cells = [
        markdown_cell("# Credit Scoring Model With SHAP\n\nThis notebook reruns the project pipeline and displays the generated artifacts."),
        code_cell("from pathlib import Path\nfrom src.credit_scoring_pipeline import main\n\nartifacts = main()\nartifacts"),
        code_cell("import pandas as pd\npd.read_csv('outputs/model_metrics.csv')"),
        code_cell("pd.read_csv('outputs/business_sensitivity.csv')"),
        code_cell("pd.read_csv('outputs/shap_feature_importance.csv').head(10)"),
        markdown_cell("## Generated plots\n\nOpen the PNG files in `outputs/` for ROC, PR, calibration, and SHAP charts. The concise written summary is in `reports/credit_scoring_report.md`."),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = NOTEBOOK_DIR / "credit_scoring_shap_workflow.ipynb"
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return path


def write_report_notebook(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    sensitivity: pd.DataFrame,
    deciles: pd.DataFrame,
    shap_importance: pd.DataFrame,
    calibration_note: str,
    calibration_stats: dict[str, float],
    threshold: float,
) -> Path:
    best_row = metrics.loc[metrics["model"] == "final_gradient_boosting"].iloc[0]
    heuristic_row = metrics.loc[metrics["model"] == "heuristic_rule"].iloc[0]
    top_features = ", ".join(shap_importance["feature"].head(5).tolist())
    image_paths = [
        ("ROC-кривые", OUTPUT_DIR / "roc_curves.png"),
        ("Precision-recall кривые", OUTPUT_DIR / "precision_recall_curves.png"),
        ("Калибровка", OUTPUT_DIR / "calibration_curves.png"),
        ("SHAP global importance", OUTPUT_DIR / "shap_summary_bar.png"),
        ("SHAP beeswarm", OUTPUT_DIR / "shap_summary_beeswarm.png"),
        ("SHAP dependence: utilization", OUTPUT_DIR / "shap_dependence_RevolvingUtilizationOfUnsecuredLines.png"),
        ("SHAP dependence: 30-59 days past due", OUTPUT_DIR / "shap_dependence_NumberOfTime30-59DaysPastDueNotWorse.png"),
        ("SHAP dependence: 90+ days late", OUTPUT_DIR / "shap_dependence_NumberOfTimes90DaysLate.png"),
        ("Local SHAP: approved low risk", OUTPUT_DIR / "shap_local_approved_low_risk.png"),
        ("Local SHAP: rejected high risk", OUTPUT_DIR / "shap_local_rejected_high_risk.png"),
        ("Local SHAP: false positive", OUTPUT_DIR / "shap_local_false_positive.png"),
        ("Local SHAP: false negative", OUTPUT_DIR / "shap_local_false_negative.png"),
    ]
    cells: list[dict[str, Any]] = [
        markdown_cell(
            f"""# Отчет по модели кредитного скоринга

Этот notebook является отчетной версией: таблицы и графики уже встроены в файл, поэтому его можно открыть как самостоятельный аналитический отчет.

## Краткое резюме

Финальная модель — градиентный бустинг для прогноза `SeriousDlqin2yrs`. Порог **{threshold:.4f}** выбран на validation-выборке через минимизацию expected loss при FN:FP = 10:1.

На holdout test: ROC-AUC **{best_row['roc_auc']:.3f}**, PR-AUC **{best_row['pr_auc']:.3f}**, expected loss **{best_row['expected_loss']:.3f}**, approval rate **{best_row['approval_rate']:.1%}**, bad rate среди одобренных **{best_row['bad_rate_approved']:.1%}**.

Модель лучше эвристики по ranking-метрикам и expected loss: **{best_row['expected_loss']:.3f}** против **{heuristic_row['expected_loss']:.3f}**.
"""
        ),
        markdown_cell(
            f"""## Данные

- Архив: `{DATA_PATH}`
- Data dictionary: `{DATA_DICTIONARY_PATH}`
- Строк: {len(data):,}
- Target bad rate: {data[TARGET].mean():.2%}
- Пропуски: `MonthlyIncome` — {data['MonthlyIncome'].isna().mean():.1%}; `NumberOfDependents` — {data['NumberOfDependents'].isna().mean():.1%}
- Основные проблемы данных: возраст 0, экстремальные значения utilization/debt ratio/income, выбросы в счетчиках просрочек.
"""
        ),
        markdown_cell(
            "## Метрики моделей\n\n"
            "Главная ML-метрика — ROC-AUC; PR-AUC важна из-за редкого bad-класса. "
            "Главная бизнес-метрика — expected loss, потому что она учитывает стоимость ошибок после выбора порога.\n\n"
            + metrics.to_markdown(index=False, floatfmt=".4f")
        ),
    ]
    cells.extend(image_output_cell(title, path) for title, path in image_paths[:3])
    cells.extend(
        [
            markdown_cell("## Чувствительность бизнес-метрики\n\n" + sensitivity.to_markdown(index=False, floatfmt=".4f")),
            markdown_cell("## Скоринговые бэнды\n\n" + deciles.to_markdown(index=False, floatfmt=".4f")),
            markdown_cell(
                "## Калибровка\n\n"
                f"{calibration_note}. Brier statistics на validation:\n\n"
                f"```json\n{json.dumps(calibration_stats, indent=2)}\n```"
            ),
            markdown_cell(
                "## SHAP-интерпретация\n\n"
                f"Самые важные признаки: {top_features}.\n\n"
                + shap_importance.head(10).to_markdown(index=False, floatfmt=".4f")
            ),
        ]
    )
    cells.extend(image_output_cell(title, path) for title, path in image_paths[3:])
    cells.append(
        markdown_cell(
            """## Риски модели

### Data drift

Мониторить PSI, KS distance, missing-rate и outlier-rate по каждому признаку. Особое внимание: просрочки, utilization, income, debt ratio.

### Concept drift

Отслеживать realized default rate по score band, calibration curve, Brier score, ROC-AUC, PR-AUC, approval rate и bad rate на будущих размеченных окнах.

### Атаки и манипуляции

Риски: завышение дохода, временное снижение долговой нагрузки перед заявкой, синтетические личности, повторные заявки, adversarial-изменения управляемых признаков. Меры: верификация источников, fraud-признаки, velocity checks, мониторинг и ручной review пограничных решений.

### Регуляторные ограничения

Нужны explainability, adverse action reasons, документация порога, версионирование, audit trail и отдельная проверка proxy bias. Protected attributes отсутствуют, поэтому полноценный fairness-анализ на этих данных невозможен.

## Ограничения

Нет timestamp для temporal validation, protected attributes для fairness-тестов и exposure/LGD/EAD для денежной expected-loss модели. Cost matrix является бизнес-допущением.
"""
        )
    )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = NOTEBOOK_DIR / "credit_scoring_report_with_plots.ipynb"
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return path


def markdown_cell(source: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code_cell(source: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def image_output_cell(title: str, path: Path) -> dict[str, Any]:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [
            {
                "data": {
                    "image/png": encoded,
                    "text/plain": [f"<embedded image: {title}>"],
                },
                "metadata": {},
                "output_type": "display_data",
            }
        ],
        "source": [f"# {title}\n"],
    }


def main() -> dict[str, str]:
    ensure_dirs()
    data = load_training_data()
    validate_schema(data)

    data_quality = make_data_quality_report(data)
    data_quality.to_csv(OUTPUT_DIR / "data_quality_report.csv")

    split = make_splits(data)
    models = build_models()
    for model in models.values():
        model.fit(split.x_train, split.y_train)

    heuristic_val = heuristic_score(split.x_val)
    heuristic_test = heuristic_score(split.x_test)
    logistic_val = probability(models["logistic_regression"], split.x_val)
    logistic_test = probability(models["logistic_regression"], split.x_test)
    boosting_val_raw = probability(models["gradient_boosting"], split.x_val)

    final_model, calibration_note, calibration_stats = try_calibrate(models["gradient_boosting"], split)
    boosting_val = probability(final_model, split.x_val)
    boosting_test = probability(final_model, split.x_test)

    threshold, _ = find_best_threshold(split.y_val.to_numpy(), boosting_val, fn_cost=10.0, fp_cost=1.0)
    logistic_threshold, _ = find_best_threshold(split.y_val.to_numpy(), logistic_val, fn_cost=10.0, fp_cost=1.0)

    metrics = pd.DataFrame(
        [
            evaluate_classifier("heuristic_rule", split.y_test, heuristic_test, 0.5),
            evaluate_classifier("logistic_regression", split.y_test, logistic_test, logistic_threshold),
            evaluate_classifier("raw_gradient_boosting", split.y_test, probability(models["gradient_boosting"], split.x_test), threshold),
            evaluate_classifier("final_gradient_boosting", split.y_test, boosting_test, threshold),
        ]
    )
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)

    sensitivity = sensitivity_table(split.y_val, split.y_test, boosting_val, boosting_test)
    sensitivity.to_csv(OUTPUT_DIR / "business_sensitivity.csv", index=False)

    deciles = make_decile_table(split.y_test, boosting_test)
    deciles.to_csv(OUTPUT_DIR / "score_deciles.csv", index=False)

    plot_core_metrics(
        split.y_test,
        {
            "heuristic": heuristic_test,
            "logistic": logistic_test,
            "final boosting": boosting_test,
        },
    )
    shap_importance, _ = create_shap_outputs(models["gradient_boosting"], boosting_test, threshold, split)

    model_path = MODEL_DIR / "credit_scoring_final_model.joblib"
    joblib.dump(
        {
            "model": final_model,
            "raw_boosting_pipeline": models["gradient_boosting"],
            "threshold": threshold,
            "feature_descriptions": FEATURE_DESCRIPTIONS,
            "calibration_note": calibration_note,
            "calibration_stats": calibration_stats,
        },
        model_path,
    )

    report_path = write_report(
        data=data,
        metrics=metrics,
        sensitivity=sensitivity,
        deciles=deciles,
        shap_importance=shap_importance,
        calibration_note=calibration_note,
        calibration_stats=calibration_stats,
        threshold=threshold,
    )
    notebook_path = write_notebook()
    report_notebook_path = write_report_notebook(
        data=data,
        metrics=metrics,
        sensitivity=sensitivity,
        deciles=deciles,
        shap_importance=shap_importance,
        calibration_note=calibration_note,
        calibration_stats=calibration_stats,
        threshold=threshold,
    )

    artifacts = {
        "report": str(report_path),
        "notebook": str(notebook_path),
        "report_notebook": str(report_notebook_path),
        "model": str(model_path),
        "metrics": str(OUTPUT_DIR / "model_metrics.csv"),
        "data_quality": str(OUTPUT_DIR / "data_quality_report.csv"),
        "business_sensitivity": str(OUTPUT_DIR / "business_sensitivity.csv"),
        "score_deciles": str(OUTPUT_DIR / "score_deciles.csv"),
    }
    (OUTPUT_DIR / "artifacts.json").write_text(json.dumps(artifacts, indent=2), encoding="utf-8")
    print(json.dumps(artifacts, indent=2))
    return artifacts


if __name__ == "__main__":
    main()
