"""Evaluate saved A5 models on the untouched 2025 holdout."""

from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import schema as data_schema
from src.features import build as feature_builder
from src.features.build import build_features
from src.models.pit_lap import (
    A5_FEATURES,
    A5_TARGET_CLASSIFICATION,
    A5_TARGET_REGRESSION,
    _calculate_stint_medians,
    predict_baseline,
    split_by_season,
)

PROCESSED = ROOT / "data" / "processed"
LAPS_PATH = PROCESSED / "laps_clean.parquet"
PIT_LOSS_PATH = PROCESSED / "pit_loss.parquet"
FEATURES_PATH = PROCESSED / "race_state_features.parquet"
FEATURES_MANIFEST_PATH = PROCESSED / "race_state_features.json"
REGRESSOR_PATH = ROOT / "models" / "pit_lap_regressor.joblib"
CLASSIFIER_PATH = ROOT / "models" / "pit_lap_classifier.joblib"
SAVED_METRICS_PATH = ROOT / "reports" / "a5_metrics.csv"
OUTPUT_DIRECTORY = ROOT / "reports" / "a5_model_evaluation"
HOLDOUT_SEASON = 2025
TRAIN_SEASONS = (2023, 2024)
CLASSIFIER_THRESHOLD = 0.639
MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION = 10
MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION = 100
RACE_KEY_COLUMNS = ["season", "round", "race", "circuit", "driver", "lap_number"]
TARGET_LEAKAGE_COLUMNS = {
    A5_TARGET_REGRESSION,
    A5_TARGET_CLASSIFICATION,
    "pits_next_lap",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame) -> str:
    hashed_rows = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed_rows.tobytes()).hexdigest()


def _feature_code_signature() -> str:
    source_hashes = (
        _sha256(Path(feature_builder.__file__)),
        _sha256(Path(data_schema.__file__)),
    )
    return hashlib.sha256(":".join(source_hashes).encode("ascii")).hexdigest()


def _load_features() -> tuple[pd.DataFrame, str]:
    """Load a current precomputation, or use the unchanged feature builder."""
    for path in (LAPS_PATH, PIT_LOSS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required processed data not found: {path}")

    laps_hash = _sha256(LAPS_PATH)
    pit_loss_hash = _sha256(PIT_LOSS_PATH)
    feature_signature = _feature_code_signature()
    manifest_is_current = False

    if FEATURES_PATH.is_file() and FEATURES_MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        manifest_is_current = manifest == {
            "feature_build_signature": feature_signature,
            "format_version": 1,
            "laps_sha256": laps_hash,
            "pit_loss_sha256": pit_loss_hash,
        }

    if manifest_is_current:
        features = pd.read_parquet(FEATURES_PATH)
        feature_version = _sha256(FEATURES_PATH)
    else:
        laps = pd.read_parquet(LAPS_PATH)
        pit_loss = pd.read_parquet(PIT_LOSS_PATH)
        features = build_features(laps, pit_loss)
        feature_version = "built-from-current-source-files"

    return features, feature_version


def _baseline_predictions(
    training_data: pd.DataFrame,
    prediction_data: pd.DataFrame,
) -> pd.DataFrame:
    """Apply the requested unbounded median-stint formula with train-only fallback."""
    medians, global_median = _calculate_stint_medians(training_data)
    result = prediction_data.copy()
    lookup = pd.MultiIndex.from_frame(result[["circuit", "compound"]])
    circuit_compound_medians = medians.reindex(lookup).to_numpy(dtype=float)
    fallback = np.isnan(circuit_compound_medians)
    circuit_compound_medians[fallback] = global_median
    result["median_training_stint_length"] = circuit_compound_medians
    result["baseline_fallback_used"] = fallback
    result["baseline_predicted_laps"] = (
        circuit_compound_medians - result["tyre_age"].to_numpy(dtype=float)
    )
    return result


def _regressor_evaluation(
    training_data: pd.DataFrame,
    holdout_data: pd.DataFrame,
    regressor: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    valid = holdout_data.dropna(subset=[A5_TARGET_REGRESSION]).copy()
    if valid.empty:
        raise ValueError("The 2025 holdout has no known regression targets.")
    if valid[A5_FEATURES].shape[1] != len(A5_FEATURES):
        raise ValueError("The 2025 regression feature schema is incomplete.")

    valid["ml_predicted_laps"] = regressor.predict(valid[A5_FEATURES])
    valid = _baseline_predictions(training_data, valid)
    valid["ml_absolute_error"] = (
        valid[A5_TARGET_REGRESSION] - valid["ml_predicted_laps"]
    ).abs()
    valid["baseline_absolute_error"] = (
        valid[A5_TARGET_REGRESSION] - valid["baseline_predicted_laps"]
    ).abs()
    valid["project_a4_baseline_predicted_laps"] = predict_baseline(
        training_data,
        valid,
    )["baseline_predicted_laps"].to_numpy()
    valid["project_a4_baseline_absolute_error"] = (
        valid[A5_TARGET_REGRESSION]
        - valid["project_a4_baseline_predicted_laps"]
    ).abs()

    grouped = valid.groupby("circuit", dropna=False)
    by_circuit = grouped.agg(
        samples=(A5_TARGET_REGRESSION, "size"),
        ml_mae=("ml_absolute_error", "mean"),
        median_stint_baseline_mae=("baseline_absolute_error", "mean"),
        project_a4_baseline_mae=("project_a4_baseline_absolute_error", "mean"),
        unseen_circuit_compound_rows=("baseline_fallback_used", "sum"),
    ).reset_index()
    by_circuit["absolute_mae_improvement"] = (
        by_circuit["median_stint_baseline_mae"] - by_circuit["ml_mae"]
    )
    by_circuit["percentage_mae_improvement"] = (
        by_circuit["absolute_mae_improvement"]
        / by_circuit["median_stint_baseline_mae"]
        * 100
    )

    ml_mae = float(mean_absolute_error(valid[A5_TARGET_REGRESSION], valid["ml_predicted_laps"]))
    baseline_mae = float(
        mean_absolute_error(valid[A5_TARGET_REGRESSION], valid["baseline_predicted_laps"])
    )
    absolute_improvement = baseline_mae - ml_mae
    return (
        valid,
        by_circuit,
        {
            "samples": len(valid),
            "ml_mae": ml_mae,
            "median_stint_baseline_mae": baseline_mae,
            "absolute_mae_improvement": absolute_improvement,
            "percentage_mae_improvement": absolute_improvement / baseline_mae * 100,
            "project_a4_baseline_mae": float(
                mean_absolute_error(
                    valid[A5_TARGET_REGRESSION],
                    valid["project_a4_baseline_predicted_laps"],
                )
            ),
            "global_training_median_stint_length": float(
                _calculate_stint_medians(training_data)[1]
            ),
            "fallback_rows": int(valid["baseline_fallback_used"].sum()),
        },
    )


def _classifier_evaluation(
    holdout_data: pd.DataFrame,
    classifier: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    valid = holdout_data.dropna(subset=[A5_TARGET_CLASSIFICATION]).copy()
    if valid.empty:
        raise ValueError("The 2025 holdout has no known classification targets.")
    if valid[A5_FEATURES].shape[1] != len(A5_FEATURES):
        raise ValueError("The 2025 classification feature schema is incomplete.")

    positive_class_indices = np.flatnonzero(np.asarray(classifier.classes_) == 1)
    if len(positive_class_indices) != 1:
        raise ValueError("Saved classifier must contain exactly one positive class 1.")
    y_true = valid[A5_TARGET_CLASSIFICATION].astype(int).to_numpy()
    probabilities = classifier.predict_proba(valid[A5_FEATURES])[
        :, int(positive_class_indices[0])
    ]
    predictions = (probabilities >= CLASSIFIER_THRESHOLD).astype(int)
    valid["actual_pits_within_3"] = y_true
    valid["pit_probability"] = probabilities
    valid["threshold"] = CLASSIFIER_THRESHOLD
    valid["predicted_pits_within_3"] = predictions

    ap = float(average_precision_score(y_true, probabilities))
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, probabilities)
    trapezoidal_pr_auc = float(auc(recall_curve, precision_curve))
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "samples": len(valid),
        "positives": int(y_true.sum()),
        "negatives": int(len(y_true) - y_true.sum()),
        "positive_prevalence": float(y_true.mean()),
        "average_precision": ap,
        "trapezoidal_pr_auc": trapezoidal_pr_auc,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }

    circuit_rows: list[dict[str, Any]] = []
    for circuit, rows in valid.groupby("circuit", dropna=False):
        circuit_y = rows["actual_pits_within_3"].to_numpy(dtype=int)
        circuit_probabilities = rows["pit_probability"].to_numpy(dtype=float)
        circuit_predictions = rows["predicted_pits_within_3"].to_numpy(dtype=int)
        positives = int(circuit_y.sum())
        negatives = int(len(circuit_y) - positives)
        circuit_ap = (
            float(average_precision_score(circuit_y, circuit_probabilities))
            if positives and negatives
            else np.nan
        )
        circuit_rows.append(
            {
                "circuit": circuit,
                "samples": len(rows),
                "positives": positives,
                "negatives": negatives,
                "positive_prevalence": float(circuit_y.mean()),
                "pr_auc_average_precision": circuit_ap,
                "f1_at_0_639": float(
                    f1_score(circuit_y, circuit_predictions, zero_division=0)
                ),
                "precision_at_0_639": float(
                    precision_score(circuit_y, circuit_predictions, zero_division=0)
                ),
                "recall_at_0_639": float(
                    recall_score(circuit_y, circuit_predictions, zero_division=0)
                ),
                "small_sample_warning": (
                    positives < MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION
                    or len(rows) < MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION
                ),
            }
        )
    return valid, pd.DataFrame(circuit_rows), metrics


def _save_classifier_plots(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    confusion: tuple[int, int, int, int],
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    ap = average_precision_score(y_true, probabilities)
    prevalence = float(y_true.mean())
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot(recall, precision, label=f"Saved classifier (AP = {ap:.3f})")
    axis.axhline(prevalence, linestyle="--", color="gray", label=f"Prevalence = {prevalence:.3f}")
    axis.set(xlabel="Recall", ylabel="Precision", title="Pit within 3 laps · 2025 holdout")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIRECTORY / "classifier_precision_recall.png", dpi=160)
    plt.close(figure)

    tn, fp, fn, tp = confusion
    matrix = np.array([[tn, fp], [fn, tp]])
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Samples")
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No pit", "Pit"],
        yticklabels=["No pit", "Pit"],
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Confusion matrix · threshold {CLASSIFIER_THRESHOLD:.3f}",
    )
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIRECTORY / "classifier_confusion_matrix.png", dpi=160)
    plt.close(figure)


def _saved_metric(model_name: str, metric_name: str) -> float | None:
    if not SAVED_METRICS_PATH.is_file():
        return None
    saved = pd.read_csv(SAVED_METRICS_PATH)
    matches = saved.loc[
        saved["model"].eq(model_name) & saved["metric"].eq(metric_name),
        "value",
    ]
    return None if matches.empty else float(matches.iloc[-1])


def _metric_comparison_lines(
    reproduced: dict[str, float],
) -> list[str]:
    checks = [
        ("A5 XGBoost regressor", "MAE", "ml_mae"),
        ("A5 XGBoost classifier", "PR-AUC", "average_precision"),
        ("A5 XGBoost classifier", "F1", "f1"),
        ("A5 XGBoost classifier", "Selected threshold", "threshold"),
    ]
    lines = []
    for model_name, metric_name, key in checks:
        saved_value = _saved_metric(model_name, metric_name)
        if saved_value is None:
            lines.append(f"- `{model_name}` {metric_name}: no saved metric found.")
            continue
        difference = reproduced[key] - saved_value
        lines.append(
            f"- `{model_name}` {metric_name}: saved `{saved_value:.6f}`, "
            f"reproduced `{reproduced[key]:.6f}`, "
            f"difference `{difference:+.6f}`."
        )
    saved_baseline = _saved_metric("A4 baseline", "MAE")
    if saved_baseline is not None:
        lines.append(
            "- A4 baseline MAE: saved "
            f"`{saved_baseline:.6f}`, reproduced with the project's "
            f"non-negative clamp `{reproduced['project_a4_baseline_mae']:.6f}`."
        )
    return lines


def _markdown_table(frame: pd.DataFrame, columns: list[str], limit: int | None = None) -> str:
    shown = frame.loc[:, columns]
    if limit is not None:
        shown = shown.head(limit)
    values = [
        [
            f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value)
            for value in row
        ]
        for row in shown.itertuples(index=False, name=None)
    ]
    widths = [
        max(len(str(column)), *(len(row[index]) for row in values))
        for index, column in enumerate(columns)
    ]
    header = "| " + " | ".join(
        str(column).ljust(widths[index])
        for index, column in enumerate(columns)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(
            value.ljust(widths[index])
            for index, value in enumerate(row)
        ) + " |"
        for row in values
    ]
    return "\n".join([header, separator, *body])


def _model_configuration(pipeline: Any) -> dict[str, Any]:
    estimator = pipeline.named_steps["model"]
    parameters = estimator.get_params()
    keys = (
        "objective",
        "eval_metric",
        "n_estimators",
        "max_depth",
        "learning_rate",
        "scale_pos_weight",
        "random_state",
    )
    return {
        "estimator": type(estimator).__name__,
        "parameters": {key: parameters.get(key) for key in keys},
    }


def main() -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for path in (REGRESSOR_PATH, CLASSIFIER_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Saved A5 model not found: {path}")

    pre_evaluation_hashes = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in (
            LAPS_PATH,
            PIT_LOSS_PATH,
            REGRESSOR_PATH,
            CLASSIFIER_PATH,
            FEATURES_PATH,
            FEATURES_MANIFEST_PATH,
        )
        if path.is_file()
    }
    features, feature_version = _load_features()
    required_features = set(A5_FEATURES)
    missing_features = required_features.difference(features.columns)
    if missing_features:
        raise ValueError(f"Feature data is missing A5 predictors: {sorted(missing_features)}")
    leaked_features = required_features.intersection(TARGET_LEAKAGE_COLUMNS)
    if leaked_features:
        raise RuntimeError(f"Target leakage in A5 predictors: {sorted(leaked_features)}")
    if features.duplicated(["season", "round", "race", "driver", "lap_number"]).any():
        raise ValueError("Feature data contains duplicate driver-lap rows.")

    training_data, holdout_data = split_by_season(
        features,
        train_seasons=TRAIN_SEASONS,
        test_season=HOLDOUT_SEASON,
    )
    holdout_hash_before_predictions = _frame_sha256(holdout_data)
    regressor = joblib.load(REGRESSOR_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    if not hasattr(regressor, "predict") or not hasattr(classifier, "predict_proba"):
        raise TypeError("Saved artifacts do not expose the expected prediction methods.")

    reg_predictions, regressor_by_circuit, reg_metrics = _regressor_evaluation(
        training_data,
        holdout_data,
        regressor,
    )
    class_predictions, classifier_by_circuit, class_metrics = _classifier_evaluation(
        holdout_data,
        classifier,
    )
    class_metrics["threshold"] = CLASSIFIER_THRESHOLD

    regression_prediction_columns = [
        *RACE_KEY_COLUMNS,
        "compound",
        "tyre_age",
        A5_TARGET_REGRESSION,
        "ml_predicted_laps",
        "ml_absolute_error",
        "median_training_stint_length",
        "baseline_fallback_used",
        "baseline_predicted_laps",
        "baseline_absolute_error",
        "project_a4_baseline_predicted_laps",
        "project_a4_baseline_absolute_error",
    ]
    classifier_prediction_columns = [
        *RACE_KEY_COLUMNS,
        "actual_pits_within_3",
        "pit_probability",
        "threshold",
        "predicted_pits_within_3",
    ]
    reg_predictions[regression_prediction_columns].to_csv(
        OUTPUT_DIRECTORY / "regressor_predictions.csv",
        index=False,
    )
    class_predictions[classifier_prediction_columns].to_csv(
        OUTPUT_DIRECTORY / "classifier_predictions.csv",
        index=False,
    )
    regressor_by_circuit.to_csv(OUTPUT_DIRECTORY / "regressor_by_circuit.csv", index=False)
    classifier_by_circuit.to_csv(OUTPUT_DIRECTORY / "classifier_by_circuit.csv", index=False)
    _save_classifier_plots(
        class_predictions["actual_pits_within_3"].to_numpy(dtype=int),
        class_predictions["pit_probability"].to_numpy(dtype=float),
        (
            class_metrics["true_negative"],
            class_metrics["false_positive"],
            class_metrics["false_negative"],
            class_metrics["true_positive"],
        ),
    )

    regressors_ranked = regressor_by_circuit.sort_values(
        "percentage_mae_improvement",
        ascending=False,
    )
    classifier_reliable = classifier_by_circuit.loc[
        ~classifier_by_circuit["small_sample_warning"]
        & classifier_by_circuit["pr_auc_average_precision"].notna()
    ]
    classifier_ranked = classifier_reliable.sort_values(
        "pr_auc_average_precision",
        ascending=False,
    )
    weak_classifier = classifier_ranked.sort_values(
        "pr_auc_average_precision",
        ascending=True,
    )
    holdout_hash = _frame_sha256(holdout_data)
    holdout_unchanged = holdout_hash_before_predictions == holdout_hash
    regressor_configuration = _model_configuration(regressor)
    classifier_configuration = _model_configuration(classifier)
    source_rows = len(pd.read_parquet(LAPS_PATH))
    saved_metrics = {
        "ml_mae": reg_metrics["ml_mae"],
        "average_precision": class_metrics["average_precision"],
        "f1": class_metrics["f1"],
        "threshold": CLASSIFIER_THRESHOLD,
        "project_a4_baseline_mae": reg_metrics["project_a4_baseline_mae"],
    }
    post_evaluation_hashes = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in (
            LAPS_PATH,
            PIT_LOSS_PATH,
            REGRESSOR_PATH,
            CLASSIFIER_PATH,
            FEATURES_PATH,
            FEATURES_MANIFEST_PATH,
        )
        if path.is_file()
    }
    unchanged_inputs = pre_evaluation_hashes == post_evaluation_hashes

    summary = f"""# A5 model evaluation

- Evaluation date: {date.today().isoformat()}
- Models: `{REGRESSOR_PATH.name}` and `{CLASSIFIER_PATH.name}` (loaded read-only with `joblib`; no fitting or saving).
- Training seasons: {", ".join(map(str, TRAIN_SEASONS))}; independent holdout: {HOLDOUT_SEASON}.
- Clean lap dataset: `{LAPS_PATH.relative_to(ROOT)}`; rows: {source_rows}; SHA-256: `{pre_evaluation_hashes[str(LAPS_PATH.relative_to(ROOT))]}`.
- Pit-loss dataset: `{PIT_LOSS_PATH.relative_to(ROOT)}`; SHA-256: `{pre_evaluation_hashes[str(PIT_LOSS_PATH.relative_to(ROOT))]}`.
- Feature source: `{feature_version}`; rows: {len(features)}; columns: {len(features.columns)}.
- Season split rows: training `{len(training_data)}`; holdout `{len(holdout_data)}`.
- Holdout feature-frame digest: `{holdout_hash}`.
- Model SHA-256: regressor `{pre_evaluation_hashes[str(REGRESSOR_PATH.relative_to(ROOT))]}`; classifier `{pre_evaluation_hashes[str(CLASSIFIER_PATH.relative_to(ROOT))]}`.
- Read-only source/model integrity check after evaluation: **{"passed" if unchanged_inputs else "FAILED"}**.
- 2025 holdout frame hash before/after predictions: `{holdout_hash_before_predictions}` / `{holdout_hash}` (**{"unchanged" if holdout_unchanged else "CHANGED"}**).

## Training implementation verified from source and saved artifacts

- Regression target: `{A5_TARGET_REGRESSION}`, the number of laps until the next future in-lap; rows without a known future in-lap have a missing regression target and are excluded from regression training/evaluation.
- Classification target: `{A5_TARGET_CLASSIFICATION}`, true when the next in-lap is no more than three laps away.
- Exact A5 input columns ({len(A5_FEATURES)}): `{", ".join(A5_FEATURES)}`. Regression/classification targets and `pits_next_lap` are not model inputs.
- Preprocessing: numeric median imputation; categorical most-frequent imputation followed by one-hot encoding (`handle_unknown="ignore"`).
- Saved regressor: {regressor_configuration["estimator"]}; parameters `{json.dumps(regressor_configuration["parameters"], sort_keys=True)}`.
- Saved classifier: {classifier_configuration["estimator"]}; parameters `{json.dumps(classifier_configuration["parameters"], sort_keys=True)}`.
- Training/validation within 2023–2024: five-fold `GroupKFold` by race. Regression parameters selected by mean fold MAE; classifier parameters selected by mean fold average precision. The classifier threshold is selected by maximum F1 on training out-of-fold predictions.

## Reproducible command and methodology

Run from the repository root with `python -m scripts.evaluate_a5`. The script
uses the persisted race-state Parquet only when its input-data and feature-code
manifest matches; otherwise it rebuilds features using the existing
`build_features` implementation without changing the saved artifact or models.
The evaluation uses `split_by_season`: 2023–2024 training rows and 2025 holdout
rows. It evaluates exactly rows with non-null targets, as the original A5
training/evaluation code did. The fitted preprocessing pipelines impute missing
predictors; this evaluation does not drop rows for missing predictor values.

The regressor predicts `{A5_TARGET_REGRESSION}`. The requested baseline uses
completed-stint medians grouped by circuit and compound, calculated only from
2023–2024, then subtracts current tyre age without clipping the result. Unseen
circuit/compound combinations fall back to the global median completed stint
length from those training seasons. The table also includes the project's
original A4 baseline, which uses the same training-only medians but clips
predicted remaining laps at zero.

The classifier predicts `{A5_TARGET_CLASSIFICATION}`. The reported PR-AUC
matches project code's `average_precision_score`; trapezoidal area under the
precision-recall curve is reported separately. Threshold metrics use the
existing saved threshold `{CLASSIFIER_THRESHOLD:.3f}`. The training code
documents selecting this threshold by maximum F1 on race-grouped out-of-fold
predictions from 2023–2024; no 2025 label was used to select it. The threshold
is present in `{SAVED_METRICS_PATH.relative_to(ROOT)}`, not embedded in either
model artifact.

## Reproduced saved metrics

{chr(10).join(_metric_comparison_lines(saved_metrics))}

The saved summary is in `reports/a5_metrics.csv`. The regressor's previously
reported MAE of 6.483 and classifier PR-AUC/F1 of 0.191/0.280 are confirmed
only if their reproduced values in the comparison above match within rounding.

## Regressor results

- Evaluated rows: **{reg_metrics["samples"]}**
- ML MAE: **{reg_metrics["ml_mae"]:.4f} laps**
- Requested median-stint baseline MAE: **{reg_metrics["median_stint_baseline_mae"]:.4f} laps**
- Absolute MAE improvement (baseline − ML): **{reg_metrics["absolute_mae_improvement"]:.4f} laps**
- Relative MAE improvement: **{reg_metrics["percentage_mae_improvement"]:.2f}%**
- Project A4 non-negative baseline MAE: **{reg_metrics["project_a4_baseline_mae"]:.4f} laps**
- Rows using global training-only baseline fallback: **{reg_metrics["fallback_rows"]}**
- Global median completed training stint length used for fallback: **{reg_metrics["global_training_median_stint_length"]:.2f} laps**

{_markdown_table(regressors_ranked, ["circuit", "samples", "ml_mae", "median_stint_baseline_mae", "project_a4_baseline_mae", "absolute_mae_improvement", "percentage_mae_improvement", "unseen_circuit_compound_rows"])}

## Classifier results

- Evaluated rows: **{class_metrics["samples"]}** ({class_metrics["positives"]} positive; {class_metrics["negatives"]} negative)
- Positive-class prevalence: **{class_metrics["positive_prevalence"]:.4f}**
- Average precision (project PR-AUC): **{class_metrics["average_precision"]:.4f}**
- Trapezoidal PR-AUC: **{class_metrics["trapezoidal_pr_auc"]:.4f}**
- ROC-AUC: **{class_metrics["roc_auc"]:.4f}**
- Precision / recall / F1 at threshold {CLASSIFIER_THRESHOLD:.3f}: **{class_metrics["precision"]:.4f} / {class_metrics["recall"]:.4f} / {class_metrics["f1"]:.4f}**
- Confusion matrix (rows = actual `[no pit, pit]`; columns = predicted `[no pit, pit]`): `[[{class_metrics["true_negative"]}, {class_metrics["false_positive"]}], [{class_metrics["false_negative"]}, {class_metrics["true_positive"]}]]`

![2025 holdout precision-recall curve](classifier_precision_recall.png)

![Confusion matrix at the saved threshold](classifier_confusion_matrix.png)

## Classifier by circuit

Circuit results are flagged as small-sample when there are fewer than
{MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION} positives or fewer than
{MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION} total examples. Such values are
descriptive only and should not be treated as reliable circuit rankings.

{_markdown_table(classifier_by_circuit.sort_values("pr_auc_average_precision", ascending=False, na_position="last"), ["circuit", "samples", "positives", "positive_prevalence", "pr_auc_average_precision", "f1_at_0_639", "precision_at_0_639", "recall_at_0_639", "small_sample_warning"])}

## Leakage and evaluation integrity audit

- **Temporal split:** passed; train years are 2023–2024 and holdout year is 2025, using `split_by_season`, not a random lap-level split.
- **Training baseline isolation:** passed; stint medians and the global fallback are calculated from training rows only.
- **Holdout labels for selection:** no use found; grid search and threshold selection in `src/models/pit_lap.py` use race-grouped training CV/OOF only. This evaluator applies the saved threshold and does not choose a new one.
- **Future-derived features:** A3 target columns (`laps_to_next_pit`, `pits_within_3`, `pits_next_lap`) use future pit events by design and are excluded from `A5_FEATURES`. Predictors such as rolling pace, degradation slope, cumulative time, gaps, and undercut threat are computed through the current lap. `race_progress` uses the full race's maximum lap, but is not an A5 model input.
- **Target leakage in predictors:** passed; input feature list contains no A5 target columns.
- **Holdout row filtering:** passed; regression and classification each use their respective non-null target rows from exactly the season-2025 feature frame. Missing predictors are retained and imputed by the saved pipelines, as during training.
- **Saved artifacts:** passed; predictions use the two existing joblib artifacts. No model was trained, overwritten, or modified during this evaluation.

## Circuit interpretation

"""
    if not regressors_ranked.empty:
        best_reg = regressors_ranked.iloc[0]
        worst_reg = regressors_ranked.iloc[-1]
        summary += (
            f"- Regressor: strongest relative baseline improvement is "
            f"`{best_reg['circuit']}` ({best_reg['percentage_mae_improvement']:.2f}%, "
            f"n={int(best_reg['samples'])}); weakest is `{worst_reg['circuit']}` "
            f"({worst_reg['percentage_mae_improvement']:.2f}%, n={int(worst_reg['samples'])}).\n"
        )
    if not classifier_ranked.empty:
        best_class = classifier_ranked.iloc[0]
        worst_class = weak_classifier.iloc[0]
        summary += (
            f"- Classifier (excluding flagged small samples): highest AP is "
            f"`{best_class['circuit']}` ({best_class['pr_auc_average_precision']:.4f}, "
            f"n={int(best_class['samples'])}, positives={int(best_class['positives'])}); "
            f"lowest AP is `{worst_class['circuit']}` "
            f"({worst_class['pr_auc_average_precision']:.4f}, "
            f"n={int(worst_class['samples'])}, positives={int(worst_class['positives'])}).\n"
        )
    if classifier_ranked.empty:
        summary += "- No circuit meets the documented minimum sample thresholds; circuit ranking is not reliable.\n"
    summary += """
## Limitations and next steps

- This is one independent season of observed team behaviour; season, regulation, and circuit changes can shift the data distribution.
- Pit timing is a noisy behavioural target rather than an optimal strategy label. `laps_to_next_pit` is unavailable when no later in-lap is observed, so the regressor's evaluated subset is selected by having an observed future stop.
- Laps within the same race/driver are correlated. The season holdout protects against random-lap leakage, but confidence intervals should use race-level resampling rather than treating every lap as independent.
- The classifier threshold is stored in the metrics report rather than alongside the model artifact; deployments must keep the threshold and model version paired.
- The simple baseline uses completed historical stints; unseen circuit/compound pairs fall back to a global training median. It cannot condition on race state or strategy context.

Recommended next steps: evaluate additional untouched seasons when available, add race-clustered uncertainty intervals and calibration analysis, retain an explicit model/threshold/data manifest with each artifact, and compare against richer training-only baselines before changing model architecture.

## Generated files

- `regressor_predictions.csv`
- `classifier_predictions.csv`
- `regressor_by_circuit.csv`
- `classifier_by_circuit.csv`
- `classifier_precision_recall.png`
- `classifier_confusion_matrix.png`
"""
    (OUTPUT_DIRECTORY / "evaluation_summary.md").write_text(
        summary,
        encoding="utf-8",
    )
    if not unchanged_inputs or not holdout_unchanged:
        raise RuntimeError(
            "A source dataset, feature artifact, trained model, or holdout "
            "frame changed during evaluation."
        )
    print(
        "A5 evaluation complete: "
        f"regression MAE {reg_metrics['ml_mae']:.4f} "
        f"(median-stint baseline {reg_metrics['median_stint_baseline_mae']:.4f}); "
        f"classifier AP {class_metrics['average_precision']:.4f} "
        f"(prevalence {class_metrics['positive_prevalence']:.4f}), "
        f"F1 {class_metrics['f1']:.4f}. "
        f"Report: {OUTPUT_DIRECTORY / 'evaluation_summary.md'}"
    )


if __name__ == "__main__":
    main()
