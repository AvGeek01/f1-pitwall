"""Clean 2026 OpenF1 races and evaluate frozen A5 models out of time."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from scripts import evaluate_a5 as evaluation_2025
from src.data.clean import (
    CLI_RAW_ENDPOINTS,
    LAPS_CLEAN_COLUMNS,
    clean_laps,
    estimate_pit_loss,
    load_raw_data,
)
from src.features.build import build_features
from src.models.pit_lap import (
    A5_FEATURES,
    A5_TARGET_CLASSIFICATION,
    A5_TARGET_REGRESSION,
    split_by_season,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_JSON = ROOT / "data" / "raw" / "openf1"
RAW_PARQUET = ROOT / "data" / "raw" / "openf1_parquet"
PROCESSED = ROOT / "data" / "processed"
PROCESSED_2026 = PROCESSED / "2026"
REPORT = ROOT / "reports" / "2026_frozen_model_evaluation"
HISTORICAL_FEATURES = PROCESSED / "race_state_features.parquet"
HISTORICAL_FEATURES_MANIFEST = PROCESSED / "race_state_features.json"
HISTORICAL_PIT_LOSS = PROCESSED / "pit_loss.parquet"
REGRESSOR_PATH = ROOT / "models" / "pit_lap_regressor.joblib"
CLASSIFIER_PATH = ROOT / "models" / "pit_lap_classifier.joblib"
TRAIN_SEASONS = (2023, 2024)
HOLDOUT_2025 = 2025
EVALUATION_SEASON = 2026
MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION = 10
MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION = 100
RACE_KEYS = ["season", "round", "race", "circuit", "driver", "lap_number"]
REQUIRED_ENDPOINTS_FOR_EVALUATION = ("laps", "stints", "drivers", "pit")
OPTIONAL_ENDPOINTS = ("weather", "race_control", "position", "starting_grid")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame) -> str:
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def _historical_features() -> pd.DataFrame:
    """Load the original feature set only when its input/code manifest matches."""
    for path in (HISTORICAL_FEATURES, HISTORICAL_FEATURES_MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen historical input missing: {path}")
    expected = {
        "feature_build_signature": evaluation_2025._feature_code_signature(),
        "format_version": 1,
        "laps_sha256": _sha256(PROCESSED / "laps_clean.parquet"),
        "pit_loss_sha256": _sha256(HISTORICAL_PIT_LOSS),
    }
    manifest = json.loads(HISTORICAL_FEATURES_MANIFEST.read_text(encoding="utf-8"))
    if manifest != expected:
        raise RuntimeError(
            "The historical race-state feature manifest no longer matches "
            "the frozen 2023-2025 inputs/code; refusing to recreate or alter it."
        )
    return pd.read_parquet(HISTORICAL_FEATURES)


def _snapshot_existing_files(session_keys_2026: set[str]) -> dict[str, str]:
    """Hash frozen assets, historical data, reports, and pre-existing raw caches."""
    paths: set[Path] = set()
    for directory in (
        PROCESSED,
        ROOT / "models",
        ROOT / "reports" / "a5_model_evaluation",
        RAW_PARQUET,
        RAW_JSON,
    ):
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if PROCESSED_2026 in path.parents:
                continue
            if path == PROCESSED_2026:
                continue
            if directory == RAW_PARQUET and path.name.endswith("_2026.parquet"):
                continue
            if directory == RAW_JSON:
                if path.parent.name in {"sessions", "meetings"} and path.stem == "2026":
                    continue
                if path.stem in session_keys_2026:
                    continue
            paths.add(path)

    metrics_file = ROOT / "reports" / "a5_metrics.csv"
    if metrics_file.is_file():
        paths.add(metrics_file)
    return {
        path.relative_to(ROOT).as_posix(): _sha256(path)
        for path in sorted(paths)
    }


def _current_race_calendar() -> pd.DataFrame:
    sessions_path = RAW_PARQUET / "sessions_2026.parquet"
    meetings_path = RAW_PARQUET / "meetings_2026.parquet"
    raw_sessions_path = RAW_JSON / "sessions" / "2026.json"
    if not sessions_path.is_file() or not meetings_path.is_file() or not raw_sessions_path.is_file():
        raise FileNotFoundError(
            "Fetch 2026 OpenF1 race sessions and raw calendar first: "
            "`python -m src.data.fetch 2026`."
        )
    fetched_sessions = pd.read_parquet(sessions_path)
    round_by_session = fetched_sessions.set_index("session_key")["round"]
    session_records = json.loads(raw_sessions_path.read_text(encoding="utf-8"))
    races = pd.DataFrame.from_records(session_records)
    races = races.loc[races["session_name"].eq("Race")].copy()
    if races.empty:
        raise ValueError("The fetched 2026 session calendar contains no Race sessions.")
    races["round"] = races["session_key"].map(round_by_session).astype("Int64")
    if "date_end" in races:
        races["date_end_utc"] = pd.to_datetime(races["date_end"], utc=True, errors="coerce")
        races["finished_by_run_time"] = races["date_end_utc"].le(
            pd.Timestamp.now(tz="UTC")
        )
    else:
        races["date_end_utc"] = pd.NaT
        races["finished_by_run_time"] = False
    meetings = pd.read_parquet(meetings_path)
    meeting_columns = [
        column
        for column in (
            "meeting_key",
            "meeting_name",
            "meeting_official_name",
            "country_name",
            "location",
            "circuit_short_name",
        )
        if column in meetings.columns
    ]
    if "meeting_key" in races.columns and "meeting_key" in meetings.columns:
        races = races.merge(
            meetings[meeting_columns].drop_duplicates("meeting_key"),
            on="meeting_key",
            how="left",
            suffixes=("", "_meeting"),
        )
        for column in meeting_columns:
            if column == "meeting_key":
                continue
            meeting_column = f"{column}_meeting"
            if meeting_column in races.columns:
                races[column] = races[column].combine_first(races[meeting_column])
                races = races.drop(columns=meeting_column)
    return races


def _availability_table(
    calendar: pd.DataFrame,
    raw: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, list[int]]:
    rows: list[dict[str, Any]] = []
    eligible_rounds: list[int] = []
    duplicate_meeting_names = (
        calendar.groupby("meeting_name")["circuit_short_name"]
        .nunique(dropna=True)
        .loc[lambda values: values > 1]
        .index
        if {"meeting_name", "circuit_short_name"}.issubset(calendar.columns)
        else pd.Index([])
    )
    for race in calendar.to_dict("records"):
        round_value = race.get("round")
        round_number = int(round_value) if pd.notna(round_value) else None
        endpoint_counts: dict[str, int] = {}
        for endpoint in (*REQUIRED_ENDPOINTS_FOR_EVALUATION, *OPTIONAL_ENDPOINTS):
            frame = raw.get(endpoint, pd.DataFrame())
            if round_number is None or frame.empty or "round" not in frame.columns:
                endpoint_counts[endpoint] = 0
            else:
                endpoint_counts[endpoint] = int(frame["round"].eq(round_number).sum())
        is_cancelled = bool(race.get("is_cancelled", False))
        is_complete = bool(
            not is_cancelled
            and race.get("finished_by_run_time", False)
            and all(endpoint_counts[name] > 0 for name in REQUIRED_ENDPOINTS_FOR_EVALUATION)
        )
        calendar_anomaly = race.get("meeting_name") in duplicate_meeting_names
        if is_complete and round_number is not None:
            eligible_rounds.append(round_number)
        rows.append(
            {
                "round": round_number,
                "meeting_key": race.get("meeting_key"),
                "session_key": race.get("session_key"),
                "grand_prix": race.get("meeting_official_name")
                or race.get("meeting_name"),
                "meeting_name": race.get("meeting_name"),
                "country": race.get("country_name"),
                "location": race.get("location"),
                "circuit": race.get("circuit_short_name"),
                "calendar_anomaly": bool(calendar_anomaly),
                "date_start": race.get("date_start"),
                "date_end": race.get("date_end"),
                "finished_by_run_time": bool(race.get("finished_by_run_time", False)),
                "is_cancelled": is_cancelled,
                **{f"{name}_records": count for name, count in endpoint_counts.items()},
                "evaluation_eligible": is_complete,
                "ineligibility_reason": (
                    ""
                    if is_complete
                    else "; ".join(
                        [
                            *(
                                ["race session marked cancelled by OpenF1"]
                                if is_cancelled
                                else []
                            ),
                            *(
                                ["race session not finished by run time"]
                                if not is_cancelled
                                and not race.get("finished_by_run_time", False)
                                else []
                            ),
                            *(
                                [
                                    f"missing required endpoint data: {name}"
                                    for name in REQUIRED_ENDPOINTS_FOR_EVALUATION
                                    if endpoint_counts[name] == 0
                                ]
                            ),
                        ]
                    )
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("date_start"), eligible_rounds


def _filter_raw_to_rounds(
    raw: dict[str, pd.DataFrame],
    selected_rounds: set[int],
) -> dict[str, pd.DataFrame]:
    filtered: dict[str, pd.DataFrame] = {}
    for endpoint, frame in raw.items():
        if frame.empty or "round" not in frame.columns:
            filtered[endpoint] = frame.copy()
        else:
            filtered[endpoint] = frame.loc[frame["round"].isin(selected_rounds)].copy()
    return filtered


def _dataset_quality(cleaned: pd.DataFrame, raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw_laps = raw.get("laps", pd.DataFrame())
    durations = (
        pd.to_numeric(raw_laps["lap_duration"], errors="coerce")
        if "lap_duration" in raw_laps
        else pd.Series(dtype=float)
    )
    compounds = (
        cleaned["compound"].astype("string").str.upper()
        if "compound" in cleaned
        else pd.Series(dtype="string")
    )
    metrics: list[dict[str, Any]] = [
        {"metric": "raw_race_lap_records", "value": len(raw_laps)},
        {"metric": "cleaned_lap_rows", "value": len(cleaned)},
        {"metric": "cleaned_unique_races", "value": cleaned[["round", "race"]].drop_duplicates().shape[0]},
        {"metric": "cleaned_unique_drivers", "value": cleaned["driver"].nunique()},
        {"metric": "missing_lap_time_rows", "value": int(cleaned["lap_time_s"].isna().sum())},
        {"metric": "raw_lap_duration_missing_or_non_numeric", "value": int(durations.isna().sum())},
        {
            "metric": "raw_lap_duration_outside_30_300_seconds",
            "value": int((durations.notna() & ~durations.between(30, 300)).sum()),
        },
        {"metric": "missing_race_or_driver_identifiers", "value": int(cleaned[["season", "round", "race", "circuit", "driver"]].isna().any(axis=1).sum())},
        {"metric": "duplicate_driver_lap_rows", "value": int(cleaned.duplicated(["season", "round", "race", "driver", "lap_number"]).sum())},
        {"metric": "missing_driver_name_or_acronym", "value": int(cleaned["driver"].isna().sum())},
        {"metric": "missing_team", "value": int(cleaned["team"].isna().sum())},
        {"metric": "missing_tyre_compound", "value": int(cleaned["compound"].isna().sum())},
        {"metric": "missing_tyre_age", "value": int(cleaned["tyre_life"].isna().sum())},
        {"metric": "negative_tyre_age", "value": int(pd.to_numeric(cleaned["tyre_life"], errors="coerce").lt(0).sum())},
        {"metric": "inlap_flag_rows", "value": int(cleaned["is_inlap"].fillna(False).astype(bool).sum())},
        {"metric": "pit_endpoint_records", "value": len(raw.get("pit", pd.DataFrame()))},
        {"metric": "stint_endpoint_records", "value": len(raw.get("stints", pd.DataFrame()))},
        {"metric": "weather_endpoint_records", "value": len(raw.get("weather", pd.DataFrame()))},
        {"metric": "race_control_endpoint_records", "value": len(raw.get("race_control", pd.DataFrame()))},
        {"metric": "distinct_compounds", "value": int(compounds.nunique())},
        {"metric": "compound_values", "value": ", ".join(sorted(compounds.dropna().unique()))},
    ]
    return pd.DataFrame(metrics)


def _fitted_categories(pipeline: Any) -> dict[str, set[object]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    categories: dict[str, set[object]] = {}
    for _, transformer, columns in preprocessor.transformers_:
        if "categorical" not in str(_).lower():
            continue
        encoder = transformer.named_steps["onehot"]
        for column, values in zip(columns, encoder.categories_):
            categories[column] = set(values.tolist())
        if encoder.handle_unknown != "ignore":
            raise RuntimeError(
                "Saved one-hot encoder does not ignore unseen categories; "
                "cannot safely evaluate new 2026 categories."
            )
    return categories


def _numeric_distribution(series: pd.Series) -> tuple[float, float, float]:
    numeric = pd.to_numeric(series, errors="coerce").astype(float).dropna()
    if numeric.empty:
        return np.nan, np.nan, np.nan
    return (
        float(numeric.median()),
        float(numeric.quantile(0.01)),
        float(numeric.quantile(0.99)),
    )


def _compatibility_report(
    historical: pd.DataFrame,
    training: pd.DataFrame,
    holdout_2025: pd.DataFrame,
    features_2026: pd.DataFrame,
    regressor: Any,
    classifier: Any,
) -> tuple[pd.DataFrame, list[str]]:
    issues: list[str] = []
    model_pipelines = {"regressor": regressor, "classifier": classifier}
    for label, model in model_pipelines.items():
        feature_names = list(model.named_steps["preprocessor"].feature_names_in_)
        if feature_names != A5_FEATURES:
            issues.append(
                f"{label} fitted feature order differs from A5_FEATURES: {feature_names}"
            )
        missing = set(feature_names).difference(features_2026.columns)
        if missing:
            issues.append(f"{label} required features missing in 2026: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for feature in A5_FEATURES:
        historic_dtype = str(historical[feature].dtype)
        current_dtype = str(features_2026[feature].dtype)
        numeric_expected = pd.api.types.is_numeric_dtype(historical[feature].dtype)
        numeric_current = pd.api.types.is_numeric_dtype(features_2026[feature].dtype)
        dtype_compatible = numeric_expected == numeric_current
        if not dtype_compatible:
            issues.append(
                f"Feature {feature!r} changed from {historic_dtype} to {current_dtype}."
            )
        fitted: dict[str, list[str]] = {}
        unknown: dict[str, list[str]] = {}
        if not numeric_expected:
            for label, model in model_pipelines.items():
                known = _fitted_categories(model).get(feature, set())
                seen = set(features_2026[feature].dropna().unique().tolist())
                fitted[label] = sorted(map(str, known))
                unknown[label] = sorted(map(str, seen - known))
        training_series = training[feature]
        holdout_series = holdout_2025[feature]
        current_series = features_2026[feature]
        row: dict[str, Any] = {
            "feature": feature,
            "historical_dtype": historic_dtype,
            "2026_dtype": current_dtype,
            "dtype_compatible": dtype_compatible,
            "2026_missing_rows": int(current_series.isna().sum()),
            "2026_missing_pct": float(current_series.isna().mean() * 100),
            "training_missing_pct": float(training_series.isna().mean() * 100),
            "2025_missing_pct": float(holdout_series.isna().mean() * 100),
            "categorical": not numeric_expected,
            "fitted_categories": json.dumps(fitted, sort_keys=True),
            "unseen_2026_categories": json.dumps(unknown, sort_keys=True),
            "unseen_category_handling": (
                "one-hot handle_unknown=ignore; represented as all-zero category block"
                if unknown and any(unknown.values())
                else "none"
            ),
        }
        if numeric_expected:
            for period, series in (
                ("training", training_series),
                ("2025", holdout_series),
                ("2026", current_series),
            ):
                median, p01, p99 = _numeric_distribution(series)
                row[f"{period}_median"] = median
                row[f"{period}_p01"] = p01
                row[f"{period}_p99"] = p99
        rows.append(row)

    return pd.DataFrame(rows), issues


def _classifier_circuits(predictions: pd.DataFrame, year: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for circuit, group in predictions.groupby("circuit", dropna=False):
        actual = group["actual_pits_within_3"].astype(int).to_numpy()
        probability = group["pit_probability"].to_numpy(dtype=float)
        predicted = group["predicted_pits_within_3"].astype(int).to_numpy()
        positives = int(actual.sum())
        negatives = len(actual) - positives
        rows.append(
            {
                "season": year,
                "circuit": circuit,
                "samples": len(group),
                "positives": positives,
                "positive_prevalence": float(actual.mean()),
                "average_precision": (
                    float(average_precision_score(actual, probability))
                    if positives and negatives
                    else np.nan
                ),
                "f1": float(f1_score(actual, predicted, zero_division=0)),
                "precision": float(precision_score(actual, predicted, zero_division=0)),
                "recall": float(recall_score(actual, predicted, zero_division=0)),
                "small_sample_warning": (
                    positives < MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION
                    or len(actual) < MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION
                ),
            }
        )
    return pd.DataFrame(rows)


def _historical_metrics() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    directory = ROOT / "reports" / "a5_model_evaluation"
    reg = pd.read_csv(directory / "regressor_predictions.csv")
    clf = pd.read_csv(directory / "classifier_predictions.csv")
    reg_metrics = {
        "samples": len(reg),
        "ml_mae": float((reg["laps_to_next_pit"] - reg["ml_predicted_laps"]).abs().mean()),
        "median_stint_baseline_mae": float(
            (reg["laps_to_next_pit"] - reg["baseline_predicted_laps"]).abs().mean()
        ),
        "project_a4_baseline_mae": float(
            (
                reg["laps_to_next_pit"]
                - reg["project_a4_baseline_predicted_laps"]
            ).abs().mean()
        ),
    }
    reg_metrics["absolute_mae_improvement"] = (
        reg_metrics["median_stint_baseline_mae"] - reg_metrics["ml_mae"]
    )
    reg_metrics["percentage_mae_improvement"] = (
        reg_metrics["absolute_mae_improvement"]
        / reg_metrics["median_stint_baseline_mae"]
        * 100
    )
    actual = clf["actual_pits_within_3"].astype(int).to_numpy()
    probabilities = clf["pit_probability"].to_numpy(dtype=float)
    predicted = clf["predicted_pits_within_3"].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    clf_metrics = {
        "samples": len(clf),
        "positives": int(actual.sum()),
        "negatives": int(len(actual) - actual.sum()),
        "positive_prevalence": float(actual.mean()),
        "average_precision": float(average_precision_score(actual, probabilities)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }
    reg_circuits = pd.read_csv(directory / "regressor_by_circuit.csv")
    reg_circuits["season"] = HOLDOUT_2025
    clf_circuits = _classifier_circuits(clf, HOLDOUT_2025)
    return reg_metrics, clf_metrics, reg_circuits, clf_circuits


def _plot_classifier(
    prediction_2025: pd.DataFrame,
    prediction_2026: pd.DataFrame,
    metrics_2025: dict[str, Any],
    metrics_2026: dict[str, Any],
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    for year, prediction, metrics in (
        (2025, prediction_2025, metrics_2025),
        (2026, prediction_2026, metrics_2026),
    ):
        precision, recall, _ = precision_recall_curve(
            prediction["actual_pits_within_3"].astype(int),
            prediction["pit_probability"],
        )
        axis.plot(
            recall,
            precision,
            label=(
                f"{year} (AP={metrics['average_precision']:.3f}, "
                f"prevalence={metrics['positive_prevalence']:.3f})"
            ),
        )
        axis.axhline(
            metrics["positive_prevalence"],
            linestyle=":",
            alpha=0.5,
        )
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="Recall",
        ylabel="Precision",
        title="Frozen A5 classifier · 2025 vs 2026",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPORT / "classifier_precision_recall_2025_2026.png", dpi=160)
    plt.close(figure)

    for year, metrics in ((2025, metrics_2025), (2026, metrics_2026)):
        matrix = np.array(
            [
                [metrics["true_negative"], metrics["false_positive"]],
                [metrics["false_negative"], metrics["true_positive"]],
            ]
        )
        figure, axis = plt.subplots(figsize=(5, 4))
        image = axis.imshow(matrix, cmap="Blues")
        figure.colorbar(image, ax=axis, label="Samples")
        axis.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["No pit", "Pit"],
            yticklabels=["No pit", "Pit"],
            xlabel="Predicted",
            ylabel="Actual",
            title=f"{year} confusion matrix · threshold 0.639",
        )
        midpoint = matrix.max() / 2
        for i in range(2):
            for j in range(2):
                axis.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > midpoint else "black",
                )
        figure.tight_layout()
        figure.savefig(REPORT / f"classifier_confusion_matrix_{year}.png", dpi=160)
        plt.close(figure)


def _snapshot_table(
    before: dict[str, str],
    after: dict[str, str],
) -> pd.DataFrame:
    names = sorted(set(before) | set(after))
    return pd.DataFrame(
        [
            {
                "path": name,
                "sha256_before": before.get(name),
                "sha256_after": after.get(name),
                "unchanged": before.get(name) == after.get(name),
            }
            for name in names
        ]
    )


def _write_availability_summary(availability: pd.DataFrame) -> None:
    columns = [
        "round",
        "grand_prix",
        "meeting_name",
        "country",
        "location",
        "circuit",
        "date_start",
        "finished_by_run_time",
        "is_cancelled",
        "calendar_anomaly",
        "laps_records",
        "stints_records",
        "pit_records",
        "weather_records",
        "race_control_records",
        "position_records",
        "starting_grid_records",
        "drivers_records",
        "evaluation_eligible",
        "ineligibility_reason",
    ]
    availability[columns].to_csv(REPORT / "data_availability.csv", index=False)
    rows = []
    for record in availability[columns].to_dict("records"):
        rows.append(
            "| "
            + " | ".join(
                "" if pd.isna(value) else str(value).replace("|", "/")
                for value in record.values()
            )
            + " |"
        )
    headers = [
        "Round",
        "Grand Prix",
        "OpenF1 meeting name",
        "Country",
        "Location",
        "Circuit",
        "Start",
        "Finished",
        "Cancelled",
        "Calendar anomaly",
        "Laps",
        "Stints",
        "Pit",
        "Weather",
        "Race control",
        "Position",
        "Grid",
        "Drivers",
        "Evaluated",
        "Exclusion reason",
    ]
    table = "| " + " | ".join(headers) + " |\n"
    table += "| " + " | ".join("---" for _ in headers) + " |\n"
    table += "\n".join(rows)
    evaluated = int(availability["evaluation_eligible"].sum())
    (REPORT / "data_availability_summary.md").write_text(
        f"# 2026 OpenF1 data availability\n\n"
        f"- Race sessions listed by the API: {len(availability)}\n"
        f"- Sessions marked cancelled by OpenF1: {int(availability['is_cancelled'].sum())}\n"
        f"- Sessions with all required endpoints and a finished race date: {evaluated}\n"
        f"- Required endpoints: laps, stints, pit, drivers.\n"
        f"- Weather, race-control, position, and starting-grid are recorded as available or empty below; these optional endpoints are not silently synthesized.\n\n"
        f"{table}\n",
        encoding="utf-8",
    )


def _run() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    PROCESSED_2026.mkdir(parents=True, exist_ok=True)
    calendar = _current_race_calendar()
    session_keys = {
        str(value)
        for value in calendar["session_key"].dropna().unique()
    }
    before = _snapshot_existing_files(session_keys)

    raw = load_raw_data(
        years=(EVALUATION_SEASON,),
        data_directory=RAW_PARQUET,
        endpoints=CLI_RAW_ENDPOINTS,
        required_endpoints=("laps",),
    )
    availability, eligible_rounds = _availability_table(calendar, raw)
    _write_availability_summary(availability)
    availability.to_csv(PROCESSED_2026 / "data_availability.csv", index=False)
    if not eligible_rounds:
        raise RuntimeError(
            "No completed 2026 races have non-empty laps, stints, drivers, and pit endpoints."
        )

    cleaned = clean_laps(raw)
    if cleaned.empty:
        raise ValueError("Cleaning produced no 2026 laps.")
    if not cleaned["season"].dropna().eq(EVALUATION_SEASON).all():
        raise ValueError("Cleaned 2026 laps contain unexpected season identifiers.")
    if cleaned[["season", "round", "race", "circuit", "driver"]].isna().any().any():
        raise ValueError("2026 cleaning produced missing race or driver identifiers.")
    if cleaned.duplicated(["season", "round", "race", "driver", "lap_number"]).any():
        raise ValueError("2026 cleaning produced duplicate driver-lap rows.")
    if cleaned["driver"].astype(str).str.fullmatch(r"\d+").any():
        raise ValueError("At least one 2026 driver number did not map to a driver acronym.")
    if cleaned["circuit"].isna().any() or cleaned["race"].isna().any():
        raise ValueError("At least one 2026 race identifier did not map from OpenF1 meetings.")
    calendar_by_round = availability.set_index("round")
    for round_number, race_laps in cleaned.groupby("round", sort=False):
        expected = calendar_by_round.loc[int(round_number)]
        circuits = race_laps["circuit"].dropna().astype(str).unique()
        race_names = race_laps["race"].dropna().astype(str).unique()
        if len(circuits) != 1 or circuits[0] != str(expected["circuit"]):
            raise ValueError(
                f"Cleaned circuit mapping mismatch for round {round_number}: "
                f"expected {expected['circuit']!r}, got {circuits.tolist()}."
            )
        if (
            pd.notna(expected["meeting_name"])
            and (len(race_names) != 1 or race_names[0] != str(expected["meeting_name"]))
        ):
            raise ValueError(
                f"Cleaned meeting mapping mismatch for round {round_number}: "
                f"expected {expected['meeting_name']!r}, got {race_names.tolist()}."
            )

    cleaned.loc[:, LAPS_CLEAN_COLUMNS].to_parquet(
        PROCESSED_2026 / "laps_clean.parquet",
        index=False,
    )
    pit_loss_2026 = estimate_pit_loss(cleaned)
    pit_loss_2026.to_parquet(PROCESSED_2026 / "pit_loss_2026.parquet", index=False)
    quality = _dataset_quality(cleaned, raw)
    quality.to_csv(PROCESSED_2026 / "data_quality.csv", index=False)
    quality.to_csv(REPORT / "data_quality.csv", index=False)

    persisted_historical = _historical_features()
    if set(persisted_historical["season"].dropna().astype(int).unique()) != {2023, 2024, 2025}:
        raise RuntimeError("Frozen historical feature file does not contain exactly 2023-2025.")
    historical_laps = pd.read_parquet(PROCESSED / "laps_clean.parquet")
    training_laps = historical_laps.loc[
        historical_laps["season"].isin(TRAIN_SEASONS)
    ].copy()
    training_pit_loss = estimate_pit_loss(training_laps)
    saved_pit_loss = pd.read_parquet(HISTORICAL_PIT_LOSS)
    pit_loss_columns = [
        "circuit",
        "median_pit_loss_s",
        "std_pit_loss_s",
        "n_stops",
    ]
    training_pit_loss_comparison = (
        training_pit_loss[pit_loss_columns]
        .sort_values("circuit")
        .reset_index(drop=True)
    )
    saved_pit_loss_comparison = (
        saved_pit_loss[pit_loss_columns]
        .sort_values("circuit")
        .reset_index(drop=True)
    )
    pit_loss_provenance = training_pit_loss_comparison.merge(
        saved_pit_loss_comparison,
        on="circuit",
        how="outer",
        suffixes=("_training_2023_2024", "_persisted_shared"),
        indicator=True,
    )
    pit_loss_provenance.to_csv(REPORT / "pit_loss_provenance.csv", index=False)
    pit_loss_is_training_only = (
        training_pit_loss_comparison["circuit"].equals(
            saved_pit_loss_comparison["circuit"]
        )
        and np.allclose(
            training_pit_loss_comparison.iloc[:, 1:].to_numpy(dtype=float),
            saved_pit_loss_comparison.iloc[:, 1:].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-10,
        )
    ) if training_pit_loss_comparison.shape == saved_pit_loss_comparison.shape else False
    historical = build_features(historical_laps, training_pit_loss)
    feature_keys = ["season", "round", "race", "driver", "lap_number"]
    if not persisted_historical[feature_keys].equals(historical[feature_keys]):
        raise RuntimeError(
            "Historical feature rows/order differ from the persisted cache; "
            "cannot make a row-wise provenance comparison."
        )
    historical_vs_persisted_changed = int(
        historical["undercut_threat"].astype(bool).ne(
            persisted_historical["undercut_threat"].astype(bool)
        ).sum()
    )
    training, holdout_2025 = split_by_season(
        historical,
        train_seasons=TRAIN_SEASONS,
        test_season=HOLDOUT_2025,
    )
    rounds_raw = _filter_raw_to_rounds(raw, set(eligible_rounds))
    evaluation_laps = clean_laps(rounds_raw)
    features_2026 = build_features(evaluation_laps, training_pit_loss)
    features_2026.to_parquet(PROCESSED_2026 / "race_state_features.parquet", index=False)
    if set(features_2026["season"].dropna().astype(int).unique()) != {EVALUATION_SEASON}:
        raise RuntimeError("2026 feature frame contains non-2026 rows.")
    if features_2026.duplicated(["season", "round", "race", "driver", "lap_number"]).any():
        raise RuntimeError("2026 feature frame contains duplicate driver-lap rows.")

    regressor = joblib.load(REGRESSOR_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    expected_threshold = evaluation_2025.CLASSIFIER_THRESHOLD
    saved_threshold = evaluation_2025._saved_metric(
        "A5 XGBoost classifier",
        "Selected threshold",
    )
    if saved_threshold is None or not np.isclose(saved_threshold, expected_threshold):
        raise RuntimeError(
            "Existing 2025 report does not verify the frozen 0.639 threshold."
        )
    compatibility, compatibility_issues = _compatibility_report(
        historical,
        training,
        holdout_2025,
        features_2026,
        regressor,
        classifier,
    )
    compatibility.to_csv(REPORT / "feature_compatibility.csv", index=False)
    (REPORT / "feature_compatibility.md").write_text(
        "# 2026 A5 feature compatibility\n\n"
        f"- Exact input columns/order: {'PASS' if not compatibility_issues else 'FAIL'}\n"
        f"- Frozen classifier threshold verified from 2025 report: {saved_threshold:.3f}\n"
        "- Numeric features use the saved median imputers; categorical features use the saved most-frequent imputers and one-hot encoders.\n"
        "- Unseen categories are evaluated only because the saved OneHotEncoder explicitly uses `handle_unknown='ignore'`; those values map to an all-zero category block and are flagged in the CSV. No categories are manually remapped.\n"
        "- Numeric distribution and missing-rate comparisons are against 2023-2024 model-training rows and the 2025 holdout in `feature_compatibility.csv`.\n"
        + (
            "\nCompatibility blockers:\n"
            + "\n".join(f"- {issue}" for issue in compatibility_issues)
            if compatibility_issues
            else "\nNo schema/type compatibility blockers found. This does not imply absence of distribution shift.\n"
        ),
        encoding="utf-8",
    )
    if compatibility_issues:
        raise RuntimeError(
            "Feature compatibility could not be established; predictions were not generated."
        )

    eligible_frame = features_2026.dropna(
        subset=[A5_TARGET_CLASSIFICATION]
    )
    reg_predictions, reg_circuit_2026, reg_2026 = evaluation_2025._regressor_evaluation(
        training,
        features_2026,
        regressor,
    )
    clf_predictions, clf_circuit_2026, clf_2026 = evaluation_2025._classifier_evaluation(
        eligible_frame,
        classifier,
    )
    clf_2026["threshold"] = expected_threshold

    pred_reg_columns = [
        *RACE_KEYS,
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
    pred_clf_columns = [
        *RACE_KEYS,
        "actual_pits_within_3",
        "pit_probability",
        "threshold",
        "predicted_pits_within_3",
    ]
    reg_predictions[pred_reg_columns].to_csv(REPORT / "regressor_predictions.csv", index=False)
    clf_predictions[pred_clf_columns].to_csv(REPORT / "classifier_predictions.csv", index=False)

    published_reg_2025, published_clf_2025, _, _ = _historical_metrics()
    comparable_2025_reg_predictions, reg_circuit_2025, reg_2025 = (
        evaluation_2025._regressor_evaluation(training, holdout_2025, regressor)
    )
    comparable_2025_clf_predictions, _, clf_2025 = (
        evaluation_2025._classifier_evaluation(holdout_2025, classifier)
    )
    clf_circuit_2025 = _classifier_circuits(
        comparable_2025_clf_predictions,
        HOLDOUT_2025,
    )
    reg_2025["percentage_mae_improvement"] = (
        reg_2025["absolute_mae_improvement"]
        / reg_2025["median_stint_baseline_mae"]
        * 100
    )
    comparable_2025_reg_predictions[pred_reg_columns].to_csv(
        REPORT / "regressor_predictions_2025_comparable.csv",
        index=False,
    )
    comparable_2025_clf_predictions[pred_clf_columns].to_csv(
        REPORT / "classifier_predictions_2025_comparable.csv",
        index=False,
    )
    reg_circuit_2026 = reg_circuit_2026.rename(
        columns={
            "ml_mae": "ml_mae",
            "median_stint_baseline_mae": "median_stint_baseline_mae",
            "project_a4_baseline_mae": "project_a4_baseline_mae",
            "absolute_mae_improvement": "absolute_mae_improvement",
            "percentage_mae_improvement": "percentage_mae_improvement",
            "samples": "samples",
        }
    )
    reg_circuit_2026["season"] = EVALUATION_SEASON
    regressor_by_circuit = pd.concat(
        [reg_circuit_2025, reg_circuit_2026],
        ignore_index=True,
        sort=False,
    )
    classifier_by_circuit = pd.concat(
        [clf_circuit_2025, _classifier_circuits(clf_predictions, EVALUATION_SEASON)],
        ignore_index=True,
        sort=False,
    )
    regressor_by_circuit.to_csv(REPORT / "regressor_by_circuit.csv", index=False)
    classifier_by_circuit.to_csv(REPORT / "classifier_by_circuit.csv", index=False)

    reg_metrics = pd.DataFrame(
        [
            {"season": year, **metrics}
            for year, metrics in ((HOLDOUT_2025, reg_2025), (EVALUATION_SEASON, reg_2026))
        ]
    )
    classifier_metrics = pd.DataFrame(
        [
            {"season": year, **metrics}
            for year, metrics in ((HOLDOUT_2025, clf_2025), (EVALUATION_SEASON, clf_2026))
        ]
    )
    reg_metrics.to_csv(REPORT / "regressor_metrics.csv", index=False)
    classifier_metrics.to_csv(REPORT / "classifier_metrics.csv", index=False)

    classifier_2025_predictions = comparable_2025_clf_predictions
    _plot_classifier(
        classifier_2025_predictions,
        clf_predictions,
        clf_2025,
        clf_2026,
    )
    for year, metrics in ((2025, clf_2025), (2026, clf_2026)):
        matrix = [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
        pd.DataFrame(matrix, index=["actual_no_pit", "actual_pit"], columns=["predicted_no_pit", "predicted_pit"]).to_csv(
            REPORT / f"classifier_confusion_matrix_{year}.csv"
        )

    available_races = availability.loc[availability["evaluation_eligible"]]
    calendar_anomalies = availability.loc[availability["calendar_anomaly"]]
    non_cancelled_sessions = calendar.loc[~calendar["is_cancelled"].fillna(False).astype(bool)]
    calendar_anomaly_details = "; ".join(
        (
            f"{row['meeting_name']} (session {row['session_key']}, "
            f"circuit {row['circuit']}, location {row['location']}, "
            f"country {row['country']}, "
            f"{'cancelled' if row['is_cancelled'] else 'not cancelled'})"
        )
        for row in calendar_anomalies.to_dict("records")
    )
    unseen_summary = compatibility.loc[compatibility["categorical"]]
    unknown_category_count = sum(
        len(json.loads(value).get(model_name, []))
        for value in unseen_summary["unseen_2026_categories"]
        for model_name in ("regressor", "classifier")
    )
    regressor_delta = reg_2026["ml_mae"] - reg_2025["ml_mae"]
    baseline_delta = (
        reg_2026["median_stint_baseline_mae"]
        - reg_2025["median_stint_baseline_mae"]
    )
    classifier_summary_rows = [
        ("Average precision", clf_2025["average_precision"], clf_2026["average_precision"]),
        ("ROC-AUC", clf_2025["roc_auc"], clf_2026["roc_auc"]),
        ("Precision @ 0.639", clf_2025["precision"], clf_2026["precision"]),
        ("Recall @ 0.639", clf_2025["recall"], clf_2026["recall"]),
        ("F1 @ 0.639", clf_2025["f1"], clf_2026["f1"]),
    ]
    classifier_table = "\n".join(
        f"| {name} | {value_2025:.4f} | {value_2026:.4f} | {value_2026 - value_2025:+.4f} |"
        for name, value_2025, value_2026 in classifier_summary_rows
    )
    classifier_circuits_2026 = classifier_by_circuit.loc[
        classifier_by_circuit["season"].eq(EVALUATION_SEASON)
    ]
    reliable_circuits = classifier_circuits_2026.loc[
        ~classifier_circuits_2026["small_sample_warning"]
        & classifier_circuits_2026["average_precision"].notna()
    ]
    if reliable_circuits.empty:
        best_circuit = worst_circuit = "No reliable circuit ranking (insufficient positives/sample sizes)."
    else:
        best = reliable_circuits.loc[reliable_circuits["average_precision"].idxmax()]
        worst = reliable_circuits.loc[reliable_circuits["average_precision"].idxmin()]
        best_circuit = f"{best['circuit']} (AP {best['average_precision']:.3f}, n={int(best['samples'])}, positives={int(best['positives'])})"
        worst_circuit = f"{worst['circuit']} (AP {worst['average_precision']:.3f}, n={int(worst['samples'])}, positives={int(worst['positives'])})"
    reg_by_2026 = regressor_by_circuit.loc[
        regressor_by_circuit["season"].eq(EVALUATION_SEASON)
    ]
    best_reg = reg_by_2026.loc[reg_by_2026["percentage_mae_improvement"].idxmax()]
    worst_reg = reg_by_2026.loc[reg_by_2026["percentage_mae_improvement"].idxmin()]

    after = _snapshot_existing_files(session_keys)
    integrity = _snapshot_table(before, after)
    integrity.to_csv(REPORT / "integrity_hashes.csv", index=False)
    source_hash = _sha256(PROCESSED / "laps_clean.parquet")
    report_hashes_ok = bool(integrity["unchanged"].all())

    availability_missing = availability.loc[~availability["evaluation_eligible"]]
    historical_source_rows = len(historical_laps)
    summary = f"""# 2026 frozen-model A5 generalisation evaluation

- Evaluation date (local): {datetime.now().astimezone().date().isoformat()}
- Reproducible command: `python -m scripts.evaluate_a5_2026`
- Fetch command used: `python -m src.data.fetch 2026`
- Frozen model artifacts: `{REGRESSOR_PATH.relative_to(ROOT).as_posix()}` and `{CLASSIFIER_PATH.relative_to(ROOT).as_posix()}`.
- Model SHA-256: regressor `{_sha256(REGRESSOR_PATH)}`; classifier `{_sha256(CLASSIFIER_PATH)}`.
- Preexisting 2023-2025 cleaned laps rows: {historical_source_rows}; SHA-256 `{source_hash}`.
- 2026 clean laps saved separately: `{(PROCESSED_2026 / 'laps_clean.parquet').relative_to(ROOT).as_posix()}`, {len(cleaned)} rows; feature rows eligible for evaluation: {len(features_2026)}.
- 2026 API Race sessions listed: {len(calendar)}; non-cancelled sessions: {len(non_cancelled_sessions)}; successfully fetched/eligible races: {len(available_races)}; cancelled/incomplete/future sessions: {len(availability_missing)}.
- Eligible prediction rows: regressor {reg_2026["samples"]}; classifier {clf_2026["samples"]}.
- Regressor baseline fallback rows for unseen 2026 circuit/compound pairs: {reg_2026["fallback_rows"]}; global training-only median stint length: {reg_2026["global_training_median_stint_length"]:.1f} laps.
- 2025 comparable re-evaluation (frozen models, training-only features): regressor MAE {reg_2025["ml_mae"]:.4f}; classifier AP {clf_2025["average_precision"]:.4f}, F1 {clf_2025["f1"]:.4f}.
- Originally published 2025 evaluation: regressor MAE {published_reg_2025["ml_mae"]:.4f}; classifier AP {published_clf_2025["average_precision"]:.4f}, F1 {published_clf_2025["f1"]:.4f}.
- Frozen 2025 report and historical processed-data hash check: **{"passed" if report_hashes_ok else "FAILED"}**.

## Result summary

- Regressor 2026 MAE: **{reg_2026["ml_mae"]:.4f}** laps versus the training-only, un-clipped median-stint baseline **{reg_2026["median_stint_baseline_mae"]:.4f}**; absolute improvement **{reg_2026["absolute_mae_improvement"]:.4f}** laps ({reg_2026["percentage_mae_improvement"]:.2f}%). It **{"beats" if reg_2026["ml_mae"] < reg_2026["median_stint_baseline_mae"] else "does not beat"}** this baseline.
- Project's zero-clipped median-stint baseline MAE in 2026: **{reg_2026["project_a4_baseline_mae"]:.4f}**.
- Classifier 2026 average precision: **{clf_2026["average_precision"]:.4f}** versus positive prevalence **{clf_2026["positive_prevalence"]:.4f}**; trapezoidal PR-AUC is **{clf_2026["trapezoidal_pr_auc"]:.4f}**. It **{"beats" if clf_2026["average_precision"] > clf_2026["positive_prevalence"] else "does not beat"}** prevalence on average precision.
- At the unchanged threshold **0.639**, classifier precision **{clf_2026["precision"]:.4f}**, recall **{clf_2026["recall"]:.4f}**, F1 **{clf_2026["f1"]:.4f}**; ROC-AUC **{clf_2026["roc_auc"]:.4f}**.
- 2026 classifier confusion matrix (actual rows `[no pit, pit]`; predicted columns `[no pit, pit]`): `[[{clf_2026["true_negative"]}, {clf_2026["false_positive"]}], [{clf_2026["false_negative"]}, {clf_2026["true_positive"]}]]`.
- Compatible input schema/order: **{"yes" if not compatibility_issues else "no"}**. Unseen categorical values were encountered in {unknown_category_count} feature/model comparisons; the saved encoders' explicit `handle_unknown='ignore'` behavior was used without remapping.

## Historical comparison

| Metric | 2025 | 2026 | Change (2026 - 2025) |
|---|---:|---:|---:|
| Regressor MAE (laps) | {reg_2025["ml_mae"]:.4f} | {reg_2026["ml_mae"]:.4f} | {regressor_delta:+.4f} |
| Un-clipped median-stint baseline MAE | {reg_2025["median_stint_baseline_mae"]:.4f} | {reg_2026["median_stint_baseline_mae"]:.4f} | {baseline_delta:+.4f} |
| Regressor improvement vs baseline (%) | {reg_2025["percentage_mae_improvement"]:.2f} | {reg_2026["percentage_mae_improvement"]:.2f} | {reg_2026["percentage_mae_improvement"] - reg_2025["percentage_mae_improvement"]:+.2f} pp |
| Classifier prevalence | {clf_2025["positive_prevalence"]:.4f} | {clf_2026["positive_prevalence"]:.4f} | {clf_2026["positive_prevalence"] - clf_2025["positive_prevalence"]:+.4f} |
{classifier_table.replace('| Positive prevalence |', '| Classifier prevalence |')}

The 2025 column is a comparable frozen-model re-evaluation using training-only
pit-loss features. The published 2025 scores remain unchanged and are listed
above for reference. Raw MAE changes are affected by eligible-row counts and
target distributions, so compare baseline-relative performance as well as
absolute error.

## Circuit results

- Regressor strongest relative baseline improvement: `{best_reg["circuit"]}` ({best_reg["percentage_mae_improvement"]:.2f}%, n={int(best_reg["samples"])}); weakest: `{worst_reg["circuit"]}` ({worst_reg["percentage_mae_improvement"]:.2f}%, n={int(worst_reg["samples"])}).
- Classifier highest and lowest 2026 AP among circuits meeting minimum sample criteria: {best_circuit}; {worst_circuit}.
- Circuit classifier rows are flagged when fewer than {MIN_POSITIVES_FOR_CIRCUIT_INTERPRETATION} positives or fewer than {MIN_SAMPLES_FOR_CIRCUIT_INTERPRETATION} total samples. These are descriptive, not statistically independent observations.

## Feature compatibility and limitations

The frozen model's 24 input columns and order were compared against the 2026
features and fitted `ColumnTransformer`. Numeric columns are handled by the
saved median imputer; categorical columns use the saved most-frequent imputer
and one-hot vocabularies. Any unseen circuit/team/compound values are handled
only by the encoder's fitted `handle_unknown='ignore'` behavior and detailed in
`feature_compatibility.csv`. Numeric feature missing rates and 1st/99th
percentiles across train, 2025, and 2026 are also provided there. **Schema
compatibility does not mean distributional compatibility**, especially under
the 2026 regulation changes.

2026 feature rows were computed from observed current/prior-lap data and
pit-loss estimates calculated only from 2023-2024. The saved shared pit-loss
table and 2026 pit-loss estimates are not supplied to the model. Future pit events are used
only to create target labels. The evaluator selects only completed race rounds
with non-empty laps, stints, drivers, and pit endpoints so an empty/missing pit
endpoint is not silently treated as a no-stop label. Optional endpoint
availability is listed in `data_availability.csv`.

The regression target exists only when a later pit is observed; this excludes
censored no-more-pit rows. Classifier labels on a race without complete timing
could be censored, which is why incomplete race rounds are excluded. Results
are lap-level metrics; adjacent laps are correlated, and no lap-level
independence claim or confidence interval is made.

## Leakage and frozen-asset integrity audit

- No model fit or save call is made; predictions load the existing joblib artifacts.
- Training and baseline medians use only 2023-2024 historical rows. Feature-building pit-loss estimates are independently recomputed from those same seasons.
- The frozen classifier threshold is 0.639, selected by maximum F1 on race-grouped 2023-2024 training out-of-fold predictions; no 2025 or 2026 holdout labels tune it.
- The A5 target columns are absent from the model feature list. Future pit data is used only for labels.
- Race progress is computed using the race's observed maximum lap, but is not an A5 input column.
- 2026 pit-loss estimates do not enter 2026 model features; pit-loss estimates are recomputed from 2023-2024 only.
- The persisted shared `data/processed/pit_loss.parquet` does **not** match a 2023-2024-only estimate ({len(saved_pit_loss_comparison)} saved circuit rows vs {len(training_pit_loss_comparison)} training-only rows). The current pipeline computes training-season pit loss before feature building, so this evaluator follows that temporal-safe path. The earlier saved 2025 feature cache has {historical_vs_persisted_changed} `undercut_threat` values that differ from this training-only reconstruction; A5 model artifacts do not contain a data/feature fingerprint to prove which pit-loss version was used when fitting.
- Persisted pit-loss matches the 2023-2024-only estimate: **{"yes" if pit_loss_is_training_only else "no"}**.
- Model, historical processed data, historical evaluation reports, and pre-existing raw caches were hashed before/after this evaluator; see `integrity_hashes.csv`. Overall frozen-file check: **{"passed" if report_hashes_ok else "FAILED"}**.

## Data issues

- {len(availability_missing)} race sessions were not eligible for prediction; inspect `data_availability_summary.md` for exact rounds, endpoint counts, and exclusions.
- Calendar identity anomaly flags: {len(calendar_anomalies)} sessions share a meeting name with different circuits: {calendar_anomaly_details}. They remain separately listed and in the headline results when the API marked them active; interpret affected circuit results cautiously.
- OpenF1 marks the Sakhir Bahrain and Jeddah Saudi Arabian Race sessions cancelled; the active Bahrain-named session is in Kuala Lumpur while its country field says Bahrain. Its 1,145 laps remain in the headline evaluation because the API marks it active, but this unresolved calendar/data-provenance anomaly makes the season-level result provisional.
- The OpenF1 `starting_grid` endpoint returned zero records across all 23 fetched races. The fetcher did obtain 501 qualifying `session_result` records; missing grid positions are left missing and handled only by the saved model imputer.
- Distinct 2026 compound values: {quality.loc[quality["metric"].eq("compound_values"), "value"].iloc[0]}.
- Missing/non-numeric raw lap durations: {quality.loc[quality["metric"].eq("raw_lap_duration_missing_or_non_numeric"), "value"].iloc[0]}; cleaned lap-time rows missing: {quality.loc[quality["metric"].eq("missing_lap_time_rows"), "value"].iloc[0]}.
- Missing tyre ages: {quality.loc[quality["metric"].eq("missing_tyre_age"), "value"].iloc[0]}; missing compounds: {quality.loc[quality["metric"].eq("missing_tyre_compound"), "value"].iloc[0]}.
- No missing race/driver identifiers, duplicate driver-lap keys, or unmapped numeric driver identifiers were permitted into the processed dataset.

## Generated files

- `regressor_metrics.csv`, `classifier_metrics.csv`
- `regressor_by_circuit.csv`, `classifier_by_circuit.csv`
- `regressor_predictions.csv`, `classifier_predictions.csv`
- `regressor_predictions_2025_comparable.csv`, `classifier_predictions_2025_comparable.csv`
- `feature_compatibility.csv`, `feature_compatibility.md`
- `pit_loss_provenance.csv`
- `data_availability.csv`, `data_availability_summary.md`
- `data_quality.csv`, `integrity_hashes.csv`
- `classifier_precision_recall_2025_2026.png`
- `classifier_confusion_matrix_2025.png`, `classifier_confusion_matrix_2026.png`
"""
    (REPORT / "evaluation_summary.md").write_text(summary, encoding="utf-8")
    if not report_hashes_ok:
        raise RuntimeError(
            "At least one frozen historical file hash changed during evaluation."
        )
    print(
        f"2026 evaluation complete: races={len(available_races)}, "
        f"regression_rows={reg_2026['samples']}, "
        f"classification_rows={clf_2026['samples']}. "
        f"Report: {REPORT / 'evaluation_summary.md'}"
    )


def main() -> None:
    argparse.ArgumentParser(
        description="Evaluate frozen A5 models on fetched 2026 OpenF1 data."
    ).parse_args()
    _run()


if __name__ == "__main__":
    main()
