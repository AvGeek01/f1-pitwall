"""Tests for dashboard strategy and prediction helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.app import streamlit_app as dashboard
from src.app.streamlit_app import (
    _predict_pit_state,
    build_remaining_scenarios,
    load_joblib_model,
    summarize_simulations,
)


class FakeClassifier:
    """Minimal classifier matching the saved model prediction interface."""

    classes_ = np.array([0, 1])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return a fixed probability distribution for one selected row."""
        assert len(features) == 1
        return np.array([[0.7, 0.3]])


class FakeRegressor:
    """Minimal regressor matching the saved model prediction interface."""

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return a fixed pit-horizon estimate for one selected row."""
        assert len(features) == 1
        return np.array([4.5])


def test_build_remaining_scenarios_resets_age_when_pitting_now() -> None:
    """Pit-now scenarios use a fresh tyre while deferred stops keep current age."""
    scenarios = build_remaining_scenarios(
        "MEDIUM",
        remaining_laps=12,
        tyre_age=9,
        compounds_used=1,
    )

    assert "Pit now · SOFT" in scenarios
    assert scenarios["Pit now · SOFT"] == ((("SOFT", 12),), 0, True)
    assert scenarios["Pit in 5 laps · SOFT"] == (
        (("MEDIUM", 5), ("SOFT", 7)),
        9,
        False,
    )
    assert "Stay out" not in scenarios


def test_build_remaining_scenarios_allows_staying_out_after_rule_satisfied() -> None:
    """A no-stop option is offered once the two-compound rule is met."""
    scenarios = build_remaining_scenarios(
        "HARD",
        remaining_laps=8,
        tyre_age=4,
        compounds_used=2,
    )

    assert scenarios["Stay out"] == ((("HARD", 8),), 4, False)


def test_predict_pit_state_uses_saved_model_interfaces() -> None:
    """Classifier probability and regressor output are surfaced independently."""
    from src.app.streamlit_app import MODEL_FEATURE_COLUMNS

    features = pd.DataFrame(
        [{column: 0 for column in MODEL_FEATURE_COLUMNS}]
    )
    probability, laps_to_pit = _predict_pit_state(
        features,
        FakeClassifier(),
        FakeRegressor(),
    )

    assert probability == 0.3
    assert laps_to_pit == 4.5


def test_summarize_simulations_calculates_requested_quantiles() -> None:
    """Scenario samples are summarized using the mean and decile bounds."""
    summary = summarize_simulations(
        {"candidate": np.array([10.0, 20.0, 30.0])}
    )

    assert summary.loc["candidate", "mean"] == 20.0
    assert summary.loc["candidate", "P10"] == 12.0
    assert summary.loc["candidate", "P90"] == 28.0


def test_missing_joblib_model_returns_visible_status(tmp_path: Path) -> None:
    """Missing optional models do not prevent dashboard helpers from running."""
    model, error = load_joblib_model(str(tmp_path / "missing.joblib"))

    assert model is None
    assert error is not None
    assert "not found" in error


def test_race_state_features_persist_exact_rows_and_invalidate_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist exact real-data features and rebuild when source fingerprints change."""
    real_laps = pd.read_parquet("data/processed/laps_clean.parquet")
    australian_laps = real_laps.loc[
        real_laps["season"].eq(2023)
        & real_laps["race"].eq("Australian Grand Prix")
    ]
    drivers = sorted(australian_laps["driver"].dropna().unique())[:2]
    laps = (
        australian_laps.loc[australian_laps["driver"].isin(drivers)]
        .groupby("driver", sort=False)
        .head(2)
        .copy()
    )
    pit_loss = pd.read_parquet("data/processed/pit_loss.parquet")
    expected = dashboard.build_features(laps, pit_loss)

    laps_path = tmp_path / "laps.parquet"
    pit_loss_path = tmp_path / "pit_loss.parquet"
    features_path = tmp_path / "race_state_features.parquet"
    laps.to_parquet(laps_path, index=False)
    pit_loss.to_parquet(pit_loss_path, index=False)
    laps_digest = dashboard._file_sha256(laps_path)
    pit_loss_digest = dashboard._file_sha256(pit_loss_path)

    original_builder = dashboard.build_features
    build_calls = 0

    def count_builds(
        source_laps: pd.DataFrame,
        source_pit_loss: pd.DataFrame,
    ) -> pd.DataFrame:
        nonlocal build_calls
        build_calls += 1
        return original_builder(source_laps, source_pit_loss)

    monkeypatch.setattr(dashboard, "build_features", count_builds)
    prepared = dashboard.load_model_features(
        str(laps_path),
        str(pit_loss_path),
        str(features_path),
        laps_digest,
        pit_loss_digest,
        "feature-code-v1",
    )
    assert_frame_equal(prepared, expected, check_exact=True)
    assert_frame_equal(
        pd.read_parquet(features_path),
        expected,
        check_exact=True,
    )
    assert len(prepared) == len(laps)

    dashboard.load_model_features(
        str(laps_path),
        str(pit_loss_path),
        str(features_path),
        laps_digest,
        pit_loss_digest,
        "feature-code-v1",
    )
    assert build_calls == 1

    changed_source = dashboard.load_model_features(
        str(laps_path),
        str(pit_loss_path),
        str(features_path),
        laps_digest,
        f"{pit_loss_digest}-updated",
        "feature-code-v1",
    )
    assert_frame_equal(changed_source, expected, check_exact=True)
    assert build_calls == 2
