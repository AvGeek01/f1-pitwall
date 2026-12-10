"""Tests for 2026 frozen-model evaluation safeguards."""

import pandas as pd

from scripts.evaluate_a5 import _baseline_predictions
from scripts.evaluate_a5_2026 import _availability_table, _numeric_distribution


def test_unseen_baseline_combination_uses_training_fallback_without_clipping() -> None:
    """Unseen 2026 circuit/compound falls back to training median, unclipped."""
    training = pd.DataFrame(
        {
            "season": [2023] * 3 + [2024] * 5,
            "round": [1] * 3 + [2] * 5,
            "race": ["Race A"] * 3 + ["Race B"] * 5,
            "driver": ["AAA"] * 3 + ["BBB"] * 5,
            "stint": [1] * 8,
            "circuit": ["Known circuit"] * 8,
            "compound": ["SOFT"] * 8,
            "tyre_age": [1, 2, 3, 1, 2, 3, 4, 5],
            "is_inlap": [False, False, True, False, False, False, False, True],
        }
    )
    prediction = pd.DataFrame(
        {
            "circuit": ["New circuit"],
            "compound": ["NEW COMPOUND"],
            "tyre_age": [6.0],
        }
    )

    result = _baseline_predictions(training, prediction)

    assert result.loc[0, "baseline_fallback_used"]
    assert result.loc[0, "median_training_stint_length"] == 4.0
    assert result.loc[0, "baseline_predicted_laps"] == -2.0


def test_availability_requires_pit_endpoint_and_flags_calendar_anomaly() -> None:
    """Missing pit data excludes a race and duplicate GP/circuit mapping is visible."""
    calendar = pd.DataFrame(
        {
            "round": [1, 2],
            "meeting_name": ["Test Grand Prix", "Test Grand Prix"],
            "circuit_short_name": ["Circuit A", "Circuit B"],
            "finished_by_run_time": [True, True],
            "session_key": [101, 102],
            "meeting_key": [201, 202],
        }
    )
    raw = {
        endpoint: pd.DataFrame({"round": [1]})
        for endpoint in ("laps", "stints", "drivers", "pit")
    }

    availability, eligible_rounds = _availability_table(calendar, raw)

    assert eligible_rounds == [1]
    assert availability["calendar_anomaly"].tolist() == [True, True]
    assert availability.loc[1, "pit_records"] == 0
    assert "missing required endpoint data: pit" in availability.loc[
        1, "ineligibility_reason"
    ]


def test_boolean_numeric_features_have_valid_distribution_summaries() -> None:
    """Boolean model inputs can be summarized without boolean quantile subtraction."""
    median, p01, p99 = _numeric_distribution(pd.Series([False, True]))

    assert median == 0.5
    assert p01 == 0.01
    assert p99 == 0.99
