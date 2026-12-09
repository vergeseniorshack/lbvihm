# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for pure forecast evaluation metrics."""

from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas import Series

from src.config import Cfg
from src.metrics import (
    bias,
    interval_coverage,
    mape,
    mean_interval_width,
    pinball,
    quantile_coverage,
    wape,
)

DEMAND = st.floats(min_value=0.0, max_value=1_000_000.0, allow_nan=False, allow_infinity=False)
POSITIVE_DEMAND = st.floats(min_value=0.001, max_value=1_000_000.0, allow_nan=False, allow_infinity=False)
FORECAST = st.floats(
    min_value=-1_000_000.0,
    max_value=1_000_000.0,
    allow_nan=False,
    allow_infinity=False,
)
EMPTY_ERROR = "empty|0 sample"
LENGTH_ERROR = "length|samples|numbers"
NONFINITE_ERROR = "finite|NaN|infinity"


def test_point_metrics_match_hand_calculations() -> None:
    """Point metrics use q50-like positional forecasts."""
    actual = Series([2.0, 1.0, 4.0])
    forecast = Series([3.0, 2.0, 5.0])

    assert wape(actual, forecast) == pytest.approx(3 / Cfg.DAYS)
    assert mape(actual, forecast) == pytest.approx(Cfg.DAYS / 12)
    assert bias(actual, forecast) == pytest.approx(3 / Cfg.DAYS)


def test_zero_demand_returns_nan_for_undefined_point_metrics() -> None:
    """Undefined point metrics return NaN."""
    actual = Series([0.0, 0.0])
    forecast = Series([1.0, 2.0])

    assert np.isnan(wape(actual, forecast))
    assert np.isnan(bias(actual, forecast))
    assert np.isnan(mape(actual, forecast))


@given(
    zero_forecast=FORECAST,
    nonzero_rows=st.lists(st.tuples(POSITIVE_DEMAND, FORECAST), min_size=1, max_size=49),
)
def test_mape_excludes_zero_actuals_without_hiding_nonzero_errors(
    zero_forecast: float, nonzero_rows: list[tuple[float, float]]
) -> None:
    """MAPE excludes zero actuals because their percentage errors are undefined."""
    actual_values = np.asarray([0.0, *(row[0] for row in nonzero_rows)])
    forecast_values = np.asarray([zero_forecast, *(row[1] for row in nonzero_rows)])
    expected = np.abs((actual_values[1:] - forecast_values[1:]) / actual_values[1:]).mean()

    assert mape(Series(actual_values), Series(forecast_values)) == pytest.approx(expected)


@given(
    first_row=st.tuples(POSITIVE_DEMAND, FORECAST),
    remaining_rows=st.lists(st.tuples(DEMAND, FORECAST), max_size=49),
)
def test_wape_and_bias_match_defining_formulas(
    first_row: tuple[float, float], remaining_rows: list[tuple[float, float]]
) -> None:
    """Aggregate point metrics include zero demand and finite negative forecasts."""
    rows = [first_row, *remaining_rows]
    actual_values = np.asarray([row[0] for row in rows])
    forecast_values = np.asarray([row[1] for row in rows])
    actual = Series(actual_values)
    forecast = Series(forecast_values)
    scale = np.abs(actual_values).sum()

    assert wape(actual, forecast) == pytest.approx(np.abs(actual_values - forecast_values).sum() / scale)
    assert bias(actual, forecast) == pytest.approx((forecast_values - actual_values).sum() / scale)


@pytest.mark.parametrize(
    ("quantile", "expected"),
    [
        (0.1, 0.55),
        (0.5, 0.75),
        (0.9, 0.95),
    ],
)
def test_pinball_matches_hand_calculation(quantile: float, expected: float) -> None:
    """Pinball supports every forecast quantile.

    Arguments:
        quantile: evaluated quantile.
        expected: hand-calculated loss.
    """
    assert pinball(Series([2.0, 2.0]), Series([0.0, 3.0]), quantile=quantile) == pytest.approx(expected)


@given(
    rows=st.lists(st.tuples(DEMAND, FORECAST), min_size=1, max_size=50),
    quantile=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_pinball_matches_defining_formula(rows: list[tuple[float, float]], quantile: float) -> None:
    """Pinball retains the correct asymmetric penalty at every quantile."""
    actual_values = np.asarray([row[0] for row in rows])
    forecast_values = np.asarray([row[1] for row in rows])
    errors = actual_values - forecast_values
    expected = np.maximum(quantile * errors, (quantile - 1) * errors).mean()

    assert pinball(Series(actual_values), Series(forecast_values), quantile=quantile) == pytest.approx(
        expected
    )


def test_interval_and_quantile_coverage_match_hand_calculations() -> None:
    """Coverage metrics include observations equal to their bounds."""
    actual = Series([1.0, 2.0, 3.0])

    assert interval_coverage(
        actual,
        Series([0.0, 2.0, 4.0]),
        Series([2.0, 2.0, 5.0]),
    ) == pytest.approx(2 / 3)
    assert mean_interval_width(
        Series([0.0, 2.0, 4.0]),
        Series([2.0, 2.0, 5.0]),
    ) == pytest.approx(1.0)
    assert quantile_coverage(actual, Series([1.0, 1.0, 4.0])) == pytest.approx(2 / 3)


@given(rows=st.lists(st.tuples(DEMAND, FORECAST), min_size=1, max_size=50))
def test_quantile_coverage_matches_one_sided_formula(rows: list[tuple[float, float]]) -> None:
    """Quantile coverage is the empirical fraction at or below the forecast."""
    actual_values = np.asarray([row[0] for row in rows])
    forecast_values = np.asarray([row[1] for row in rows])
    expected = (actual_values <= forecast_values).mean()

    result = quantile_coverage(Series(actual_values), Series(forecast_values))

    assert result == pytest.approx(expected)
    assert 0.0 <= result <= 1.0


@given(rows=st.lists(st.tuples(DEMAND, FORECAST, DEMAND), min_size=1, max_size=50))
def test_interval_coverage_matches_inclusive_formula(rows: list[tuple[float, float, float]]) -> None:
    """Interval coverage remains an inclusive empirical fraction."""
    actual_values = np.asarray([row[0] for row in rows])
    lower_values = np.asarray([row[1] for row in rows])
    upper_values = lower_values + np.asarray([row[2] for row in rows])
    expected = ((actual_values >= lower_values) & (actual_values <= upper_values)).mean()

    result = interval_coverage(Series(actual_values), Series(lower_values), Series(upper_values))

    assert result == pytest.approx(expected)
    assert 0.0 <= result <= 1.0


@given(rows=st.lists(st.tuples(FORECAST, DEMAND), min_size=1, max_size=50))
def test_mean_interval_width_matches_defining_formula(
    rows: list[tuple[float, float]],
) -> None:
    """Mean width averages the positional distance between ordered bounds."""
    lower_values = np.asarray([row[0] for row in rows])
    upper_values = lower_values + np.asarray([row[1] for row in rows])

    result = mean_interval_width(Series(lower_values), Series(upper_values))

    assert result == pytest.approx((upper_values - lower_values).mean())
    assert result >= 0


def test_metrics_compare_series_positionally() -> None:
    """Unrelated pandas indexes do not realign already joined observations."""
    actual = Series([2.0, 4.0], index=[10, 11])
    forecast = Series([1.0, 6.0], index=[20, 21])
    lower = Series([1.0, 5.0], index=[30, 31])
    upper = Series([2.0, 6.0], index=[40, 41])

    assert wape(actual, forecast) == pytest.approx(0.5)
    assert bias(actual, forecast) == pytest.approx(1 / 6)
    assert mape(actual, forecast) == pytest.approx(0.5)
    assert pinball(actual, forecast, quantile=0.5) == pytest.approx(0.75)
    assert quantile_coverage(actual, forecast) == pytest.approx(0.5)
    assert interval_coverage(actual, lower, upper) == pytest.approx(0.5)
    assert mean_interval_width(lower, upper) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [bias, mape, quantile_coverage, wape],
    ids=["bias", "mape", "quantile-coverage", "wape"],
)
def test_pair_metrics_reject_different_lengths(metric: Callable[[Series, Series], float]) -> None:
    """Point and one-sided metrics reject inconsistent sample counts."""
    actual = Series([1.0])
    forecast = Series([1.0, 2.0])

    with pytest.raises(ValueError, match=LENGTH_ERROR):
        metric(actual, forecast)


def test_pinball_rejects_different_lengths() -> None:
    """Pinball rejects inconsistent sample counts."""
    actual = Series([1.0])
    forecast = Series([1.0, 2.0])

    with pytest.raises(ValueError, match=LENGTH_ERROR):
        pinball(actual, forecast, quantile=0.5)


def test_interval_metrics_reject_different_lengths() -> None:
    """Interval metrics reject inconsistent sample counts."""
    actual = Series([1.0])
    forecast = Series([1.0, 2.0])

    with pytest.raises(ValueError, match=LENGTH_ERROR):
        interval_coverage(actual, forecast, forecast)
    with pytest.raises(ValueError, match=LENGTH_ERROR):
        mean_interval_width(actual, forecast)


@pytest.mark.parametrize(
    "metric",
    [bias, mape, quantile_coverage, wape],
    ids=["bias", "mape", "quantile-coverage", "wape"],
)
def test_pair_metrics_reject_empty_samples(metric: Callable[[Series, Series], float]) -> None:
    """An empirical point or one-sided metric requires an observation."""
    empty = Series(dtype=float)

    with pytest.raises(ValueError, match=EMPTY_ERROR):
        metric(empty, empty)


def test_pinball_rejects_empty_samples() -> None:
    """Pinball requires at least one observation."""
    empty = Series(dtype=float)

    with pytest.raises(ValueError, match=EMPTY_ERROR):
        pinball(empty, empty, quantile=0.5)


def test_interval_metrics_reject_empty_samples() -> None:
    """Interval metrics require at least one observation."""
    empty = Series(dtype=float)

    with pytest.raises(ValueError, match=EMPTY_ERROR):
        interval_coverage(empty, empty, empty)
    with pytest.raises(ValueError, match=EMPTY_ERROR):
        mean_interval_width(empty, empty)


@pytest.mark.parametrize(
    "metric",
    [bias, mape, quantile_coverage, wape],
    ids=["bias", "mape", "quantile-coverage", "wape"],
)
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("invalid_side", ["actual", "forecast"])
def test_pair_metrics_reject_nonfinite_values(
    metric: Callable[[Series, Series], float], invalid: float, invalid_side: str
) -> None:
    """Non-finite actuals and forecasts cannot silently change scores."""
    actual = Series([1.0, invalid]) if invalid_side == "actual" else Series([1.0, 2.0])
    forecast = Series([1.0, invalid]) if invalid_side == "forecast" else Series([1.0, 2.0])

    with pytest.raises(ValueError, match=NONFINITE_ERROR):
        metric(actual, forecast)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("invalid_side", ["actual", "forecast"])
def test_pinball_rejects_nonfinite_values(invalid: float, invalid_side: str) -> None:
    """Pinball rejects non-finite actuals and forecasts."""
    actual = Series([1.0, invalid]) if invalid_side == "actual" else Series([1.0, 2.0])
    forecast = Series([1.0, invalid]) if invalid_side == "forecast" else Series([1.0, 2.0])

    with pytest.raises(ValueError, match=NONFINITE_ERROR):
        pinball(actual, forecast, quantile=0.5)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("invalid_side", ["actual", "lower", "upper"])
def test_interval_coverage_rejects_nonfinite_values(invalid: float, invalid_side: str) -> None:
    """Interval coverage rejects non-finite actuals and bounds."""
    valid = Series([1.0, 2.0])
    bad = Series([1.0, invalid])

    with pytest.raises(ValueError, match=NONFINITE_ERROR):
        interval_coverage(
            bad if invalid_side == "actual" else valid,
            bad if invalid_side == "lower" else valid,
            bad if invalid_side == "upper" else valid,
        )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "negative-inf"])
@pytest.mark.parametrize("invalid_side", ["lower", "upper"])
def test_mean_interval_width_rejects_nonfinite_values(
    invalid: float,
    invalid_side: str,
) -> None:
    """Mean width rejects non-finite bounds."""
    valid = Series([1.0, 2.0])
    bad = Series([1.0, invalid])

    with pytest.raises(ValueError, match=NONFINITE_ERROR):
        mean_interval_width(
            bad if invalid_side == "lower" else valid,
            bad if invalid_side == "upper" else valid,
        )


@pytest.mark.parametrize("quantile", [-0.1, 1.1])
def test_pinball_rejects_invalid_quantile(quantile: float) -> None:
    """Quantiles must represent probabilities.

    Arguments:
        quantile: invalid quantile.
    """
    with pytest.raises(ValueError, match="range"):
        pinball(Series([1.0]), Series([1.0]), quantile=quantile)


def test_interval_metrics_reject_crossed_interval() -> None:
    """An interval lower bound cannot exceed its upper bound."""
    with pytest.raises(ValueError, match="lower forecast"):
        interval_coverage(Series([1.0]), Series([2.0]), Series([1.0]))
    with pytest.raises(ValueError, match="lower forecast"):
        mean_interval_width(Series([2.0]), Series([1.0]))
