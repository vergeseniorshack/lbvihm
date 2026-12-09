# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the drift signals that decide when the pipeline should be retrained.

Nothing here doubles a metric. Every frame is built so its pooled WAPE, bias, and coverage are known
by hand, and each test states the number a wrong implementation would produce instead.
"""

from pathlib import Path

import pytest
from pandas import DataFrame, Timestamp, concat, date_range, read_csv

from src import monitor
from src.config import Cfg
from src.monitor import (
    ORIGIN,
    SIGNAL_COLUMNS,
    monitor_backtest,
    retraining_recommended,
    series_per_origin,
    split_recent_origins,
)

WIDE_UPPER_BOUND = 1_000_000.0


def row(
    origin: str, actual: float, median: float, *, product_id: str = "A", covered: bool = True
) -> DataFrame:
    """One forecast row whose interval either contains its actual or sits entirely below it.

    Arguments:
        origin: forecast origin this row belongs to.
        actual: observed demand.
        median: the q50 forecast.
        product_id: series identifier, so a window can gain or lose series.
        covered: whether the 80% interval contains the actual.

    Returns:
        DataFrame: a single keyed forecast row carrying q10, q50, and q90.
    """
    return DataFrame({
        ORIGIN: [Timestamp(origin)],
        Cfg.DATE: [Timestamp(origin)],
        Cfg.PRODUCT_ID: [product_id],
        Cfg.DISTRIBUTION_CENTER: ["DC1"],
        Cfg.SALES_UNITS: [actual],
        "q10": [0.0],
        "q50": [median],
        "q90": [WIDE_UPPER_BOUND if covered else actual - 1.0],
    })


def build(*windows: DataFrame) -> DataFrame:
    """Stack forecast rows into one backtest table.

    Arguments:
        windows: row frames to concatenate, earliest origin first.

    Returns:
        DataFrame: the combined backtest table.
    """
    return concat(windows, ignore_index=True)


def steady(origins: tuple[str, ...], actual: float = 100.0, median: float = 75.0) -> DataFrame:
    """Build one identical row per origin, so a window's WAPE is exactly `|actual - median| / actual`.

    Arguments:
        origins: origin dates to emit.
        actual: observed demand on every row.
        median: the q50 forecast on every row.

    Returns:
        DataFrame: one forecast row per origin.
    """
    return build(*[row(origin, actual, median) for origin in origins])


BASELINE_ORIGINS = ("2026-01-05", "2026-01-12")
RECENT_ORIGINS = ("2026-01-19", "2026-01-26")


def signals_for(forecasts: DataFrame, recent_origin_count: int = 2) -> DataFrame:
    """Monitor a table and index the result by signal name.

    Arguments:
        forecasts: the backtest table to monitor.
        recent_origin_count: trailing origins forming the recent window.

    Returns:
        DataFrame: signal rows indexed by name.
    """
    return monitor_backtest(forecasts, recent_origin_count).set_index("signal")


def value_of(signals: DataFrame, signal: str) -> float:
    """Read one signal's measured value.

    Arguments:
        signals: signal rows indexed by name.
        signal: the signal to read.

    Returns:
        float: the measured value.
    """
    return float(signals["value"].loc[signal])


def breached(signals: DataFrame, signal: str) -> bool:
    """Read whether one signal breached its threshold.

    Arguments:
        signals: signal rows indexed by name.
        signal: the signal to read.

    Returns:
        bool: True when the signal breached.
    """
    return bool(signals["breached"].loc[signal])


def test_split_takes_the_trailing_origins_and_leaves_the_rest_as_baseline() -> None:
    """The recent window is the last N origins by date, not the last N rows in file order."""
    origins = [str(day.date()) for day in date_range("2026-01-05", periods=6, freq="7D")]
    shuffled = build(*[row(origin, 10.0, 9.0) for origin in reversed(origins)])

    baseline, recent = split_recent_origins(shuffled, 2)

    assert sorted(str(value.date()) for value in baseline[ORIGIN]) == origins[:4]
    assert sorted(str(value.date()) for value in recent[ORIGIN]) == origins[4:]


@pytest.mark.parametrize(
    ("recent_origin_count", "message"),
    [(0, "must be positive"), (-1, "must be positive"), (2, "need more than")],
)
def test_split_rejects_windows_it_cannot_compare(recent_origin_count: int, message: str) -> None:
    """Two origins cannot be split into a recent window and something to compare it against."""
    forecasts = steady(BASELINE_ORIGINS)

    with pytest.raises(ValueError, match=message):
        split_recent_origins(forecasts, recent_origin_count)


def test_wape_degradation_pools_rows_instead_of_averaging_origins() -> None:
    """Pooling and averaging disagree here, and only one of them is right.

    The baseline forecasts 90 against 100 twice, so its pooled WAPE is 0.10. The recent window holds
    one tiny series that missed by 100% (actual 1, forecast 2) and one large series that missed by
    11% (actual 100, forecast 89). Pooled, the recent WAPE is 12/101 = 0.1188, a 18.8% degradation
    that sits under the 20% limit. Averaging the two per-origin WAPEs would give (1.00 + 0.11) / 2 =
    0.555, a 455% degradation, and would raise a false alarm off a series selling one unit a day.
    """
    forecasts = build(
        steady(BASELINE_ORIGINS, actual=100.0, median=90.0),
        row(RECENT_ORIGINS[0], 1.0, 2.0),
        row(RECENT_ORIGINS[1], 100.0, 89.0),
    )

    signals = signals_for(forecasts)

    assert value_of(signals, "wape_degradation") == pytest.approx(12 / 101 / 0.10 - 1)
    assert not breached(signals, "wape_degradation")


def test_wape_degradation_breaches_only_above_its_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limit is exclusive: landing exactly on it is not yet a breach.

    A ratio of two arbitrary decimals cannot be compared exactly in binary, so the limit is moved to
    a value the arithmetic can hit exactly. Baseline WAPE is 25/100 and recent is 50/100, so the
    change is exactly 1.0. Only the operator is under test, while the shipped limit is unchanged.
    """
    monkeypatch.setattr(monitor, "WAPE_DEGRADATION_LIMIT", 1.0)
    baseline = steady(BASELINE_ORIGINS, actual=100.0, median=75.0)

    at_limit = signals_for(build(baseline, steady(RECENT_ORIGINS, actual=100.0, median=50.0)))
    above_limit = signals_for(build(baseline, steady(RECENT_ORIGINS, actual=100.0, median=25.0)))

    assert value_of(at_limit, "wape_degradation") == pytest.approx(1.0)
    assert not breached(at_limit, "wape_degradation")
    assert value_of(above_limit, "wape_degradation") == pytest.approx(2.0)
    assert breached(above_limit, "wape_degradation")


def test_interval_coverage_error_breaches_in_both_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interval that is too wide is as wrong as one that is too narrow, and both must fire.

    Seven of eight recent rows land inside the interval, so coverage is 0.875 against a nominal
    0.75 -- an error of exactly 0.125, which is not yet a breach of a 0.125 tolerance.
    """
    monkeypatch.setattr(monitor, "NOMINAL_INTERVAL_COVERAGE", 0.75)
    monkeypatch.setattr(monitor, "INTERVAL_COVERAGE_TOLERANCE", 0.125)
    baseline = steady(BASELINE_ORIGINS)
    covered = [row(RECENT_ORIGINS[0], 100.0, 75.0) for _ in range(Cfg.DAYS)]

    uncovered = [row(RECENT_ORIGINS[1], 100.0, 75.0, covered=False) for _ in range(4)]

    at_limit = signals_for(build(baseline, *covered, uncovered[0]))
    too_wide = signals_for(build(baseline, *covered, row(RECENT_ORIGINS[1], 100.0, 75.0)))
    too_narrow = signals_for(build(baseline, *covered[:4], *uncovered))

    assert value_of(at_limit, "interval_coverage_error") == pytest.approx(0.125)
    assert not breached(at_limit, "interval_coverage_error")
    # A band containing every actual is as mislabelled as one containing too few, and this is the
    # direction the shipped AutoARIMA band actually breaches in.
    assert value_of(too_wide, "interval_coverage_error") == pytest.approx(0.25)
    assert breached(too_wide, "interval_coverage_error")
    assert value_of(too_narrow, "interval_coverage_error") == pytest.approx(-0.25)
    assert breached(too_narrow, "interval_coverage_error")


def test_bias_breaches_on_persistent_error_in_either_direction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bias keeps its sign, so a signal that only watched magnitude would miss which way it leans.

    The recent window sells 4 and 4 while forecasting 5 and 4, so bias is exactly 1/8 -- an
    overforecast landing on a 0.125 limit. Doubling the miss breaches, and mirroring it breaches
    negative, which is the case a WAPE-only monitor cannot see at all.
    """
    monkeypatch.setattr(monitor, "BIAS_LIMIT", 0.125)
    baseline = steady(BASELINE_ORIGINS)

    at_limit = signals_for(
        build(baseline, row(RECENT_ORIGINS[0], 4.0, 5.0), row(RECENT_ORIGINS[1], 4.0, 4.0))
    )
    over_forecast = signals_for(
        build(baseline, row(RECENT_ORIGINS[0], 4.0, 5.0), row(RECENT_ORIGINS[1], 4.0, 5.0))
    )
    under_forecast = signals_for(
        build(baseline, row(RECENT_ORIGINS[0], 4.0, 3.0), row(RECENT_ORIGINS[1], 4.0, 3.0))
    )

    assert value_of(at_limit, "bias") == pytest.approx(0.125)
    assert not breached(at_limit, "bias")
    assert value_of(over_forecast, "bias") == pytest.approx(0.25)
    assert breached(over_forecast, "bias")
    assert value_of(under_forecast, "bias") == pytest.approx(-0.25)
    assert breached(under_forecast, "bias")


LABELS = "ABCDEFGHIJ"


def full_origin(origin: str, series_count: int) -> DataFrame:
    """Build one origin carrying a given number of distinct series.

    Arguments:
        origin: the forecast origin to emit.
        series_count: how many distinct products appear at that origin.

    Returns:
        DataFrame: one row per series at that origin.
    """
    return build(*[row(origin, 100.0, 75.0, product_id=product_id) for product_id in LABELS[:series_count]])


def test_series_loss_breaches_only_when_series_disappear(monkeypatch: pytest.MonkeyPatch) -> None:
    """Series silently dropping out is invisible to every accuracy metric, which scores what remains.

    Eight series per baseline origin falling to seven is exactly -0.125. Growing the aggregate count
    to ten verifies that gaining series never breaches.
    """
    monkeypatch.setattr(monitor, "SERIES_LOSS_LIMIT", 0.125)
    baseline = build(*[full_origin(origin, 8) for origin in BASELINE_ORIGINS])

    at_limit = signals_for(build(baseline, *[full_origin(origin, Cfg.DAYS) for origin in RECENT_ORIGINS]))
    lost_more = signals_for(build(baseline, *[full_origin(origin, 6) for origin in RECENT_ORIGINS]))
    gained = signals_for(build(baseline, *[full_origin(origin, 10) for origin in RECENT_ORIGINS]))

    assert value_of(at_limit, "series_loss") == pytest.approx(-0.125)
    assert not breached(at_limit, "series_loss")
    assert value_of(lost_more, "series_loss") == pytest.approx(-0.25)
    assert breached(lost_more, "series_loss")
    assert value_of(gained, "series_loss") == pytest.approx(0.25)
    assert not breached(gained, "series_loss")


def test_series_loss_sees_a_dropout_at_the_latest_origin_alone() -> None:
    """A SKU that vanishes from only the newest origin is the case worth catching, and the earliest.

    Counting the union of series across the whole recent window would still find it in the earlier
    recent origins and report exactly zero loss. Per-origin counts catch it: the recent window's worst
    origin holds 4 of 8 series, a 50% loss, against baseline origins that all hold 8.
    """
    baseline = build(*[full_origin(origin, 8) for origin in BASELINE_ORIGINS])
    intact, depleted = RECENT_ORIGINS

    recent = build(full_origin(intact, 8), full_origin(depleted, 4))
    signals = signals_for(build(baseline, recent))

    assert series_per_origin(recent).tolist() == [8, 4]
    assert value_of(signals, "series_loss") == pytest.approx(-0.5)
    assert breached(signals, "series_loss")


def test_a_flawless_baseline_that_degrades_is_a_breach_not_a_crash() -> None:
    """Zero baseline error means a perfect forecast, not missing demand -- the two must not be conflated.

    Dividing by it would fail, so the degradation is reported as unbounded and the threshold judges it.
    """
    forecasts = build(
        steady(BASELINE_ORIGINS, actual=100.0, median=100.0),
        steady(RECENT_ORIGINS, actual=100.0, median=90.0),
    )

    signals = signals_for(forecasts)

    assert value_of(signals, "wape_degradation") == float("inf")
    assert breached(signals, "wape_degradation")
    assert retraining_recommended(monitor_backtest(forecasts, 2))


def test_a_flawless_baseline_that_stays_flawless_is_not_a_breach() -> None:
    """Nothing has changed, so unbounded degradation would be the wrong reading of zero over zero."""
    forecasts = steady(BASELINE_ORIGINS + RECENT_ORIGINS, actual=100.0, median=100.0)

    signals = signals_for(forecasts)

    assert value_of(signals, "wape_degradation") == pytest.approx(0.0)
    assert not breached(signals, "wape_degradation")


@pytest.mark.parametrize("dropped", [["q10"], ["q90"], ["q10", "q90"]])
def test_monitoring_needs_an_interval_to_monitor(dropped: list[str]) -> None:
    """A point-forecast table names the columns it is missing rather than raising a bare KeyError."""
    forecasts = build(steady(BASELINE_ORIGINS), steady(RECENT_ORIGINS)).drop(columns=dropped)

    with pytest.raises(ValueError, match="monitoring needs interval forecasts") as rejection:
        monitor_backtest(forecasts, 2)

    assert str(rejection.value).endswith(str(dropped))


@pytest.mark.parametrize("window", [BASELINE_ORIGINS, RECENT_ORIGINS])
def test_a_window_without_demand_is_an_error_not_a_clean_bill_of_health(window: tuple[str, ...]) -> None:
    """WAPE is NaN with no demand, and `NaN > limit` is False, which would silently report no breach."""
    forecasts = build(
        steady(BASELINE_ORIGINS, actual=0.0 if window is BASELINE_ORIGINS else 100.0),
        steady(RECENT_ORIGINS, actual=0.0 if window is RECENT_ORIGINS else 100.0),
    )

    with pytest.raises(ValueError, match="carries no demand"):
        monitor_backtest(forecasts, 2)


def test_retraining_is_recommended_only_once_something_breaches() -> None:
    """One breach is enough, because the signals watch different failure modes."""
    assert not retraining_recommended(DataFrame({"breached": [False, False]}))
    assert retraining_recommended(DataFrame({"breached": [False, True]}))


def test_main_writes_one_signal_table_covering_every_model(tmp_path: Path) -> None:
    """Every backtest from the current run is monitored."""
    origins = date_range("2026-01-05", periods=5, freq="7D")
    backtests = {
        model_name: steady(tuple(str(day.date()) for day in origins))
        for model_name in ("auto_arima", "seasonal_naive")
    }

    monitor.main(backtests, origins, tmp_path)

    signals = read_csv(tmp_path / "monitoring_signals.csv")
    assert signals.columns.tolist() == SIGNAL_COLUMNS
    assert signals["model"].tolist() == ["auto_arima"] * 4 + ["seasonal_naive"] * 4
    assert set(signals["signal"]) == {"wape_degradation", "interval_coverage_error", "bias", "series_loss"}


def test_main_says_so_when_there_is_nothing_to_monitor(tmp_path: Path) -> None:
    """An empty current run is not a passing monitor."""
    with pytest.raises(ValueError, match="no backtests"):
        monitor.main({}, date_range("2026-01-05", periods=5, freq="7D"), tmp_path)


@pytest.mark.parametrize("grid_change", ["missing", "extra"])
def test_main_rejects_an_unexpected_origin_grid(tmp_path: Path, grid_change: str) -> None:
    """Monitoring compares the current backtest against the grid requested by the run."""
    expected = date_range("2026-01-05", periods=5, freq="7D")
    actual = (
        expected[:-1] if grid_change == "missing" else expected.append(date_range("2026-02-09", periods=1))
    )
    backtest = steady(tuple(str(day.date()) for day in actual))

    with pytest.raises(ValueError, match="lightgbm origin grid"):
        monitor.main({"lightgbm": backtest}, expected, tmp_path)
