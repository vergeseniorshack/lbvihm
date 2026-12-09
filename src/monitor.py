"""Compare recent forecast origins against earlier ones to decide when to retrain."""

from math import inf, isfinite
from pathlib import Path

from pandas import DataFrame, DatetimeIndex, Series, concat

from src.config import Cfg
from src.metrics import bias, interval_coverage, wape

RECENT_ORIGIN_COUNT = 4
WAPE_DEGRADATION_LIMIT = 0.20
NOMINAL_INTERVAL_COVERAGE = 0.80
INTERVAL_COVERAGE_TOLERANCE = 0.05
BIAS_LIMIT = 0.10
SERIES_LOSS_LIMIT = 0.05

ORIGIN = "origin"
SIGNALS_FILE = "monitoring_signals.csv"
SIGNAL_COLUMNS = ["model", "signal", "value", "threshold", "breached"]


def series_per_origin(forecasts: DataFrame) -> Series:
    """Count the distinct series scored at each origin separately.

    Counting the union across a whole window hides a fresh dropout: a SKU that vanishes from only the
    latest origin still appears in the window's union, so the loss reads as zero.

    Arguments:
        forecasts: keyed row-level forecasts

    Returns:
        Series: number of distinct product_id and distribution center pairs, indexed by origin.
    """
    return forecasts.drop_duplicates([ORIGIN, Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]).groupby(ORIGIN).size()


def relative_change(recent: float, baseline: float) -> float:
    """Measure a recent score against an earlier one, tolerating a flawless baseline.

    A baseline WAPE of exactly zero is a perfect forecast, not missing demand. Dividing by it would
    fail, so any recent error at all is reported as unbounded degradation and left for the threshold
    to judge. That keeps "the baseline was perfect and no longer is" a breach rather than a crash.

    Arguments:
        recent: the recent window's score
        baseline: the earlier window's score

    Returns:
        float: recent over baseline minus one, or infinity when a perfect baseline has degraded.
    """
    if baseline > 0:
        return recent / baseline - 1
    return 0.0 if recent == 0 else inf


def split_recent_origins(
    forecasts: DataFrame, recent_origin_count: int = RECENT_ORIGIN_COUNT
) -> tuple[DataFrame, DataFrame]:
    """Split backtest rows into an earlier baseline window and the most recent origins.

    Arguments:
        forecasts: keyed row-level forecasts returned by 'backtest'
        recent_origin_count: trailing origins that form the recent window

    Returns:
        tuple[DataFrame, DataFrame]: baseline rows, then recent rows.

    Raises:
        ValueError: if the count is not positive, or leaves no earlier origins to compare against.
    """
    if recent_origin_count < 1:
        raise ValueError("recent_origin_count must be positive")

    origins = forecasts[ORIGIN].drop_duplicates().sort_values()
    if len(origins) <= recent_origin_count:
        raise ValueError(f"need more than {recent_origin_count} origins to compare, got {len(origins)}")

    is_recent = forecasts[ORIGIN].ge(origins.iloc[-recent_origin_count])
    return forecasts.loc[~is_recent], forecasts.loc[is_recent]


def monitor_backtest(forecasts: DataFrame, recent_origin_count: int = RECENT_ORIGIN_COUNT) -> DataFrame:
    """Score the recent origins against the earlier ones and flag every threshold breach.

    Each window is pooled before dividing, never averaged across origins. 'pool_metrics' documents
    why: WAPE and bias are ratios of sums, so the mean of a per-origin column answers a different
    question and the mean of per-origin bias can carry the opposite sign.

    A window with no demand scores NaN, and 'NaN > limit' is False, so leaving it in would report a
    clean bill of health for a series that has stopped selling. Both windows are checked instead.
    WAPE and bias divide by the same total demand, so one check covers both. A window that has demand
    but zero error is a different case, handled by 'relative_change' rather than rejected.

    Blind spot: an origin missing from 'forecasts' altogether shifts the window silently. Nothing
    here knows the intended origin grid, so freshness of the grid itself belongs to the caller.

    Arguments:
        forecasts: keyed row-level forecasts returned by 'backtest'
        recent_origin_count: trailing origins that form the recent window

    Returns:
        DataFrame: one row per signal, holding its value, threshold, and whether it breached.

    Raises:
        ValueError: if the forecasts carry no interval to monitor, or a window scores no demand.
    """
    missing_bounds = [column for column in ("q10", "q90") if column not in forecasts]
    if missing_bounds:
        raise ValueError(f"monitoring needs interval forecasts, missing {missing_bounds}")

    baseline, recent = split_recent_origins(forecasts, recent_origin_count)
    baseline_wape = wape(baseline[Cfg.SALES_UNITS], baseline["q50"])
    recent_wape = wape(recent[Cfg.SALES_UNITS], recent["q50"])
    if not isfinite(baseline_wape) or not isfinite(recent_wape):
        raise ValueError("a monitored window carries no demand, so degradation cannot be measured")

    wape_change = relative_change(recent_wape, baseline_wape)
    coverage_error = (
        interval_coverage(recent[Cfg.SALES_UNITS], recent["q10"], recent["q90"]) - NOMINAL_INTERVAL_COVERAGE
    )
    recent_bias = bias(recent[Cfg.SALES_UNITS], recent["q50"])
    # Compare aggregate counts because one bad origin cannot hide in a union.
    # SKU identity is not tracked.
    series_change = float(series_per_origin(recent).min() / series_per_origin(baseline).median()) - 1

    return DataFrame([
        {
            "signal": "wape_degradation",
            "value": wape_change,
            "threshold": WAPE_DEGRADATION_LIMIT,
            "breached": wape_change > WAPE_DEGRADATION_LIMIT,
        },
        {
            "signal": "interval_coverage_error",
            "value": coverage_error,
            "threshold": INTERVAL_COVERAGE_TOLERANCE,
            "breached": abs(coverage_error) > INTERVAL_COVERAGE_TOLERANCE,
        },
        {
            "signal": "bias",
            "value": recent_bias,
            "threshold": BIAS_LIMIT,
            "breached": abs(recent_bias) > BIAS_LIMIT,
        },
        {
            "signal": "series_loss",
            "value": series_change,
            "threshold": -SERIES_LOSS_LIMIT,
            "breached": series_change < -SERIES_LOSS_LIMIT,
        },
    ])


def retraining_recommended(signals: DataFrame) -> bool:
    """Decide whether any monitored signal has breached its threshold.

    Arguments:
        signals: signal rows returned by 'monitor_backtest'

    Returns:
        bool: True when at least one signal breached.
    """
    return bool(signals["breached"].any())


def main(
    backtests: dict[str, DataFrame],
    expected_origins: DatetimeIndex,
    output_dir: Path = Cfg.DATA_DIR / "output",
) -> None:
    """Monitor the current run's backtests, report the signals, and write them out.

    Every model is monitored rather than only the selected one, because a signal that fires on the
    challengers as well points at the data rather than at the winning model.

    The printed verdict names every breach, because a scheduler needs the one boolean from
    'retraining_recommended' but a person reading the console needs to know which signal fired.

    Arguments:
        backtests: current run's row-level forecasts keyed by model name.
        expected_origins: complete origin grid requested by the current run.
        output_dir: directory where monitoring signals are written.

    Raises:
        ValueError: if no backtests are supplied or a model has the wrong origin grid.
    """
    if not backtests:
        raise ValueError("no backtests from the current run to monitor")

    expected_grid = expected_origins.drop_duplicates().sort_values()
    monitored: list[DataFrame] = []
    for model, forecasts in sorted(backtests.items()):
        actual_grid = DatetimeIndex(forecasts[ORIGIN].drop_duplicates()).sort_values()
        if not actual_grid.equals(expected_grid):
            missing = expected_grid.difference(actual_grid).strftime("%Y-%m-%d").tolist()
            unexpected = actual_grid.difference(expected_grid).strftime("%Y-%m-%d").tolist()
            raise ValueError(f"{model} origin grid mismatch: missing={missing}, unexpected={unexpected}")
        monitored.append(monitor_backtest(forecasts).assign(model=model))
    signals = concat(monitored, ignore_index=True)[SIGNAL_COLUMNS]

    breached = signals.loc[signals["breached"], ["model", "signal"]]
    verdict = "retraining recommended" if retraining_recommended(signals) else "no action needed"
    print(f"\nDrift monitoring, last {RECENT_ORIGIN_COUNT} origins compared with every earlier origin")
    print(signals.to_string(index=False))
    print(f"Verdict: {len(breached)} of {len(signals)} signals breached, {verdict}")
    for model, signal in breached.itertuples(index=False):
        print(f"  {model}: {signal}")
    signals.to_csv(output_dir / SIGNALS_FILE, index=False)
