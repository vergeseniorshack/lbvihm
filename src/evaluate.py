"""Orchestrate leakage-safe rolling-origin model evaluation."""

from datetime import timedelta
from warnings import warn

from pandas import DataFrame, DatetimeIndex, Timestamp, concat

from src.config import Cfg
from src.forecast import BaseForecastModel
from src.metrics import bias, interval_coverage, mape, mean_interval_width, pinball, quantile_coverage, wape


def select_scorable_holdout(
    training: DataFrame, holdout: DataFrame, origin: Timestamp, forecast_days: int
) -> DataFrame:
    """Keep the holdout rows of series that can be trained, and report the ones dropped.

    A series that first appears inside the horizon cannot be trained at this origin, so it is
    excluded and warned about rather than failing the fold for every series that can be scored.

    Arguments:
        training: rows before the origin
        holdout: rows inside the forecast horizon
        origin: first forecast date of this fold
        forecast_days: expected number of distinct holdout days per series

    Returns:
        DataFrame: holdout rows of the series that also appear in training.

    Raises:
        ValueError: if no series are eligible, a trainable series is missing, or a horizon is incomplete.
    """
    series_keys = [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
    eligible_series = training[series_keys].drop_duplicates()
    if eligible_series.empty:
        raise ValueError("no series are eligible for evaluation")

    holdout_series = holdout[series_keys].drop_duplicates()
    series_comparison = eligible_series.merge(
        holdout_series, on=series_keys, how="outer", indicator=True, validate="one_to_one"
    )
    if series_comparison["_merge"].eq("left_only").any():
        raise ValueError("holdout series do not match training series")

    cold_start_count = series_comparison["_merge"].eq("right_only").sum()
    if cold_start_count:
        warn(
            f"excluded {cold_start_count} cold-start series without training history "
            f"at origin {origin.date()}",
            stacklevel=3,
        )

    scorable = holdout.merge(eligible_series, on=series_keys, how="inner", validate="many_to_one")
    observed_days = scorable.groupby(series_keys)[Cfg.DATE].nunique()
    if observed_days.ne(forecast_days).any():
        raise ValueError("incomplete actual horizon")

    return scorable


def score_forecast_rows(rows: DataFrame) -> dict[str, object]:
    """Score one group of forecast rows against their actuals.

    This is the only place the metric set is assembled, so every scorecard carries the same columns.
    Interval metrics are added only when the model produced the quantiles they need.

    Arguments:
        rows: forecast rows sharing whatever grouping the caller chose

    Returns:
        dict[str, object]: metric name to value, in report order.
    """
    actual = rows[Cfg.SALES_UNITS]
    median_forecast = rows["q50"]
    scores: dict[str, object] = {
        "wape": wape(actual, median_forecast),
        "mape": mape(actual, median_forecast),
        "mape_excluded_rows": int(actual.eq(0).sum()),
        "bias": bias(actual, median_forecast),
        "pinball_q50": pinball(actual, median_forecast, quantile=0.5),
    }
    # validate_predictions already rejected a model that returns only one of the two bounds.
    if "q10" in rows:
        scores["pinball_q10"] = pinball(actual, rows["q10"], quantile=0.1)
        scores["pinball_q90"] = pinball(actual, rows["q90"], quantile=0.9)
        scores["q90_coverage"] = quantile_coverage(actual, rows["q90"])
        scores["interval_80_coverage"] = interval_coverage(actual, rows["q10"], rows["q90"])
        # Coverage alone cannot separate a well-aimed interval from a uselessly wide one.
        scores["mean_interval_width"] = mean_interval_width(rows["q10"], rows["q90"])

    return scores


def score_by_group(forecasts: DataFrame, group_columns: list[str]) -> DataFrame:
    """Score forecast rows once per group, pooling the rows inside each group before dividing.

    Arguments:
        forecasts: keyed row-level forecasts returned by 'backtest'
        group_columns: columns of 'forecasts' that define one reported row

    Returns:
        DataFrame: one row per group, holding the group columns and every metric available.
    """
    scored_groups: list[dict[str, object]] = []
    for group_key, group in forecasts.groupby(group_columns, sort=False):
        identifiers = dict(zip(group_columns, group_key, strict=True))
        scored_groups.append({**identifiers, **score_forecast_rows(group)})

    return DataFrame(scored_groups)


def equal_series_metrics(forecasts: DataFrame) -> DataFrame:
    """Average series-level WAPE and bias over the same events as the portfolio report.

    Rolling-origin repeats remain distinct forecast events. Rows are pooled inside each
    '(product_id, distribution center)' series before its ratio is calculated, then every defined series
    ratio receives
    one equal vote. A series with zero actual demand across every event has undefined WAPE and bias,
    so it is excluded from the means and counted explicitly.

    Arguments:
        forecasts: keyed row-level forecasts returned by 'backtest'

    Returns:
        DataFrame: one equal-series summary row with a fixed evidence-count schema.
    """
    series_metrics = score_by_group(forecasts, [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER])
    included = series_metrics.dropna(subset=["wape", "bias"])
    total_series = len(series_metrics)
    included_series = len(included)
    return DataFrame([
        {
            "mean_series_wape": included["wape"].mean(),
            "mean_series_bias": included["bias"].mean(),
            "forecast_rows": len(forecasts),
            "total_series": total_series,
            "included_series": included_series,
            "excluded_zero_demand_series": total_series - included_series,
        }
    ])


def pool_metrics(forecasts: DataFrame, group_columns: list[str]) -> DataFrame:
    """Score a portfolio view by pooling rows, and say how much evidence each row rests on.

    Ratio metrics do not survive averaging. Taking the mean of the per-series 'wape' column answers
    a different question than pooling, and the mean of the per-series 'bias' column can carry the
    opposite sign. Pool the rows here instead of averaging the per-series scorecard.

    Rolling origins overlap, so one calendar day forecast from four origins appears four times in
    'forecasts'. Keep "split" in 'group_columns' so that repetition does not reweight the result
    toward mid-horizon days.

    'volume_class' and 'variability_class' are derived from the whole history, so grouping by them describes
    the portfolio but cannot pick a model as of any one origin. They are labels, never features.

    Arguments:
        forecasts: keyed row-level forecasts returned by 'backtest'
        group_columns: columns of 'forecasts' that define one reported row

    Returns:
        DataFrame: one row per group, holding the group columns, its scored row and series counts,
            and every metric available.
    """
    series_keys = [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
    scored = score_by_group(forecasts, group_columns)
    row_counts = forecasts.groupby(group_columns, as_index=False).agg(scored_rows=(Cfg.DATE, "size"))
    distinct_series = forecasts[[*group_columns, *series_keys]].drop_duplicates()
    series_counts = distinct_series.groupby(group_columns, as_index=False).agg(
        scored_series=(Cfg.PRODUCT_ID, "size")
    )
    return scored.merge(row_counts, on=group_columns).merge(series_counts, on=group_columns)


def run_one_fold(
    model: BaseForecastModel, data: DataFrame, origin: Timestamp, forecast_days: int
) -> DataFrame:
    """Train on everything before one origin and score the horizon that follows it.

    Arguments:
        model: forecast model to evaluate
        data: shared historical table
        origin: first forecast date of this fold
        forecast_days: number of days in the horizon

    Returns:
        DataFrame: one row per scored key, holding the actuals and whichever quantiles the model gave.

    Raises:
        ValueError: if prediction keys do not exactly equal holdout keys.
    """
    sales_grain = Cfg.sales_grain()
    actual_columns = [*sales_grain, *Cfg.CLASS_COLUMNS, Cfg.SALES_UNITS]

    training = data.loc[data[Cfg.DATE] < origin]
    holdout_end = origin + timedelta(days=forecast_days)
    holdout = data.loc[data[Cfg.DATE].between(origin, holdout_end, inclusive="left")]
    holdout = select_scorable_holdout(training, holdout, origin, forecast_days)

    fitted_model = model.fit(training)
    predictions = fitted_model.predict(holdout)

    fold = holdout[actual_columns].merge(
        predictions, on=sales_grain, how="outer", indicator=True, validate="one_to_one"
    )
    if fold["_merge"].ne("both").any():
        raise ValueError("prediction keys do not exactly equal holdout keys")

    produced_quantiles = [column for column in BaseForecastModel.QUANTILE_COLUMNS if column in predictions]
    return fold[[*actual_columns, *produced_quantiles]]


def backtest(
    model: BaseForecastModel, data: DataFrame, origins: DatetimeIndex, horizon_weeks: int
) -> tuple[DataFrame, DataFrame]:
    """Fit and score one model at every origin, earliest first.

    Folds are numbered chronologically, so each fold trains on everything the fold before it trained
    on plus one more week. Per-series ratio metrics must not be averaged across series, so call
    'pool_metrics' for a portfolio view.

    Arguments:
        model: forecast model to evaluate
        data: shared historical table
        origins: dates on which forecasting begins e.g. DatetimeIndex(["2025-01-01", ...])
        horizon_weeks: weeks to forecast at each origin

    Returns:
        tuple[DataFrame, DataFrame]: keyed row-level forecasts and one metric row per series and fold.

    Raises:
        ValueError: if origins are empty or duplicated.
    """
    if origins.empty:
        raise ValueError("origins cannot be empty")
    if not origins.is_unique:
        raise ValueError("origins must not contain duplicates")

    forecast_days = horizon_weeks * Cfg.DAYS
    forecast_folds: list[DataFrame] = []
    for split, origin in enumerate(origins.sort_values()):
        fold = run_one_fold(model, data, origin, forecast_days)
        horizon_week = fold[Cfg.DATE].sub(origin).dt.days.floordiv(Cfg.DAYS).add(1)
        labeled_fold = fold.assign(split=split, origin=origin, horizon_week=horizon_week)
        forecast_folds.append(labeled_fold[["split", "origin", "horizon_week", *fold.columns]])

    forecasts = concat(forecast_folds, ignore_index=True)
    series_columns = ["split", "origin", Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER, *Cfg.CLASS_COLUMNS]
    return forecasts, score_by_group(forecasts, series_columns)
