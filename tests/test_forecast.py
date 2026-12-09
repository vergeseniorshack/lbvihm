"""Tests for forecast models and rolling-origin evaluation."""

from datetime import date, timedelta
from inspect import Parameter, signature
from itertools import pairwise
from statistics import NormalDist
from unittest.mock import Mock

import numpy as np
import pytest
import typing_extensions
from hypothesis import given
from hypothesis import strategies as st
from pandas import DataFrame, DatetimeIndex, Timestamp, concat, date_range
from pandas.api.types import is_integer_dtype
from pandas.testing import assert_frame_equal
from pandera.errors import SchemaError

from src.config import Cfg
from src.evaluate import backtest, equal_series_metrics, pool_metrics
from src.forecast import BaseForecastModel, SeasonalNaiveModel
from src.metrics import pinball


@pytest.fixture
def origin() -> Timestamp:
    """Shared rolling origin for this module's backtest examples."""
    return Timestamp("2026-02-28")


def build_history(training_days: int = 42, horizon_days: int = 28) -> DataFrame:
    start = Timestamp("2026-02-28") - timedelta(days=training_days - 1)
    dates = date_range(start, periods=training_days + horizon_days)
    return DataFrame({
        Cfg.DATE: dates,
        Cfg.PRODUCT_ID: ["A"] * len(dates),
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * len(dates),
        Cfg.SALES_UNITS: [2.0] * len(dates),
        Cfg.CLASS_COLUMNS[0]: ["A"] * len(dates),
        Cfg.CLASS_COLUMNS[1]: ["X"] * len(dates),
    })


def varied_actual_history() -> DataFrame:
    """Constant training sales, but holdout actuals spread so every metric lands on its own value."""
    history = build_history()
    origin = Timestamp("2026-02-28")
    horizon = history[Cfg.DATE].between(origin, origin + timedelta(days=28), inclusive="left")
    history.loc[horizon, Cfg.SALES_UNITS] = (
        [0.0] * Cfg.DAYS + [1.0] * Cfg.DAYS + [4.0] * Cfg.DAYS + [10.0] * Cfg.DAYS
    )
    return history


def two_scale_history() -> DataFrame:
    """Two series a thousand times apart in demand, sitting in different ABC and XYZ cells."""
    small = build_history()
    large = build_history()
    large[Cfg.PRODUCT_ID] = "B"
    large[Cfg.SALES_UNITS] = 2000.0
    large[Cfg.CLASS_COLUMNS[0]] = "C"
    large[Cfg.CLASS_COLUMNS[1]] = "Z"
    return concat([small, large], ignore_index=True)


def seasonal_sales() -> DataFrame:
    dates = date_range(end=Timestamp("2026-02-28"), periods=42)
    return DataFrame({
        Cfg.DATE: dates,
        Cfg.PRODUCT_ID: ["A"] * len(dates),
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * len(dates),
        Cfg.SALES_UNITS: [float(date.dayofweek) for date in dates],
    })


def rising_weekly_sales() -> DataFrame:
    """Seasonal sales whose lag-7 residuals are seven each of 1, 2, 3, 4, and 5."""
    training = seasonal_sales()
    weekly_offsets = (0.0, 1.0, 3.0, 6.0, 10.0, 15.0)
    training[Cfg.SALES_UNITS] += [weekly_offsets[index // Cfg.DAYS] for index in range(len(training))]
    return training


def build_future(target: float | None = None, periods: int = 28) -> DataFrame:
    future = DataFrame({
        Cfg.DATE: date_range("2026-03-01", periods=periods),
        Cfg.PRODUCT_ID: ["A"] * periods,
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * periods,
    })
    if target is not None:
        future[Cfg.SALES_UNITS] = target
    return future


class ConstantModelDouble(BaseForecastModel):
    """Return the same point forecast for every supplied row."""

    q50_: float

    def __init__(self, with_intervals: bool = False) -> None:
        """Choose whether predictions include fixed 80% interval bounds."""
        self.with_intervals = with_intervals

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Return fixed forecasts.

        Arguments:
            future: future dates and series keys.
        """
        self.q50_ = float(self.training_[Cfg.SALES_UNITS].iloc[0] + 1)
        forecast = future[Cfg.sales_grain()].copy()
        forecast["q50"] = self.q50_
        if self.with_intervals:
            forecast["q10"] = 1.0
            forecast["q90"] = 4.0
        return forecast


class RecordingModelDouble(ConstantModelDouble):
    """Track the training window received at each fit."""

    def __init__(self, mutate_training: bool = False) -> None:
        """Create an empty fit history."""
        super().__init__()
        self.mutate_training = mutate_training
        self.training_lengths: list[int] = []
        self.training_end_dates: list[Timestamp] = []
        self.training_columns: list[list[str]] = []
        self.future_columns: list[list[str]] = []

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Record the validated training and prediction inputs."""
        self.training_lengths.append(len(self.training_))
        self.training_end_dates.append(Timestamp(self.training_[Cfg.DATE].max()))
        self.training_columns.append(self.training_.columns.tolist())
        self.future_columns.append(future.columns.tolist())
        if self.mutate_training:
            self.training_.loc[:, Cfg.SALES_UNITS] = 999.0
        return super().predict_from_validated(future)


class KeyChangingModelDouble(ConstantModelDouble):
    """Return a missing, extra, or duplicated forecast key."""

    def __init__(self, change: str) -> None:
        """Store the key mutation requested by the test."""
        super().__init__()
        self.change = change

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Apply the requested key mutation to otherwise valid forecasts."""
        forecast = super().predict_from_validated(future)
        if self.change == "missing":
            return forecast.iloc[1:]
        if self.change == "extra":
            extra = forecast.iloc[[0]].assign(**{Cfg.DATE: forecast[Cfg.DATE].max() + timedelta(days=1)})
            return concat([forecast, extra], ignore_index=True)
        if self.change == "duplicate":
            return concat([forecast, forecast.iloc[[0]]], ignore_index=True)
        raise AssertionError(f"unknown key change: {self.change}")


class BadQuantileModelDouble(ConstantModelDouble):
    """Return a corrupted quantile value, or drop one interval bound entirely."""

    def __init__(self, column: str, value: float | None = None) -> None:
        """Store the quantile change requested by the test."""
        super().__init__(with_intervals=True)
        self.column = column
        self.value = value

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Corrupt one quantile, or drop its column when the test supplied no value."""
        forecast = super().predict_from_validated(future)
        if self.value is None:
            return forecast.drop(columns=self.column)
        forecast.loc[forecast.index[0], self.column] = self.value
        return forecast


class TwoScaleModelDouble(BaseForecastModel):
    """Over-forecast a small series by one unit and under-forecast a large one by a fifth.

    The two errors point in opposite directions and differ by three orders of magnitude, so pooling
    the rows and averaging the per-series scores disagree on WAPE and on the sign of bias.
    """

    forecasts_: dict[str, float]

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Return each series' fitted forecast for every requested row."""
        self.forecasts_ = {}
        for product_id, last_sales in self.training_.groupby(Cfg.PRODUCT_ID)[Cfg.SALES_UNITS].last().items():
            if last_sales < 10.0:
                self.forecasts_[str(product_id)] = last_sales + 1.0
            else:
                self.forecasts_[str(product_id)] = last_sales * 0.8
        forecast = future[Cfg.sales_grain()].copy()
        forecast["q50"] = future[Cfg.PRODUCT_ID].map(self.forecasts_).to_numpy()
        return forecast


def test_base_forecast_model_requires_a_concrete_predictor() -> None:
    """The base owns validation while concrete models own forecast calculation."""
    model = BaseForecastModel().fit(seasonal_sales())
    with pytest.raises(NotImplementedError):
        model.predict(build_future())


def test_base_forecast_model_validate_predictions_rejects_invalid_frames() -> None:
    """validate_predictions rejects empty frames, a missing q50, and non-numeric quantiles."""
    with pytest.raises(ValueError, match="predictions cannot be empty"):
        BaseForecastModel.validate_predictions(DataFrame())

    with pytest.raises(ValueError, match="predictions must contain q50"):
        BaseForecastModel.validate_predictions(DataFrame({"q10": [1.0]}))

    with pytest.raises(ValueError, match="prediction quantiles must be numeric"):
        BaseForecastModel.validate_predictions(DataFrame({"q50": ["not-a-number"]}))


def test_seasonal_naive_returns_q50_without_future_leakage() -> None:
    """Seasonal naive returns q50 and ignores future targets."""
    training = seasonal_sales()
    future = build_future(target=999.0)

    result = SeasonalNaiveModel().fit(training).predict(future)

    assert {*Cfg.sales_grain(), "q50"}.issubset(result.columns)
    assert result[Cfg.DATE].tolist() == future[Cfg.DATE].tolist()
    assert result["q50"].tolist() == (training[Cfg.SALES_UNITS].tail(Cfg.DAYS).tolist() * 4)


def test_seasonal_naive_quantiles_are_ordered_and_finite() -> None:
    """Seasonal-naive prediction intervals are valid for every row."""
    result = SeasonalNaiveModel().fit(seasonal_sales()).predict(build_future())
    quantile_columns = ["q10", "q50", "q90"]

    assert set(quantile_columns).issubset(result.columns)
    quantiles = result[quantile_columns]
    assert np.isfinite(quantiles.to_numpy()).all()
    assert quantiles["q10"].le(quantiles["q50"]).all()
    assert quantiles["q50"].le(quantiles["q90"]).all()


@given(
    weekly_pattern=st.lists(
        st.integers(min_value=0, max_value=10_000),
        min_size=Cfg.DAYS,
        max_size=Cfg.DAYS,
    ),
    weekly_lifts=st.lists(st.integers(min_value=0, max_value=1_000), min_size=2, max_size=8),
    horizon_weeks=st.integers(min_value=1, max_value=8),
)
def test_seasonal_naive_preserves_forecast_invariants(
    weekly_pattern: list[int], weekly_lifts: list[int], horizon_weeks: int
) -> None:
    """Generated valid histories preserve the model's core forecast contract."""
    forecast_start = Timestamp("2026-03-01")
    sales = [float(weekly_pattern[day] + lift) for lift in weekly_lifts for day in range(Cfg.DAYS)]
    training = DataFrame({
        Cfg.DATE: date_range(end=forecast_start - timedelta(days=1), periods=len(sales)),
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
        Cfg.SALES_UNITS: sales,
    })
    future = DataFrame({
        Cfg.DATE: date_range(forecast_start, periods=Cfg.DAYS * horizon_weeks),
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
    })

    model = SeasonalNaiveModel().fit(training)
    result = model.predict(future)

    assert_frame_equal(result[Cfg.sales_grain()], future[Cfg.sales_grain()])
    expected_q50 = training[Cfg.SALES_UNITS].tail(Cfg.DAYS).tolist() * horizon_weeks
    assert result["q50"].tolist() == expected_q50

    quantiles = result[["q10", "q50", "q90"]]
    assert np.isfinite(quantiles.to_numpy()).all()
    assert quantiles["q10"].ge(0).all()
    assert quantiles["q10"].le(quantiles["q50"]).all()
    assert quantiles["q50"].le(quantiles["q90"]).all()

    result_with_future_actuals = model.predict(future.assign(**{Cfg.SALES_UNITS: 1_000_000.0}))
    assert_frame_equal(result, result_with_future_actuals)


def test_seasonal_naive_uncertainty_uses_training_data_only() -> None:
    """Uncertainty responds to training variation but ignores future actuals."""
    calm_training = seasonal_sales()
    volatile_training = calm_training.copy()
    weekly_offsets = [0.0, 20.0, 0.0, 20.0, 0.0, 0.0]
    volatile_training[Cfg.SALES_UNITS] += [
        weekly_offsets[index // Cfg.DAYS] for index in range(len(volatile_training))
    ]
    future = build_future()
    future_with_actuals = build_future(target=1_000_000.0)
    quantile_columns = ["q10", "q50", "q90"]

    calm_forecast = SeasonalNaiveModel().fit(calm_training).predict(future)
    volatile_forecast = SeasonalNaiveModel().fit(volatile_training).predict(future)
    forecast_with_actuals = SeasonalNaiveModel().fit(volatile_training).predict(future_with_actuals)

    assert set(quantile_columns).issubset(calm_forecast.columns)
    assert set(quantile_columns).issubset(volatile_forecast.columns)
    assert_frame_equal(volatile_forecast[quantile_columns], forecast_with_actuals[quantile_columns])
    assert_frame_equal(calm_forecast[["q50"]], volatile_forecast[["q50"]])
    calm_width = calm_forecast["q90"].sub(calm_forecast["q10"]).mean()
    volatile_width = volatile_forecast["q90"].sub(volatile_forecast["q10"]).mean()
    assert volatile_width > calm_width


def test_seasonal_naive_bounds_are_the_measured_lag_7_residual_quantiles() -> None:
    """Bounds are the series' own signed lag-7 residual percentiles, not a normal interval.

    Sales rise by a widening step each week, so the 35 exact lag-7 residuals are seven each of
    1, 2, 3, 4, and 5. Their 10th and 90th percentiles are 1 and 5, so a correct estimator offsets
    q90 by exactly 5. The RMSE this model used to square would instead give about 3.4 times that.
    """
    result = SeasonalNaiveModel().fit(rising_weekly_sales()).predict(build_future())

    assert result["q90"].sub(result["q50"]).tolist() == pytest.approx([5.0] * 28)


def test_seasonal_naive_repeats_one_measured_width_at_every_lead() -> None:
    """Width never grows with lead: a measured week is repeated, never extrapolated.

    Widening by lead was scored against real folds and lost to this at every later week, so a
    horizon-dependent width must not reappear.
    """
    result = SeasonalNaiveModel().fit(rising_weekly_sales()).predict(build_future())

    widths = result["q90"].sub(result["q10"]).tolist()
    assert widths == pytest.approx([widths[0]] * 28)
    assert all(later == earlier for earlier, later in pairwise(widths[:: Cfg.DAYS]))


def test_seasonal_naive_bounds_lean_the_way_the_measured_residuals_do() -> None:
    """A series that only ever grew week over week carries no measured downside.

    Its lag-7 residuals are all positive, so the lower percentile cannot pull q10 below q50 and the
    interval sits entirely above the point forecast. A symmetric interval could not express that.
    """
    result = SeasonalNaiveModel().fit(rising_weekly_sales()).predict(build_future())

    assert result["q10"].eq(result["q50"]).all()
    assert result["q90"].gt(result["q50"]).all()


def test_seasonal_naive_uncertainty_ignores_rows_after_the_forecast_origin() -> None:
    """Sales on or after the forecast origin cannot change any forecast output."""
    training = rising_weekly_sales()
    after_origin = build_future(target=1000.0)
    extended = concat([training, after_origin], ignore_index=True)

    honest = SeasonalNaiveModel().fit(training).predict(build_future())
    tempted = SeasonalNaiveModel().fit(extended).predict(build_future())

    assert_frame_equal(honest, tempted)


def test_seasonal_naive_uncertainty_uses_only_exact_lag_7_date_pairs() -> None:
    """An interior gap cannot turn observations eight days apart into a lag-7 residual.

    Sales rise by one a day, so every exact pair has residual 7. Positional pairing after the missing
    day would instead produce residuals of 8.
    """
    dates = date_range(end=Timestamp("2026-02-28"), periods=35)
    daily = DataFrame({
        Cfg.DATE: dates,
        Cfg.PRODUCT_ID: ["A"] * len(dates),
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * len(dates),
        Cfg.SALES_UNITS: [float(offset) for offset in range(len(dates))],
    })
    with_gap = daily.loc[daily[Cfg.DATE].ne(dates[Cfg.DAYS])]

    result = SeasonalNaiveModel().fit(with_gap).predict(build_future())

    assert result["q90"].sub(result["q50"]).eq(7.0).all()


def test_seasonal_naive_rejects_nonfinite_quantiles() -> None:
    """Adding a finite extreme residual to q50 cannot produce an infinite interval."""
    corrupted = seasonal_sales()
    final_week = corrupted[Cfg.DATE].gt(corrupted[Cfg.DATE].max() - timedelta(days=Cfg.DAYS))
    corrupted.loc[final_week, Cfg.SALES_UNITS] = 1e308

    with pytest.raises(ValueError, match="predictions must be finite and nonnegative"):
        SeasonalNaiveModel().fit(corrupted).predict(build_future())


@given(
    stable_pattern=st.lists(
        st.integers(min_value=0, max_value=10_000),
        min_size=Cfg.DAYS,
        max_size=Cfg.DAYS,
    ),
    mutation=st.integers(min_value=1, max_value=10_000),
    horizon_weeks=st.integers(min_value=1, max_value=8),
)
def test_seasonal_naive_uncertainty_is_separate_for_each_series(
    stable_pattern: list[int], mutation: int, horizon_weeks: int
) -> None:
    """Changing one series cannot alter another series's forecast."""
    training_dates = date_range(end=Timestamp("2026-02-28"), periods=21)
    stable_training = DataFrame({
        Cfg.DATE: training_dates,
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
        Cfg.SALES_UNITS: [float(value) for value in stable_pattern] * 3,
    })
    changed_training = stable_training.assign(**{Cfg.PRODUCT_ID: "B"}).copy()
    changed_training.loc[changed_training.index[-Cfg.DAYS :], Cfg.SALES_UNITS] += mutation
    baseline_training = concat(
        [stable_training, stable_training.assign(**{Cfg.PRODUCT_ID: "B"})], ignore_index=True
    )
    mutated_training = concat([stable_training, changed_training], ignore_index=True)
    future = concat(
        [
            build_future(periods=Cfg.DAYS * horizon_weeks),
            build_future(periods=Cfg.DAYS * horizon_weeks).assign(**{Cfg.PRODUCT_ID: "B"}),
        ],
        ignore_index=True,
    )

    baseline = SeasonalNaiveModel().fit(baseline_training).predict(future)
    mutated = SeasonalNaiveModel().fit(mutated_training).predict(future)
    baseline_stable = baseline.loc[baseline[Cfg.PRODUCT_ID].eq("A")].reset_index(drop=True)
    mutated_stable = mutated.loc[mutated[Cfg.PRODUCT_ID].eq("A")].reset_index(drop=True)
    baseline_changed = baseline.loc[baseline[Cfg.PRODUCT_ID].eq("B"), "q50"].reset_index(drop=True)
    mutated_changed = mutated.loc[mutated[Cfg.PRODUCT_ID].eq("B"), "q50"].reset_index(drop=True)

    assert_frame_equal(baseline_stable, mutated_stable)
    assert baseline_stable["q10"].equals(baseline_stable["q50"])
    assert baseline_stable["q50"].equals(baseline_stable["q90"])
    assert not baseline_changed.equals(mutated_changed)
    assert_frame_equal(mutated, mutated.sort_values(Cfg.sales_grain()).reset_index(drop=True))


@given(
    low_pattern=st.lists(
        st.integers(min_value=0, max_value=10_000),
        min_size=Cfg.DAYS,
        max_size=Cfg.DAYS,
    ),
    horizon_weeks=st.integers(min_value=1, max_value=8),
)
def test_seasonal_naive_clips_negative_lower_bounds_to_zero(
    low_pattern: list[int], horizon_weeks: int
) -> None:
    """Large residual uncertainty cannot produce negative demand bounds."""
    shock = float(max(low_pattern) * 2 + 1)
    final_week = [float(value) for value in low_pattern]
    training = DataFrame({
        Cfg.DATE: date_range(end=Timestamp("2026-02-28"), periods=14),
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
        Cfg.SALES_UNITS: [value + shock for value in final_week] + final_week,
    })
    future = build_future(periods=Cfg.DAYS * horizon_weeks)

    result = SeasonalNaiveModel().fit(training).predict(future)

    assert result["q10"].eq(0).all()
    assert result["q50"].tolist() == final_week * horizon_weeks


def test_seasonal_naive_rejects_missing_previous_week_date() -> None:
    """Every template date must exist, seven arbitrary prior rows are insufficient."""
    training = seasonal_sales().iloc[:-1]

    with pytest.raises(ValueError, match=r"previous seven calendar days.*\(A, DC1\)"):
        SeasonalNaiveModel().fit(training).predict(build_future())


def test_seasonal_naive_rejects_missing_residual_history() -> None:
    """A template alone cannot estimate training residual uncertainty."""
    training = seasonal_sales().tail(Cfg.DAYS)

    with pytest.raises(ValueError, match="at least one exact lag-7 residual"):
        SeasonalNaiveModel().fit(training).predict(build_future())


def test_seasonal_naive_requires_fit() -> None:
    """Prediction requires fitted state."""
    with pytest.raises(RuntimeError, match="must be fitted"):
        SeasonalNaiveModel().predict(build_future())


def test_seasonal_naive_rejects_empty_training() -> None:
    """Fit rejects training without observations."""
    empty_training = seasonal_sales().iloc[0:0].copy()

    with pytest.raises(ValueError, match="training cannot be empty"):
        SeasonalNaiveModel().fit(empty_training)


def test_seasonal_naive_rejects_duplicate_training_rows() -> None:
    """Two rows for one date, product, and distribution center would silently double-count that day."""
    training = seasonal_sales()
    duplicated = concat([training, training.tail(1)], ignore_index=True)

    with pytest.raises(SchemaError):
        SeasonalNaiveModel().fit(duplicated)


@pytest.mark.parametrize("invalid_sales", [-1.0, np.inf])
def test_seasonal_naive_rejects_negative_and_nonfinite_training_sales(invalid_sales: float) -> None:
    """Fit rejects sales that cannot be a piece count.

    Arguments:
        invalid_sales: sales value the schema admits but the model must not.
    """
    training = seasonal_sales()
    training.loc[training.index[0], Cfg.SALES_UNITS] = invalid_sales

    with pytest.raises(SchemaError):
        SeasonalNaiveModel().fit(training)


def test_seasonal_naive_rejects_empty_future() -> None:
    """Prediction needs at least one requested date."""
    with pytest.raises(ValueError, match="future cannot be empty"):
        SeasonalNaiveModel().fit(seasonal_sales()).predict(build_future().iloc[0:0])


def test_seasonal_naive_rejects_duplicate_future_rows() -> None:
    """A repeated forecast key would return two forecasts for one date, product, and distribution center."""
    future = build_future()
    duplicated = concat([future, future.tail(1)], ignore_index=True)

    with pytest.raises(SchemaError):
        SeasonalNaiveModel().fit(seasonal_sales()).predict(duplicated)


def test_seasonal_naive_requires_target_and_valid_schema() -> None:
    """Fit rejects a missing target or required key."""
    training = seasonal_sales()

    with pytest.raises(SchemaError):
        SeasonalNaiveModel().fit(training.drop(columns=Cfg.SALES_UNITS))

    with pytest.raises(SchemaError):
        SeasonalNaiveModel().fit(training.drop(columns=Cfg.PRODUCT_ID))


def test_seasonal_naive_rejects_series_without_previous_week() -> None:
    """Prediction rejects a series without an exact previous-week template."""
    future_for_unseen_series = build_future().assign(**{Cfg.PRODUCT_ID: "B"})

    with pytest.raises(ValueError, match="previous seven calendar days"):
        SeasonalNaiveModel().fit(seasonal_sales()).predict(future_for_unseen_series)


def test_seasonal_naive_rejects_history_after_forecast_start() -> None:
    """Prediction requires history before its first future date."""
    training = seasonal_sales()
    training[Cfg.DATE] += timedelta(days=60)

    with pytest.raises(ValueError, match="no sales history"):
        SeasonalNaiveModel().fit(training).predict(build_future())


def test_backtest_scores_q50(origin: Timestamp) -> None:
    """Backtest returns keyed rows and point metrics for each series and fold.

    Actuals of 0, 1, 4, and 10 against a flat forecast of 3 give every point metric a different
    value, so no metric can be reported in another metric's column.
    """
    forecasts, metrics = backtest(ConstantModelDouble(), varied_actual_history(), DatetimeIndex([origin]), 4)

    assert forecasts.columns.tolist() == [
        "split",
        "origin",
        "horizon_week",
        Cfg.DATE,
        Cfg.PRODUCT_ID,
        Cfg.DISTRIBUTION_CENTER,
        *Cfg.CLASS_COLUMNS,
        Cfg.SALES_UNITS,
        "q50",
    ]
    assert len(forecasts) == 28
    assert forecasts[["split", "origin", Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]].drop_duplicates().iloc[
        0
    ].tolist() == [
        0,
        origin,
        "A",
        "DC1",
    ]
    assert forecasts[Cfg.SALES_UNITS].tolist() == (
        [0.0] * Cfg.DAYS + [1.0] * Cfg.DAYS + [4.0] * Cfg.DAYS + [10.0] * Cfg.DAYS
    )
    assert forecasts["q50"].eq(3.0).all()
    assert metrics.columns.tolist() == [
        "split",
        "origin",
        Cfg.PRODUCT_ID,
        Cfg.DISTRIBUTION_CENTER,
        *Cfg.CLASS_COLUMNS,
        "wape",
        "mape",
        "mape_excluded_rows",
        "bias",
        "pinball_q50",
    ]
    identifiers = ["split", "origin", Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER, *Cfg.CLASS_COLUMNS]
    assert metrics[identifiers].iloc[0].tolist() == [0, origin, "A", "DC1", "A", "X"]
    assert metrics[["wape", "mape", "bias", "pinball_q50"]].iloc[0].tolist() == pytest.approx([
        13 / 15,
        59 / 60,
        -0.2,
        1.625,
    ])
    assert metrics["mape_excluded_rows"].iloc[0] == Cfg.DAYS


@pytest.mark.parametrize(
    "returns_fresh_instance", [False, True], ids=["fit-returns-self", "fit-returns-new-instance"]
)
def test_backtest_predicts_with_the_model_returned_by_fit(
    returns_fresh_instance: bool, origin: Timestamp
) -> None:
    """Prediction uses fit's return for both mutating and non-mutating model APIs.

    Arguments:
        returns_fresh_instance: whether fit returns a distinct fitted model.
        origin: first forecast date.
    """
    history = build_history()
    holdout_end = origin + timedelta(weeks=4)
    future_keys = history.loc[
        history[Cfg.DATE].between(origin, holdout_end, inclusive="left"), Cfg.sales_grain()
    ]
    model = Mock()
    fitted_model = Mock() if returns_fresh_instance else model
    model.fit.return_value = fitted_model
    model.predict.return_value = future_keys.assign(q50=0.0)
    fitted_model.predict.return_value = future_keys.assign(q50=7.0)

    forecasts, _ = backtest(
        typing_extensions.cast(BaseForecastModel, model), history, DatetimeIndex([origin]), 4
    )

    actual_q50 = sorted(forecasts["q50"].unique().tolist())
    assert actual_q50 == [7.0], (
        "expected predict to run on fit's returned model and emit q50 [7.0], but "
        f"actual q50 values were {actual_q50}"
    )


def test_backtest_metrics_are_decomposable_by_horizon_week(origin: Timestamp) -> None:
    """Weekly pooling exposes distinct near- and far-horizon forecast quality."""
    forecasts, _ = backtest(ConstantModelDouble(), varied_actual_history(), DatetimeIndex([origin]), 4)

    weekly = pool_metrics(forecasts, ["horizon_week"])

    assert weekly["horizon_week"].tolist() == [1, 2, 3, 4]
    assert np.isnan(weekly["wape"].iloc[0])
    assert np.isnan(weekly["bias"].iloc[0])
    assert weekly["wape"].iloc[1:].tolist() == pytest.approx([2.0, 0.25, 0.7])
    assert weekly["bias"].iloc[1:].tolist() == pytest.approx([2.0, -0.25, -0.7])
    assert weekly["scored_rows"].tolist() == [Cfg.DAYS] * 4
    assert weekly["scored_series"].tolist() == [1, 1, 1, 1]


def test_backtest_computes_interval_metrics_when_available(origin: Timestamp) -> None:
    """Backtest computes interval metrics only for interval-capable models.

    Some actuals fall below q10 and others above q90, so neither coverage saturates and every
    interval metric lands on a value no other interval metric shares.
    """
    forecasts, metrics = backtest(
        ConstantModelDouble(with_intervals=True), varied_actual_history(), DatetimeIndex([origin]), 4
    )

    assert forecasts.columns.tolist()[-3:] == ["q10", "q50", "q90"]
    interval_metrics = [
        "pinball_q10",
        "pinball_q50",
        "pinball_q90",
        "q90_coverage",
        "interval_80_coverage",
        "mean_interval_width",
    ]
    assert metrics[interval_metrics].iloc[0].tolist() == pytest.approx([0.525, 1.625, 1.525, 0.75, 0.5, 3.0])


def test_backtest_scores_seasonal_naive_intervals_end_to_end(origin: Timestamp) -> None:
    """The real seasonal-naive model runs through the backtest and is scored on its own intervals."""
    dates = date_range(origin - timedelta(days=42), periods=70)
    weekly_offsets = (0.0, 1.0, 3.0, 6.0, 10.0, 15.0)
    holdout_offsets = (-6.0, 0.0, 0.0, 20.0)
    sales = [
        float(date.dayofweek)
        + (
            weekly_offsets[index // Cfg.DAYS]
            if index < 42
            else weekly_offsets[-1] + holdout_offsets[(index - 42) // Cfg.DAYS]
        )
        for index, date in enumerate(dates)
    ]
    history = DataFrame({
        Cfg.DATE: dates,
        Cfg.PRODUCT_ID: ["A"] * len(dates),
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * len(dates),
        Cfg.SALES_UNITS: sales,
        Cfg.CLASS_COLUMNS[0]: ["A"] * len(dates),
        Cfg.CLASS_COLUMNS[1]: ["X"] * len(dates),
    })

    forecasts, metrics = backtest(SeasonalNaiveModel(), history, DatetimeIndex([origin]), 4)

    assert forecasts.columns.tolist()[-3:] == ["q10", "q50", "q90"]
    assert forecasts["q50"].tolist() == [
        float(date.dayofweek) + weekly_offsets[-1] for date in date_range(origin, periods=28)
    ]
    assert forecasts["q10"].eq(forecasts["q50"]).all()
    assert forecasts["q50"].lt(forecasts["q90"]).all()
    assert forecasts["q90"].sub(forecasts["q50"]).eq(5.0).all()
    scored = ["wape", "bias", "q90_coverage", "interval_80_coverage"]
    assert metrics[scored].iloc[0].tolist() == pytest.approx([13 / 43, -Cfg.DAYS / 43, 0.75, 0.5])


def test_backtest_requires_an_explicit_horizon() -> None:
    """A silent 4-week default lets a caller score a horizon it never chose."""
    horizon = signature(backtest).parameters["horizon_weeks"]

    assert horizon.default is Parameter.empty, (
        f"expected horizon_weeks to be a required argument, but it defaults to {horizon.default!r}"
    )


@pytest.mark.parametrize("weeks", [1, 4, 8, 9])
def test_backtest_forecasts_the_requested_number_of_weeks(weeks: int, origin: Timestamp) -> None:
    """The horizon follows the requested weeks without imposing an unrelated policy limit.

    Arguments:
        weeks: number of forecast weeks requested from the backtest.
        origin: first forecast date.
    """
    forecast_days = weeks * Cfg.DAYS

    forecasts, _ = backtest(
        ConstantModelDouble(), build_history(horizon_days=forecast_days), DatetimeIndex([origin]), weeks
    )

    assert forecasts[Cfg.DATE].tolist() == date_range(origin, periods=forecast_days).tolist()
    assert forecasts["horizon_week"].tolist() == [
        lead_day // Cfg.DAYS + 1 for lead_day in range(forecast_days)
    ]


def test_backtest_rejects_an_origin_without_training_history(origin: Timestamp) -> None:
    """The first date of the data cannot be an origin, because nothing precedes it to fit on."""
    history = build_history(training_days=1)

    with pytest.raises(ValueError, match="no series are eligible for evaluation"):
        backtest(ConstantModelDouble(), history, DatetimeIndex([origin]), 4)


def test_backtest_uses_expanding_training_windows(origin: Timestamp) -> None:
    """Backtest expands training data at successive origins."""
    model = RecordingModelDouble()
    origins = DatetimeIndex([origin + timedelta(days=Cfg.DAYS), origin])

    backtest(model, build_history(horizon_days=35), origins, 4)

    assert model.training_lengths == [41, 48]
    assert model.training_end_dates == [origin - timedelta(days=1) for origin in origins.sort_values()]


def test_backtest_uses_exact_training_and_holdout_boundaries(origin: Timestamp) -> None:
    """Training ends before the origin and holdout excludes its end boundary."""
    model = RecordingModelDouble()

    forecasts, _ = backtest(model, build_history(), DatetimeIndex([origin]), 4)

    assert model.training_end_dates == [origin - timedelta(days=1)]
    assert forecasts[Cfg.DATE].tolist() == date_range(origin, periods=28).tolist()


def test_real_model_preserves_context_but_excludes_future_actuals(origin: Timestamp) -> None:
    """A concrete model retains context columns while excluding only the unknown target."""
    history = build_history().assign(
        unit_price=10.0,
        is_promotion=0,
        stock_units=100.0,
        total_units=1_000.0,
        delivery_days=Cfg.DAYS,
        future_signal=0.75,
    )
    training = history.loc[history[Cfg.DATE] < origin]
    future = history.loc[history[Cfg.DATE] >= origin]
    model = SeasonalNaiveModel().fit(training)

    model_future = model.validate_future_frame(future)
    without_actuals = model.predict(future.drop(columns=Cfg.SALES_UNITS))
    with_actuals = model.predict(future.assign(**{Cfg.SALES_UNITS: 1_000_000.0}))

    assert set(model.training_.columns) == set(history.columns)
    assert set(model_future.columns) == set(history.columns) - {Cfg.SALES_UNITS}
    assert_frame_equal(without_actuals, with_actuals)
    assert set(with_actuals.columns) == {*Cfg.sales_grain(), "q10", "q50", "q90"}


def test_backtest_rejects_incomplete_actual_horizon_per_series(origin: Timestamp) -> None:
    """Every series requires one actual observation for every horizon day."""
    complete_series = build_history()
    missing_date = origin + timedelta(days=13)
    incomplete_series = complete_series.loc[complete_series[Cfg.DATE].ne(missing_date)].assign(**{
        Cfg.PRODUCT_ID: "B"
    })
    history = concat([complete_series, incomplete_series], ignore_index=True)

    with pytest.raises(ValueError, match="incomplete actual horizon"):
        backtest(ConstantModelDouble(), history, DatetimeIndex([origin]), 4)


def test_backtest_excludes_and_reports_cold_start_series(origin: Timestamp) -> None:
    """A holdout-only series is reported without blocking eligible series."""
    complete_series = build_history()
    holdout_end = origin + timedelta(weeks=4)
    holdout_dates = complete_series[Cfg.DATE].between(origin, holdout_end, inclusive="left")
    cold_start_series = complete_series.loc[holdout_dates].copy()
    cold_start_series[Cfg.PRODUCT_ID] = "B"
    history = concat([complete_series, cold_start_series], ignore_index=True)

    with pytest.warns(UserWarning, match=r"excluded 1 cold-start series.*2026-02-28") as caught_warnings:
        forecasts, metrics = backtest(ConstantModelDouble(), history, DatetimeIndex([origin]), 4)

    assert len(caught_warnings) == 1
    assert len(forecasts) == 28
    assert forecasts[Cfg.PRODUCT_ID].unique().tolist() == ["A"]
    assert metrics[Cfg.PRODUCT_ID].tolist() == ["A"]


def test_backtest_rejects_eligible_series_missing_entire_horizon(origin: Timestamp) -> None:
    """A training-eligible series cannot silently disappear from a fold."""
    complete_series = build_history()
    training_only_series = complete_series.loc[complete_series[Cfg.DATE].lt(origin)].assign(**{
        Cfg.PRODUCT_ID: "B"
    })
    history = concat([complete_series, training_only_series], ignore_index=True)

    with pytest.raises(ValueError, match="holdout series do not match training series"):
        backtest(ConstantModelDouble(), history, DatetimeIndex([origin]), 4)


def test_backtest_is_deterministic(origin: Timestamp) -> None:
    """Identical inputs produce identical row forecasts and metrics."""
    history = build_history(horizon_days=35)
    origins = DatetimeIndex([origin + timedelta(days=Cfg.DAYS), origin])

    first_forecasts, first_metrics = backtest(ConstantModelDouble(), history, origins, 4)
    second_forecasts, second_metrics = backtest(ConstantModelDouble(), history, origins, 4)

    assert_frame_equal(first_forecasts, second_forecasts)
    assert_frame_equal(first_metrics, second_metrics)


def test_backtest_preserves_history(origin: Timestamp) -> None:
    """Model mutations cannot alter the shared history."""
    history = build_history()
    original = history.copy(deep=True)

    backtest(RecordingModelDouble(mutate_training=True), history, DatetimeIndex([origin]), 4)

    assert_frame_equal(history, original)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_backtest_rejects_missing_and_extra_forecast_keys(change: str, origin: Timestamp) -> None:
    """Backtest requires exact prediction keys.

    Arguments:
        change: missing or extra key mutation.
        origin: first forecast date.
    """
    with pytest.raises(ValueError, match="prediction keys"):
        backtest(KeyChangingModelDouble(change), build_history(), DatetimeIndex([origin]), 4)


def test_backtest_rejects_duplicate_forecast_keys(origin: Timestamp) -> None:
    """Backtest rejects duplicate prediction keys."""
    with pytest.raises(ValueError, match="one-to-one merge"):
        backtest(KeyChangingModelDouble("duplicate"), build_history(), DatetimeIndex([origin]), 4)


@pytest.mark.parametrize(
    ("column", "value", "expected_message"),
    [
        *[
            (column, value, "predictions must be finite and nonnegative")
            for column in ("q10", "q50", "q90")
            for value in (np.inf, -1.0)
        ],
        ("q10", 5.0, "prediction quantiles must satisfy q10 <= q50 <= q90"),
        ("q90", 0.0, "prediction quantiles must satisfy q10 <= q50 <= q90"),
    ],
)
def test_backtest_rejects_invalid_prediction_quantiles(
    column: str, value: float, expected_message: str, origin: Timestamp
) -> None:
    """Backtest rejects nonfinite, negative, and crossed quantiles returned by a model.

    Arguments:
        column: quantile column the model corrupts.
        value: invalid value the model returns in that column.
        expected_message: error the corrupted quantile must raise.
        origin: first forecast date of the fold.
    """
    with pytest.raises(ValueError, match=expected_message):
        backtest(BadQuantileModelDouble(column, value), build_history(), DatetimeIndex([origin]), 4)


@pytest.mark.parametrize("missing_column", ["q10", "q90"])
def test_backtest_rejects_missing_interval_columns(missing_column: str, origin: Timestamp) -> None:
    """Backtest requires both interval columns when a model returns either.

    Arguments:
        missing_column: interval column the model omits.
        origin: first forecast date of the fold.
    """
    with pytest.raises(ValueError, match="predictions must contain both q10 and q90"):
        backtest(BadQuantileModelDouble(missing_column), build_history(), DatetimeIndex([origin]), 4)


def test_backtest_rejects_empty_and_duplicate_origins(origin: Timestamp) -> None:
    """Backtest requires nonempty unique origins."""
    with pytest.raises(ValueError, match="origins cannot be empty"):
        backtest(ConstantModelDouble(), build_history(), DatetimeIndex([]), 4)

    with pytest.raises(ValueError, match="origins must not contain duplicates"):
        backtest(ConstantModelDouble(), build_history(), DatetimeIndex([origin, origin]), 4)


def test_pool_metrics_weights_series_by_demand_instead_of_averaging_their_scores(origin: Timestamp) -> None:
    """Pooling divides once over all rows, so a large series cannot be outvoted by a small one.

    Arguments:
        origin: first forecast date of the fold.
    """
    forecasts, metrics = backtest(TwoScaleModelDouble(), two_scale_history(), DatetimeIndex([origin]), 4)

    pooled = pool_metrics(forecasts, ["split", "origin"])

    assert metrics[Cfg.PRODUCT_ID].tolist() == ["A", "B"]
    assert metrics["wape"].tolist() == pytest.approx([0.5, 0.2])
    assert metrics["bias"].tolist() == pytest.approx([0.5, -0.2])
    assert pooled["wape"].tolist() == pytest.approx([401 / 2002])
    assert pooled["bias"].tolist() == pytest.approx([-399 / 2002])
    # Averaging the per-series columns would instead report a WAPE of 0.35 and a positive bias.
    assert metrics["wape"].mean() == pytest.approx(0.35)
    assert pooled["bias"].iloc[0] < 0 < metrics["bias"].mean()


def test_equal_series_metrics_pools_all_forecast_events_before_averaging_series() -> None:
    """Each series gets one vote after all of its rolling-origin forecast events are pooled."""
    forecasts = DataFrame({
        "split": [0, 0, 1, 0, 1],
        "origin": [
            Timestamp("2026-01-01"),
            Timestamp("2026-01-01"),
            Timestamp("2026-01-08"),
            Timestamp("2026-01-01"),
            Timestamp("2026-01-08"),
        ],
        Cfg.DATE: [
            Timestamp("2026-01-08"),
            Timestamp("2026-01-09"),
            Timestamp("2026-01-09"),
            Timestamp("2026-01-08"),
            Timestamp("2026-01-08"),
        ],
        Cfg.PRODUCT_ID: ["A", "A", "A", "B", "B"],
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * 5,
        Cfg.SALES_UNITS: [1.0, 9.0, 9.0, 100.0, 100.0],
        "q50": [2.0, 9.0, 0.0, 80.0, 80.0],
    })

    summary = equal_series_metrics(forecasts)

    expected_a_wape = 10 / 19
    expected_a_bias = -8 / 19
    assert summary.columns.tolist() == [
        "mean_series_wape",
        "mean_series_bias",
        "forecast_rows",
        "total_series",
        "included_series",
        "excluded_zero_demand_series",
    ]
    assert summary[["mean_series_wape", "mean_series_bias"]].iloc[0].tolist() == pytest.approx([
        (expected_a_wape + 0.2) / 2,
        (expected_a_bias - 0.2) / 2,
    ])
    assert summary[["forecast_rows", "total_series", "included_series", "excluded_zero_demand_series"]].iloc[
        0
    ].tolist() == [5, 2, 2, 0]


def test_equal_series_metrics_excludes_and_counts_zero_demand_series() -> None:
    """An undefined series is absent from the mean but remains visible in the evidence counts."""
    forecasts = DataFrame({
        Cfg.DATE: date_range("2026-01-01", periods=4),
        Cfg.PRODUCT_ID: ["A", "A", "B", "B"],
        Cfg.DISTRIBUTION_CENTER: ["DC1"] * 4,
        Cfg.SALES_UNITS: [0.0, 0.0, 2.0, 2.0],
        "q50": [1.0, 0.0, 3.0, 1.0],
    })

    summary = equal_series_metrics(forecasts)

    assert summary[["mean_series_wape", "mean_series_bias"]].iloc[0].tolist() == pytest.approx([0.5, 0.0])
    assert summary[["forecast_rows", "total_series", "included_series", "excluded_zero_demand_series"]].iloc[
        0
    ].tolist() == [4, 2, 1, 1]


def test_equal_series_metrics_returns_undefined_means_for_an_all_zero_portfolio() -> None:
    """No invented accuracy value replaces an undefined portfolio of zero-demand series."""
    forecasts = DataFrame({
        Cfg.DATE: date_range("2026-01-01", periods=2),
        Cfg.PRODUCT_ID: ["A", "B"],
        Cfg.DISTRIBUTION_CENTER: ["DC1", "DC1"],
        Cfg.SALES_UNITS: [0.0, 0.0],
        "q50": [1.0, 2.0],
    })

    summary = equal_series_metrics(forecasts)

    assert summary[["mean_series_wape", "mean_series_bias"]].iloc[0].isna().all()
    assert summary[["forecast_rows", "total_series", "included_series", "excluded_zero_demand_series"]].iloc[
        0
    ].tolist() == [2, 2, 0, 2]


def test_pool_metrics_reports_group_keys_with_row_and_series_counts(origin: Timestamp) -> None:
    """Every pooled row says how many forecast rows and how many series it rests on.

    Arguments:
        origin: first forecast date of the fold.
    """
    forecasts, _ = backtest(TwoScaleModelDouble(), two_scale_history(), DatetimeIndex([origin]), 4)

    by_fold = pool_metrics(forecasts, ["split", "origin"])
    by_cluster = pool_metrics(forecasts, ["split", "origin", *Cfg.CLASS_COLUMNS])

    assert by_fold.columns.tolist() == [
        "split",
        "origin",
        "wape",
        "mape",
        "mape_excluded_rows",
        "bias",
        "pinball_q50",
        "scored_rows",
        "scored_series",
    ]
    assert by_fold[["scored_rows", "scored_series"]].iloc[0].tolist() == [56, 2]
    assert by_cluster[[*Cfg.CLASS_COLUMNS]].to_numpy().tolist() == [["A", "X"], ["C", "Z"]]
    assert by_cluster["scored_rows"].tolist() == [28, 28]
    assert by_cluster["scored_series"].tolist() == [1, 1]
    assert by_cluster["wape"].tolist() == pytest.approx([0.5, 0.2])


def test_pool_metrics_adds_interval_metrics_only_when_the_model_returns_them(origin: Timestamp) -> None:
    """The pooled scorecard carries the same optional interval columns as the per-series one.

    Arguments:
        origin: first forecast date of the fold.
    """
    history = varied_actual_history()
    origins = DatetimeIndex([origin])
    interval_forecasts, _ = backtest(ConstantModelDouble(with_intervals=True), history, origins, 4)
    point_forecasts, _ = backtest(ConstantModelDouble(), history, origins, 4)

    interval_columns = {"pinball_q10", "pinball_q90", "q90_coverage", "interval_80_coverage"}
    assert interval_columns.issubset(pool_metrics(interval_forecasts, ["split"]).columns)
    assert interval_columns.isdisjoint(pool_metrics(point_forecasts, ["split"]).columns)


def calendar_days(start: str, end: str) -> DataFrame:
    """One row per calendar day from start through end, the shape a model's feature frame has."""
    return DataFrame({Cfg.DATE: date_range(start, end)})


def flagged_dates(covariates: DataFrame, column: str) -> list[str]:
    """The days a calendar column marks, as YYYY-MM-DD strings."""
    return covariates.loc[covariates[column].eq(1), Cfg.DATE].dt.strftime("%Y-%m-%d").tolist()


def test_calendar_covariates_flag_statutory_holidays_on_the_observed_day() -> None:
    """A Sunday US holiday also flags its Monday observance."""
    days = BaseForecastModel.add_calendar_covariates(calendar_days("2021-07-01", "2021-07-05"))
    assert flagged_dates(days, "is_holiday") == ["2021-07-04", "2021-07-05"]


def test_calendar_covariates_roll_weekend_paydays_back_to_the_previous_business_day() -> None:
    """June 2024 pays both semimonthly payments early: the 15th is a Saturday and the 30th a Sunday."""
    covariates = BaseForecastModel.add_calendar_covariates(calendar_days("2024-06-01", "2024-06-30"))

    assert flagged_dates(covariates, "is_payday") == ["2024-06-14", "2024-06-28"]


def test_calendar_covariates_seed_holidays_from_every_year_in_the_frame() -> None:
    """A horizon crossing New Year needs both years, which an unseeded calendar silently misses."""
    covariates = BaseForecastModel.add_calendar_covariates(calendar_days("2025-12-20", "2026-01-05"))

    assert flagged_dates(covariates, "is_holiday") == ["2025-12-25", "2026-01-01"]


@given(
    start=st.dates(min_value=date(2024, 1, 1), max_value=date(2027, 12, 31)),
    day_count=st.integers(min_value=1, max_value=400),
)
def test_calendar_covariates_are_numeric_and_leave_the_input_alone(start: date, day_count: int) -> None:
    """Any horizon yields the numeric columns statsforecast needs, without touching the caller's frame.

    Arguments:
        start: first day of the generated frame.
        day_count: number of consecutive days it covers.
    """
    frame = DataFrame({Cfg.DATE: date_range(start, periods=day_count), Cfg.PRODUCT_ID: "A"})
    original = frame.copy(deep=True)

    covariates = BaseForecastModel.add_calendar_covariates(frame)

    assert_frame_equal(frame, original)
    assert_frame_equal(covariates[frame.columns], frame)
    assert set(covariates[["is_holiday", "is_payday"]].to_numpy().flatten()) <= {0, 1}
    assert covariates["day_of_week"].between(0, 6).all()
    for column in ["is_holiday", "is_payday", "day_of_week"]:
        assert is_integer_dtype(covariates[column])


@given(
    start=st.dates(min_value=date(2024, 1, 1), max_value=date(2027, 12, 31)),
    training_days=st.integers(min_value=1, max_value=200),
    horizon_days=st.integers(min_value=1, max_value=200),
)
def test_calendar_covariates_do_not_depend_on_where_the_frame_is_cut(
    start: date, training_days: int, horizon_days: int
) -> None:
    """A day gets the same flags whether its frame stops at the origin or runs through the horizon.

    A model computes covariates in fit() and again in predict(), so a calendar seeded from each
    frame's own dates must agree with one seeded from the whole span.

    Arguments:
        start: first day of the generated span.
        training_days: days before the origin.
        horizon_days: days from the origin onward.
    """
    days = date_range(start, periods=training_days + horizon_days)
    whole_span = BaseForecastModel.add_calendar_covariates(DataFrame({Cfg.DATE: days}))
    training = BaseForecastModel.add_calendar_covariates(DataFrame({Cfg.DATE: days[:training_days]}))
    horizon = BaseForecastModel.add_calendar_covariates(DataFrame({Cfg.DATE: days[training_days:]}))

    assert_frame_equal(concat([training, horizon], ignore_index=True), whole_span)


def test_synthetic_seasonal_naive_lead_intervals_outscore_repeating_week_one_bounds() -> None:
    """Catch inflated week-one bounds and harmful widening at every later lead.

    Week one must materially improve on training-only normal RMSE bounds for sparse demand spikes.
    Later weeks must not worsen held-out combined q10/q90 pinball or q90 pinball versus week-one offsets.
    """
    days = np.arange(420)
    history = DataFrame({
        Cfg.DATE: date_range("2022-01-01", periods=len(days)),
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
        Cfg.SALES_UNITS: 100.0 + days % 7 + 80.0 * (days % 53 == 0),
        Cfg.CLASS_COLUMNS[0]: "A",
        Cfg.CLASS_COLUMNS[1]: "X",
    })
    origins = date_range(end=history[Cfg.DATE].max() - timedelta(weeks=4), periods=8, freq="7D")

    forecasts, _ = backtest(SeasonalNaiveModel(), history, origins, 4)

    rmse_widths: dict[Timestamp, float] = {}
    for origin in origins:
        training = history.loc[history[Cfg.DATE].lt(origin), Cfg.SALES_UNITS]
        residuals = training.diff(7).dropna()
        rmse_widths[origin] = NormalDist().inv_cdf(0.9) * float(np.sqrt(residuals.pow(2).mean()))
    width = forecasts["origin"].map(rmse_widths)
    forecasts["rmse_q10"] = forecasts["q50"].sub(width).clip(lower=0)
    forecasts["rmse_q90"] = forecasts["q50"].add(width)

    forecasts["template_day"] = forecasts[Cfg.DATE].dt.dayofweek
    comparison_keys = ["split", Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER, "template_day"]
    week_one = forecasts.loc[forecasts["horizon_week"].eq(1)].copy()
    week_one["week_one_lower_offset"] = week_one["q10"].sub(week_one["q50"])
    week_one["week_one_upper_offset"] = week_one["q90"].sub(week_one["q50"])
    week_one_offsets = week_one[[*comparison_keys, "week_one_lower_offset", "week_one_upper_offset"]]
    forecasts = forecasts.merge(week_one_offsets, on=comparison_keys, how="left", validate="many_to_one")
    forecasts["repeated_q10"] = forecasts["q50"].add(forecasts["week_one_lower_offset"]).clip(lower=0)
    forecasts["repeated_q90"] = forecasts["q50"].add(forecasts["week_one_upper_offset"])

    for horizon_week, rows in forecasts.groupby("horizon_week"):
        losses = {
            "q10": pinball(rows[Cfg.SALES_UNITS], rows["q10"], quantile=0.1),
            "q90": pinball(rows[Cfg.SALES_UNITS], rows["q90"], quantile=0.9),
            "rmse_q10": pinball(rows[Cfg.SALES_UNITS], rows["rmse_q10"], quantile=0.1),
            "rmse_q90": pinball(rows[Cfg.SALES_UNITS], rows["rmse_q90"], quantile=0.9),
            "repeated_q10": pinball(rows[Cfg.SALES_UNITS], rows["repeated_q10"], quantile=0.1),
            "repeated_q90": pinball(rows[Cfg.SALES_UNITS], rows["repeated_q90"], quantile=0.9),
        }
        if horizon_week == 1:
            assert losses["q10"] + losses["q90"] <= 0.95 * (losses["rmse_q10"] + losses["rmse_q90"]), losses
            assert losses["q90"] <= losses["rmse_q90"], losses
        else:
            assert losses["q10"] + losses["q90"] <= losses["repeated_q10"] + losses["repeated_q90"], losses
            assert losses["q90"] <= losses["repeated_q90"], losses
