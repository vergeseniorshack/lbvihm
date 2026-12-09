# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the LightGBM forecasting model."""

from collections.abc import Callable

import numpy
import pytest
from pandas import DataFrame, DatetimeIndex, Series, Timedelta, Timestamp, concat, date_range
from pandas.testing import assert_frame_equal

from src.config import Cfg
from src.lightgbm_model import LightGBMModel
from src.metrics import wape


@pytest.mark.parametrize("forecast_days", [Cfg.DAYS, 28])
def test_lightgbm_training_rows_use_sales_from_each_forecast_cutoff(
    history: Callable[..., DataFrame], forecast_days: int
) -> None:
    """Every training horizon uses sales from the day before that horizon."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=forecast_days + Cfg.DAYS + 1, freq="D")
    daily_history: DataFrame = history([
        (date.strftime("%Y-%m-%d"), "A", "DC1", float(day + 1)) for day, date in enumerate(dates)
    ])
    model: LightGBMModel = LightGBMModel(forecast_days=forecast_days)

    features: DataFrame
    target: Series
    features, target = model.build_training_rows(daily_history)
    expected_cutoff_sales: list[float] = [1.0] * forecast_days + [float(Cfg.DAYS + 1)] * forecast_days
    expected_lead_days: list[int] = list(range(forecast_days)) * 2
    expected_targets: list[float] = [float(value) for value in range(2, forecast_days + 2)] + [
        float(value) for value in range(Cfg.DAYS + 2, Cfg.DAYS + forecast_days + 2)
    ]

    numpy.testing.assert_array_equal(features[Cfg.SALES_UNITS], expected_cutoff_sales)
    numpy.testing.assert_array_equal(features["lead_day"], expected_lead_days)
    numpy.testing.assert_array_equal(target, expected_targets)


def test_lightgbm_uses_planned_inputs_without_reading_future_sales(
    history: Callable[..., DataFrame],
) -> None:
    """Price and promotion affect forecasts while future sales do not."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=112, freq="D")
    prices: list[float] = [5.0 if day % 5 < 2 else 15.0 for day in range(len(dates))]
    promotions: list[int] = [int(day % 3 == 0) for day in range(len(dates))]
    sales: list[float] = [
        20.0 + (15.0 - price) * 5.0 + promotion * 100.0
        for price, promotion in zip(prices, promotions, strict=True)
    ]
    daily_history: DataFrame = history([
        (date.strftime("%Y-%m-%d"), "A", "DC1", float(sales[day])) for day, date in enumerate(dates)
    ])
    daily_history[Cfg.UNIT_PRICE] = prices
    daily_history[Cfg.IS_PROMOTION] = promotions
    daily_history = concat(
        [daily_history.assign(**{Cfg.PRODUCT_ID: product_id}) for product_id in ("A", "B", "C", "D")],
        ignore_index=True,
    )
    training: DataFrame = daily_history.loc[daily_history[Cfg.DATE].lt(dates[84])]
    future: DataFrame = daily_history.loc[daily_history[Cfg.DATE].ge(dates[84])]

    model: LightGBMModel = LightGBMModel(forecast_days=28, boost_rounds=50).fit(training)
    forecast: DataFrame = model.predict(future)
    forecast_with_changed_targets: DataFrame = model.predict(future.assign(**{Cfg.SALES_UNITS: 1_000_000.0}))
    low_price_forecast: DataFrame = model.predict(future.assign(**{Cfg.UNIT_PRICE: 5.0}))
    high_price_forecast: DataFrame = model.predict(future.assign(**{Cfg.UNIT_PRICE: 15.0}))
    regular_forecast: DataFrame = model.predict(future.assign(**{Cfg.IS_PROMOTION: 0}))
    promotion_forecast: DataFrame = model.predict(future.assign(**{Cfg.IS_PROMOTION: 1}))

    assert_frame_equal(forecast, forecast_with_changed_targets)
    assert not low_price_forecast.equals(high_price_forecast)
    assert not regular_forecast.equals(promotion_forecast)
    assert_frame_equal(
        forecast.loc[:, Cfg.sales_grain()], future.loc[:, Cfg.sales_grain()].reset_index(drop=True)
    )

    quantiles: numpy.ndarray = forecast.loc[:, list(model.QUANTILE_COLUMNS)].to_numpy(dtype=float)
    assert numpy.isfinite(quantiles).all()
    assert (quantiles >= 0).all()
    assert (quantiles[:, 0] <= quantiles[:, 1]).all()
    assert (quantiles[:, 1] <= quantiles[:, 2]).all()


def test_lightgbm_repeated_fits_are_deterministic(
    history: Callable[..., DataFrame],
) -> None:
    """The same training rows and settings produce the same forecast."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=5 * Cfg.DAYS + 1, freq="D")
    daily_history: DataFrame = history([
        (date.strftime("%Y-%m-%d"), "A", "DC1", float(day + 1)) for day, date in enumerate(dates)
    ])
    training: DataFrame = daily_history.iloc[: -Cfg.DAYS]
    future: DataFrame = daily_history.iloc[-Cfg.DAYS :]
    first_model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS, boost_rounds=3).fit(training)
    second_model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS, boost_rounds=3).fit(training)
    first_forecast: DataFrame = first_model.predict(future)
    second_forecast: DataFrame = second_model.predict(future)

    assert_frame_equal(first_forecast, second_forecast)


def test_lightgbm_uses_only_history_supported_training_origins(
    history: Callable[..., DataFrame],
) -> None:
    """Training uses one complete origin when earlier starts predate history."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=Cfg.DAYS + 1, freq="D")
    training: DataFrame = history([
        (date.strftime("%Y-%m-%d"), "A", "DC1", float(day + 1)) for day, date in enumerate(dates)
    ])

    model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS, boost_rounds=1)
    features: DataFrame
    target: Series
    features, target = model.build_training_rows(training)

    assert len(features) == Cfg.DAYS
    assert features[Cfg.SALES_UNITS].eq(1.0).all()
    numpy.testing.assert_array_equal(target, numpy.arange(2.0, Cfg.DAYS + 2.0))


def test_lightgbm_excludes_incomplete_series_from_a_training_origin(
    history: Callable[..., DataFrame],
) -> None:
    """A complete series still trains when another series is missing a target day."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=Cfg.DAYS + 1, freq="D")
    rows: list[tuple[str, str, str, float]] = []
    product_id: str
    for product_id in ("A", "B"):
        day: int
        date: Timestamp
        for day, date in enumerate(dates):
            if product_id == "B" and day == 4:
                continue
            rows.append((date.strftime("%Y-%m-%d"), product_id, "DC1", float(day + 1)))
    training: DataFrame = history(rows)

    model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS)
    features: DataFrame
    target: Series
    features, target = model.build_training_rows(training)

    assert len(features) == Cfg.DAYS
    assert features[Cfg.PRODUCT_ID].eq("A").all()
    numpy.testing.assert_array_equal(target, numpy.arange(2.0, Cfg.DAYS + 2.0))


def test_lightgbm_requires_planned_inputs(history: Callable[..., DataFrame]) -> None:
    """A forecast requires planned price and promotion columns."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=Cfg.DAYS * 2 + 1, freq="D")
    training: DataFrame = history([
        (date.strftime("%Y-%m-%d"), "A", "DC1", float(day + 1)) for day, date in enumerate(dates)
    ])
    model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS, boost_rounds=1).fit(training)
    forecast_start: Timestamp = Timestamp(dates[-1]) + Timedelta(1, unit="D")

    missing_plans: DataFrame = DataFrame({
        Cfg.DATE: [forecast_start],
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
    })
    with pytest.raises(ValueError, match="must contain planned columns"):
        model.predict(missing_plans)


def test_lightgbm_keeps_synthetic_growth_wape_below_six_percent() -> None:
    """The real backend learns a simple multi-series weekly growth pattern."""
    dates: DatetimeIndex = date_range("2026-01-01", periods=15 * Cfg.DAYS, freq="D")
    rows: list[dict[str, object]] = []
    series_number: int
    for series_number in range(24):
        base_sales: float = 20.0 + 4.0 * series_number
        day: int
        date: Timestamp
        for day, date in enumerate(dates):
            week: int = day // Cfg.DAYS
            rows.append({
                Cfg.DATE: date,
                Cfg.PRODUCT_ID: f"U{series_number:02d}",
                Cfg.DISTRIBUTION_CENTER: "DC1",
                Cfg.SALES_UNITS: base_sales * 1.04**week,
                Cfg.UNIT_PRICE: 3.0,
                Cfg.IS_PROMOTION: 0,
            })

    history: DataFrame = DataFrame(rows)
    forecast_start: Timestamp = dates[-Cfg.DAYS]
    training: DataFrame = history.loc[history[Cfg.DATE].lt(forecast_start)]
    holdout: DataFrame = history.loc[history[Cfg.DATE].ge(forecast_start)]
    model: LightGBMModel = LightGBMModel(forecast_days=Cfg.DAYS).fit(training)
    forecast: DataFrame = model.predict(holdout)
    actual: Series = holdout[Cfg.SALES_UNITS].reset_index(drop=True)
    forecast_wape: float = wape(actual, forecast["q50"])

    assert_frame_equal(
        forecast[Cfg.sales_grain()],
        holdout[Cfg.sales_grain()].reset_index(drop=True),
    )
    assert forecast_wape < 0.06
