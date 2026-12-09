# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the AutoARIMA forecasting model."""

from collections.abc import Callable

import numpy
import pytest
from pandas import DataFrame, Timestamp, date_range
from pandas.testing import assert_frame_equal

from src.auto_arima_model import AutoARIMAModel
from src.config import Cfg


@pytest.mark.filterwarnings(
    r"ignore:possible convergence problem.*minimize gave code [23]\]:UserWarning:statsforecast\.arima"
)
def test_auto_arima_real_backend_is_leakage_safe(history: Callable[..., DataFrame]) -> None:
    """The public API forecasts multiple series without reading post-origin targets."""
    dates = date_range("2025-11-01", periods=112, freq="D")
    rows = [(date.strftime("%Y-%m-%d"), "A", "DC1", float(10 + date.dayofweek)) for date in dates]
    rows.extend(
        (date.strftime("%Y-%m-%d"), "B", "DC1", float(20 + 2 * date.dayofweek)) for date in dates[14:]
    )
    daily_history = history(rows)
    forecast_start = Timestamp(dates[84])
    training = daily_history.loc[daily_history[Cfg.DATE].lt(forecast_start)]
    future = daily_history.loc[daily_history[Cfg.DATE].ge(forecast_start)]

    model = AutoARIMAModel(n_jobs=1).fit(training)
    forecast = model.predict(future)

    contaminated_history = daily_history.assign(**{
        Cfg.SALES_UNITS: daily_history[Cfg.SALES_UNITS].where(
            daily_history[Cfg.DATE].lt(forecast_start), 1_000_000.0
        )
    })
    contaminated_forecast = (
        AutoARIMAModel(n_jobs=1)
        .fit(contaminated_history)
        .predict(future.assign(**{Cfg.SALES_UNITS: 2_000_000.0}))
    )

    assert_frame_equal(forecast, contaminated_forecast)
    assert_frame_equal(
        forecast.loc[:, Cfg.sales_grain()],
        future.loc[:, Cfg.sales_grain()].reset_index(drop=True),
    )

    quantiles = forecast.loc[:, list(model.QUANTILE_COLUMNS)].to_numpy(dtype=float)
    assert numpy.isfinite(quantiles).all()
    assert (quantiles >= 0).all()
    assert (quantiles[:, 0] <= quantiles[:, 1]).all()
    assert (quantiles[:, 1] <= quantiles[:, 2]).all()

    unseen_future = future.loc[future[Cfg.PRODUCT_ID].eq("A")].assign(**{Cfg.PRODUCT_ID: "unseen"})
    with pytest.raises(ValueError, match="no sales history for requested series"):
        model.predict(unseen_future)
