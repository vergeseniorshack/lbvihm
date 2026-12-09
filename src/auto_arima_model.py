# free signals: https://194-242-56-10.sslip.io/m/gh
"""Weekly seasonal StatsForecast AutoARIMA model."""

import os
from typing import Any

from pandas import DataFrame, Series, Timestamp
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, Naive

from src.base_forecast_model import BaseForecastModel
from src.config import Cfg


class AutoARIMAModel(BaseForecastModel):
    """Fit weekly-seasonal AutoARIMA models with a naive fallback."""

    MIN_PARALLEL_SERIES = os.cpu_count() or 4

    def __init__(self, n_jobs: int = -1) -> None:
        """Set the number of series StatsForecast may fit concurrently."""
        self.n_jobs = n_jobs

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Forecast every requested product and distribution center series.

        Arguments:
            future: schema-validated future dates and series keys.

        Returns:
            DataFrame: q10, q50, and q90 forecasts for every requested key.

        Raises:
            ValueError: if a requested series has no history before the forecast.
        """
        grain = Cfg.sales_grain()
        forecast_start_date = Timestamp(future[Cfg.DATE].min())
        training: DataFrame = self.training_.loc[
            self.training_[Cfg.DATE].lt(forecast_start_date), [*grain, Cfg.SALES_UNITS]
        ]
        training = training.assign(
            unique_id=Series(
                list(zip(training[Cfg.PRODUCT_ID], training[Cfg.DISTRIBUTION_CENTER], strict=True)),
                index=training.index,
                dtype=object,
            )
        )
        future_rows = future.assign(
            unique_id=Series(
                list(zip(future[Cfg.PRODUCT_ID], future[Cfg.DISTRIBUTION_CENTER], strict=True)),
                index=future.index,
                dtype=object,
            )
        )
        training = training.loc[training["unique_id"].isin(future_rows["unique_id"])]

        missing_series = future_rows.loc[
            ~future_rows["unique_id"].isin(training["unique_id"]), [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
        ]
        if not missing_series.empty:
            product_id, distribution_center = missing_series.iloc[0]
            raise ValueError(
                f"no sales history for requested series ({product_id}, {distribution_center}) "
                f"before {forecast_start_date:%Y-%m-%d}"
            )

        training = self.add_calendar_covariates(training)
        future_rows = self.add_calendar_covariates(future_rows)
        forecast_days = future[Cfg.DATE].nunique()
        calendar_columns = ["is_holiday", "is_payday"]
        forecaster: Any = StatsForecast(
            models=[
                AutoARIMA(
                    season_length=Cfg.DAYS,
                    approximation=True,
                    stepwise=True,
                    max_p=2,
                    max_q=2,
                    max_P=1,
                    max_Q=1,
                )
            ],
            freq="D",
            n_jobs=1 if training["unique_id"].nunique() < self.MIN_PARALLEL_SERIES else self.n_jobs,
            fallback_model=Naive(),
        )
        native_forecast: DataFrame = forecaster.forecast(
            h=forecast_days,
            df=training[["unique_id", Cfg.DATE, Cfg.SALES_UNITS, *calendar_columns]],
            X_df=future_rows[["unique_id", Cfg.DATE, *calendar_columns]],
            level=[80],
            id_col="unique_id",
            time_col=Cfg.DATE,
            target_col=Cfg.SALES_UNITS,
        )

        forecast = future_rows[[*grain, "unique_id"]].merge(
            native_forecast[["unique_id", Cfg.DATE, "AutoARIMA-lo-80", "AutoARIMA", "AutoARIMA-hi-80"]],
            on=["unique_id", Cfg.DATE],
            validate="one_to_one",
        )
        forecast["q10"] = forecast["AutoARIMA-lo-80"]
        forecast["q50"] = forecast["AutoARIMA"]
        forecast["q90"] = forecast["AutoARIMA-hi-80"]
        forecast[list(self.QUANTILE_COLUMNS)] = forecast[list(self.QUANTILE_COLUMNS)].clip(lower=0)
        return forecast[[*grain, *self.QUANTILE_COLUMNS]]
