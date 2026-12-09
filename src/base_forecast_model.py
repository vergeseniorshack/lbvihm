"""Shared forecast-model interface and boundary validation."""

from typing import Self

import pandera.pandas as pa
from holidays import country_holidays
from numpy import isfinite
from pandas import DataFrame, Series, Timedelta, date_range
from pandas.tseries.offsets import BDay

from src.config import Cfg


class BaseForecastModel:
    """Shared interface and boundary validation for forecast models."""

    QUANTILE_COLUMNS: tuple[str, str, str] = ("q10", "q50", "q90")
    training_: DataFrame
    TRAINING_SCHEMA = pa.DataFrameSchema(
        {
            Cfg.DATE: pa.Column("datetime64[ns]", nullable=False),
            Cfg.PRODUCT_ID: pa.Column(str, nullable=False),
            Cfg.DISTRIBUTION_CENTER: pa.Column(str, nullable=False),
            Cfg.SALES_UNITS: pa.Column(
                float, checks=[pa.Check(Series.ge, other=0), pa.Check(isfinite)], nullable=False
            ),
        },
        strict=False,
        unique=Cfg.sales_grain(),
    )
    FUTURE_SCHEMA = pa.DataFrameSchema(
        {
            Cfg.DATE: pa.Column("datetime64[ns]", nullable=False),
            Cfg.PRODUCT_ID: pa.Column(str, nullable=False),
            Cfg.DISTRIBUTION_CENTER: pa.Column(str, nullable=False),
        },
        strict=False,
        unique=Cfg.sales_grain(),
    )

    @staticmethod
    def add_calendar_covariates(frame: DataFrame) -> DataFrame:
        """Add future-known US calendar columns to a copy of a dated frame.

        Arguments:
            frame: rows containing a date column.

        Returns:
            DataFrame: copied rows with integer holiday, payday, and weekday columns.
        """
        holiday_calendar = country_holidays(Cfg.COUNTRY, years=frame[Cfg.DATE].dt.year.unique())
        paydays = {
            BDay().rollback(payday)
            for payday in date_range(
                frame[Cfg.DATE].min(), frame[Cfg.DATE].max() + Timedelta(2, unit="D"), freq="SME"
            )
        }
        return frame.assign(
            is_holiday=frame[Cfg.DATE].dt.date.isin(holiday_calendar).astype(int),
            is_payday=frame[Cfg.DATE].isin(paydays).astype(int),
            day_of_week=frame[Cfg.DATE].dt.dayofweek,
        )

    def fit(self, training: DataFrame) -> Self:
        """Validate and store historical observations without discarding context columns.

        Arguments:
            training: historical observations.

        Returns:
            BaseForecastModel: fitted model.

        Raises:
            ValueError: if training is empty.
        """
        if training.empty:
            raise ValueError("training cannot be empty")
        self.training_ = self.TRAINING_SCHEMA.validate(training)
        return self

    def predict(self, future: DataFrame) -> DataFrame:
        """Validate inputs and outputs around a concrete forecast.

        Arguments:
            future: future dates and series keys.

        Returns:
            DataFrame: validated point or interval forecasts.

        Raises:
            RuntimeError: if the model has not been fitted.
        """
        if not hasattr(self, "training_"):
            raise RuntimeError(f"{type(self).__name__} must be fitted before prediction")
        model_future = self.validate_future_frame(future)
        predictions = self.predict_from_validated(model_future)
        self.validate_predictions(predictions)
        return predictions

    def validate_future_frame(self, future: DataFrame) -> DataFrame:
        """Validate future context and remove only the unknown demand target.

        Arguments:
            future: future dates, series keys, and optional context columns.

        Returns:
            DataFrame: validated future context without sales_units.

        Raises:
            ValueError: if future is empty.
        """
        if future.empty:
            raise ValueError("future cannot be empty")
        validated = self.FUTURE_SCHEMA.validate(future)
        return validated.drop(columns=Cfg.SALES_UNITS, errors="ignore")

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Forecast schema-validated future keys in a concrete model.

        Arguments:
            future: schema-validated future dates and series keys.

        Raises:
            NotImplementedError: always, as concrete models implement prediction.
        """
        raise NotImplementedError

    @classmethod
    def validate_predictions(cls, predictions: DataFrame) -> None:
        """Reject missing, nonfinite, negative, or crossed forecast quantiles.

        Arguments:
            predictions: point or interval forecasts returned by a model.

        Raises:
            ValueError: if forecasts are empty, incomplete, nonnumeric, or invalid.
        """
        if predictions.empty:
            raise ValueError("predictions cannot be empty")
        if "q50" not in predictions:
            raise ValueError("predictions must contain q50")

        has_lower_bound = "q10" in predictions
        if has_lower_bound != ("q90" in predictions):
            raise ValueError("predictions must contain both q10 and q90")

        quantile_columns = list(cls.QUANTILE_COLUMNS) if has_lower_bound else ["q50"]
        try:
            values = predictions[quantile_columns].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("prediction quantiles must be numeric") from error
        if not (isfinite(values) & (values >= 0)).all():
            raise ValueError("predictions must be finite and nonnegative")

        if has_lower_bound:
            ordered = predictions["q10"].le(predictions["q50"])
            ordered &= predictions["q50"].le(predictions["q90"])
            if not ordered.all():
                raise ValueError("prediction quantiles must satisfy q10 <= q50 <= q90")
