# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Daily demand forecasts from one shared LightGBM model."""

from typing import Self

import numpy
import numpy.typing as npt
from lightgbm import Booster, Dataset
from pandas import DataFrame, DatetimeIndex, Series, Timedelta, Timestamp, concat, date_range

from src.base_forecast_model import BaseForecastModel
from src.config import Cfg


class LightGBMModel(BaseForecastModel):
    """Forecast demand from prior sales, calendar, planned price, and promotion."""

    FEATURE_COLUMNS: tuple[str, ...] = (
        Cfg.PRODUCT_ID,
        Cfg.DISTRIBUTION_CENTER,
        "month",
        Cfg.SALES_UNITS,
        Cfg.UNIT_PRICE,
        Cfg.IS_PROMOTION,
        "day_of_week",
        "is_holiday",
        "is_payday",
        "lead_day",
    )
    MAX_TRAINING_ORIGINS: int = 12  # Twelve weekly starts cover roughly one recent quarter of demand.

    def __init__(self, forecast_days: int = 28, boost_rounds: int = 600) -> None:
        """Set the forecast length and number of boosting rounds.

        Arguments:
            forecast_days: Maximum number of consecutive days to forecast.
            boost_rounds: Number of trees trained for each quantile.
        """
        self.forecast_days: int = forecast_days
        self.boost_rounds: int = boost_rounds
        self.boosters_: dict[str, Booster] = {}

    @staticmethod
    def select_sales_before_forecast(training: DataFrame, forecast_start: Timestamp) -> DataFrame:
        """Select sales from the day before a forecast starts.

        Arguments:
            training: Daily demand rows.
            forecast_start: First day to forecast.

        Returns:
            Sales rows observed on that exact date.
        """
        lag_date: Timestamp = forecast_start - Timedelta(1, unit="D")
        previous_day_sales: DataFrame = training.loc[
            training[Cfg.DATE].eq(lag_date), [*Cfg.series_grain(), Cfg.SALES_UNITS]
        ]
        return previous_day_sales

    def prepare_model_features(self, rows: DataFrame) -> DataFrame:
        """Add calendar values and order the columns used by LightGBM.

        Arguments:
            rows: Dated rows with series keys, prior sales, and forecast lead days.

        Returns:
            The ordered model columns.
        """
        features: DataFrame = self.add_calendar_covariates(rows)
        features["month"] = features[Cfg.DATE].dt.month.astype("category")
        series_columns: list[str] = Cfg.series_grain()
        features[series_columns] = features[series_columns].astype("category")
        return features.loc[:, list(self.FEATURE_COLUMNS)]

    def build_training_rows(self, training: DataFrame) -> tuple[DataFrame, Series]:
        """Build leakage-safe features and targets for recent forecast starts.

        Each target day sees sales only from the day before its forecast start.
        Series without that value or a complete target period are excluded from
        that start.

        Arguments:
            training: Historical daily demand used to build recent forecast
                periods.

        Returns:
            Ordered model features and their demand targets.
        """
        candidate_starts: DatetimeIndex = date_range(
            end=training[Cfg.DATE].max() - Timedelta(self.forecast_days - 1, unit="D"),
            periods=self.MAX_TRAINING_ORIGINS,
            freq=f"{Cfg.DAYS}D",
        )
        earliest_forecast_start: Timestamp = training[Cfg.DATE].min() + Timedelta(1, unit="D")
        training_starts: DatetimeIndex = candidate_starts[candidate_starts >= earliest_forecast_start]
        training_frames: list[DataFrame] = []

        forecast_start: Timestamp
        for forecast_start in training_starts:
            sales_before_forecast: DataFrame = self.select_sales_before_forecast(training, forecast_start)
            day_after_targets: Timestamp = forecast_start + Timedelta(self.forecast_days, unit="D")
            targets: DataFrame = training.loc[
                training[Cfg.DATE].between(forecast_start, day_after_targets, inclusive="left"),
                list(Cfg.DAILY_SALES_COLUMNS),
            ]
            target_day_counts: Series = targets.groupby(Cfg.series_grain())[Cfg.DATE].transform("nunique")
            complete_targets: DataFrame = targets.loc[target_day_counts.eq(self.forecast_days)].rename(
                columns={Cfg.SALES_UNITS: "target_sales"}
            )
            training_rows: DataFrame = complete_targets.merge(
                sales_before_forecast, on=Cfg.series_grain(), how="inner", validate="many_to_one"
            )
            training_rows["lead_day"] = training_rows[Cfg.DATE].sub(forecast_start).dt.days
            training_frames.append(training_rows)

        labelled_rows: DataFrame = concat(training_frames, ignore_index=True)
        features: DataFrame = self.prepare_model_features(labelled_rows)
        return features, labelled_rows["target_sales"]

    def fit(self, training: DataFrame) -> Self:
        """Train shared lower, middle, and upper demand forecasts.

        Arguments:
            training: Daily demand before the forecast starts.

        Returns:
            This fitted model.
        """
        super().fit(training)
        features: DataFrame
        target: Series
        features, target = self.build_training_rows(self.training_)
        self.boosters_.clear()
        column: str
        alpha: float
        for column, alpha in zip(self.QUANTILE_COLUMNS, (0.1, 0.5, 0.9), strict=True):
            parameters: dict[str, object] = {
                "objective": "quantile",
                "alpha": alpha,
                "learning_rate": 0.05,  # Small steps reduce overfitting across many rounds.
                "num_leaves": 31,  # The default limits tree complexity.
                "min_data_in_leaf": 100,  # Larger leaves reduce sparse-series noise.
                "feature_fraction": 0.8,  # Omit 20% of features to reduce overfitting.
                "bagging_fraction": 0.8,  # Use 80% of rows to reduce overfitting.
                "bagging_freq": 1,  # Refresh the row sample to regularize every tree.
                "seed": 0,  # Make row and feature sampling repeatable.
                "deterministic": True,
                "force_row_wise": True,
                "verbose": -1,  # Suppress training output during repeated backtests.
            }
            training_data: Dataset = Dataset(data=features, label=target, params=parameters)
            booster: Booster = Booster(params=parameters, train_set=training_data)
            completed_rounds: int = 0
            while completed_rounds < self.boost_rounds:
                booster.update()
                completed_rounds += 1
            self.boosters_[column] = booster.free_dataset()

        return self

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Forecast the requested dates for each series.

        Arguments:
            future: Dates, series keys, planned prices, and planned promotions
                to forecast.

        Returns:
            Forecast rows in the same order with lower, middle, and upper values.

        Raises:
            ValueError: If planned inputs are missing.
        """
        missing_planned_columns: list[str] = [
            column for column in (Cfg.UNIT_PRICE, Cfg.IS_PROMOTION) if column not in future
        ]
        if missing_planned_columns:
            raise ValueError(f"future must contain planned columns: {missing_planned_columns}")
        future_rows: DataFrame = future.loc[:, list(Cfg.PLANNED_SALES_COLUMNS)].reset_index(drop=True)
        forecast_start: Timestamp = future_rows[Cfg.DATE].min()
        lagged_sales: DataFrame = self.select_sales_before_forecast(self.training_, forecast_start)
        model_rows: DataFrame = future_rows.merge(
            lagged_sales, on=Cfg.series_grain(), how="left", validate="many_to_one", sort=False
        )
        model_rows["lead_day"] = model_rows[Cfg.DATE].sub(forecast_start).dt.days
        features: DataFrame = self.prepare_model_features(model_rows)

        predictions: dict[str, npt.NDArray[numpy.float64]] = {}
        column: str
        for column in self.QUANTILE_COLUMNS:
            values: npt.NDArray[numpy.float64] = numpy.asarray(
                self.boosters_[column].predict(features, validate_features=True), dtype=numpy.float64
            )
            predictions[column] = numpy.maximum(values, 0)

        median: npt.NDArray[numpy.float64] = predictions["q50"]
        return future_rows.loc[:, Cfg.sales_grain()].assign(
            q10=numpy.minimum(predictions["q10"], median),
            q50=median,
            q90=numpy.maximum(predictions["q90"], median),
        )
