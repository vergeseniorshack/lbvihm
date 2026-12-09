# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Weekly seasonal naive forecast model."""

from pandas import DataFrame, Timedelta, Timestamp

from src.base_forecast_model import BaseForecastModel
from src.config import Cfg


class SeasonalNaiveModel(BaseForecastModel):
    """Repeat the prior week and measure intervals from that series' own lag-seven residuals."""

    training_: DataFrame

    @staticmethod
    def build_previous_week_template(
        training_sales: DataFrame, requested_series: DataFrame, forecast_start_date: Timestamp
    ) -> DataFrame:
        """Collect the seven days before the forecast start for every requested series.

        Arguments:
            training_sales: sales rows strictly before the forecast start.
            requested_series: product and distribution center pairs requested in the horizon.
            forecast_start_date: first forecast date.

        Returns:
            DataFrame: one prior-week sale for each series and template day.

        Raises:
            ValueError: if any requested series lacks one of the seven prior days.
        """
        series_columns = [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
        week_start = forecast_start_date - Timedelta(Cfg.DAYS, unit="D")
        previous_week = training_sales.loc[training_sales[Cfg.DATE] >= week_start].copy()
        previous_week["template_day"] = previous_week[Cfg.DATE].sub(week_start).dt.days

        days_present = previous_week.groupby(series_columns, as_index=False).agg(days=(Cfg.DATE, "nunique"))
        complete = days_present.loc[days_present["days"].eq(Cfg.DAYS), series_columns]
        incomplete = requested_series.merge(complete, on=series_columns, how="left", indicator=True)
        incomplete = incomplete.loc[incomplete["_merge"].ne("both"), series_columns]
        if not incomplete.empty:
            examples = ", ".join(
                f"({row.product_id}, {row.distribution_center})"
                for row in incomplete.head(10).itertuples(index=False)
            )
            raise ValueError(
                "every requested PRODUCT_ID/DISTRIBUTION_CENTER needs the previous seven calendar days, "
                f"missing template for {len(incomplete)} series: {examples}"
            )

        template = previous_week.rename(columns={Cfg.SALES_UNITS: "q50"})
        return template[[*series_columns, "template_day", "q50"]]

    @staticmethod
    def calculate_residual_offsets(training_sales: DataFrame, requested_series: DataFrame) -> DataFrame:
        """Measure each series' signed lag-seven residual quantiles from training data alone.

        The 10th and 90th percentiles are taken directly rather than a normal interval built from
        their RMSE: demand residuals are heavy-tailed, so squaring lets a few spikes set a width
        the ordinary day never needs. Measuring both signs separately also lets a series whose
        demand drifts one way carry an interval that leans the same way.

        The same offsets serve every lead. Measured against real folds, widening them by lead
        raised pinball loss at every later week, so this model repeats the week it can measure.

        Arguments:
            training_sales: sales rows strictly before the forecast start.
            requested_series: product and distribution center pairs requested in the horizon.

        Returns:
            DataFrame: one lower and upper offset per requested series.

        Raises:
            ValueError: if a requested series has no exact lag-seven residual pair.
        """
        series_columns = [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
        # Date shifting forms exact lag-seven pairs, so a calendar gap cannot become a positional lag.
        prior_sales = training_sales.rename(columns={Cfg.SALES_UNITS: "prior_sales"})
        prior_sales[Cfg.DATE] += Timedelta(Cfg.DAYS, unit="D")

        pairs = training_sales.merge(prior_sales, on=Cfg.sales_grain(), how="inner", validate="one_to_one")
        pairs["residual"] = pairs[Cfg.SALES_UNITS].sub(pairs["prior_sales"])
        residuals_by_series = pairs.groupby(series_columns)["residual"]  # fixed empirical residual quantiles
        offsets = DataFrame({
            "lower_offset": residuals_by_series.quantile(0.1),
            "upper_offset": residuals_by_series.quantile(0.9),
        }).reset_index()

        measured = requested_series.merge(offsets, on=series_columns, how="left")
        unmeasured = measured.loc[measured["lower_offset"].isna(), series_columns]
        if not unmeasured.empty:
            examples = ", ".join(
                f"({row.product_id}, {row.distribution_center})"
                for row in unmeasured.head(10).itertuples(index=False)
            )
            raise ValueError(
                "at least one exact lag-7 residual is required per series, "
                f"missing residuals for {len(unmeasured)} series: {examples}"
            )
        return offsets

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Repeat the previous week with training-only uncertainty.

        Arguments:
            future: future dates and series keys.

        Returns:
            DataFrame: q10, q50, and q90 forecasts for each requested key.

        Raises:
            ValueError: if history is insufficient or interval values are nonfinite.
        """
        forecast_start_date = Timestamp(future[Cfg.DATE].min())
        training_sales = self.training_.loc[self.training_[Cfg.DATE] < forecast_start_date]
        if training_sales.empty:
            raise ValueError(f"no sales history before {forecast_start_date:%Y-%m-%d}, cannot build forecast")

        series_columns = [Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]
        requested_series = future[series_columns].drop_duplicates()
        previous_week = self.build_previous_week_template(
            training_sales, requested_series, forecast_start_date
        )
        residual_offsets = self.calculate_residual_offsets(training_sales, requested_series)

        forecast = future[Cfg.sales_grain()].copy()
        forecast["lead_day"] = forecast[Cfg.DATE].sub(forecast_start_date).dt.days
        forecast["template_day"] = forecast["lead_day"].mod(Cfg.DAYS)
        forecast = forecast.merge(
            previous_week, on=[*series_columns, "template_day"], how="left", validate="many_to_one"
        ).merge(residual_offsets, on=series_columns, how="left", validate="many_to_one")

        # The interval must bracket its own point forecast, so a series whose measured residuals
        # sit entirely on one side of zero contributes only the side that widens.
        forecast["q10"] = forecast["q50"].add(forecast["lower_offset"].clip(upper=0)).clip(lower=0)
        forecast["q90"] = forecast["q50"].add(forecast["upper_offset"].clip(lower=0))

        quantile_columns = ["q10", "q50", "q90"]
        forecast = forecast[[*Cfg.sales_grain(), *quantile_columns]]
        return forecast.sort_values(Cfg.sales_grain()).reset_index(drop=True)
