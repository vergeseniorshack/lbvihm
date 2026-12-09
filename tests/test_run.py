"""Tests for full rolling-origin model selection and pipeline wiring.

No forecast, metric, or scorecard is doubled. The four CSV loaders are replaced with the synthetic
'pipeline_tables' so a real-scale dataset is not needed, and the forecast models are replaced with
'FixedForecastModel' so the selected winner is known in advance. Everything between them -- the
rolling-origin backtest, scoring, selection, and replenishment -- runs for real.
"""

import runpy
import sys
from dataclasses import replace
from inspect import getfile
from pathlib import Path
from unittest.mock import Mock

import pytest
from pandas import DataFrame, MultiIndex, Series, Timedelta, Timestamp, date_range, read_csv

from src import config, forecast, ingest, replenishment, run
from src.base_forecast_model import BaseForecastModel
from src.config import Cfg

# 'main' fixes its own benchmark window: 18 weekly origins, each forecasting four whole weeks.
ORIGIN_COUNT = 18
HORIZON_DAYS = 4 * Cfg.DAYS
# 'pipeline_tables' carries a single series, so each origin scores one row per forecast day.
BACKTEST_ROWS = ORIGIN_COUNT * HORIZON_DAYS


class FixedForecastModel(BaseForecastModel):
    """Return one fixed interval while exercising the real model boundary."""

    def __init__(self, median: float) -> None:
        """Set the median every forecast row returns, one unit inside each interval bound."""
        self.median = median

    def predict_from_validated(self, future: DataFrame) -> DataFrame:
        """Return fixed quantiles for every validated forecast key."""
        return future[Cfg.sales_grain()].assign(
            q10=max(0.0, self.median - 1),
            q50=self.median,
            q90=self.median + 1,
        )


@pytest.mark.parametrize(
    "selection_case",
    [(12.0, "auto_arima"), (10.0, "seasonal_naive")],
    ids=["strict-minimum", "naive-tie"],
)
def test_main_scores_every_full_backtest_and_passes_the_matching_winner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline_tables: dict[str, DataFrame],
    selection_case: tuple[float, str],
) -> None:
    """Every enabled model is backtested in full, and the order is placed with the winner itself.

    Both cases score seasonal naive against a better AutoARIMA and a worse LightGBM: the first where
    AutoARIMA alone holds the lowest order-cycle WAPE, the second where it ties seasonal naive and
    the tie must go to the baseline.
    """
    naive_forecast, expected_model_name = selection_case
    daily_forecast = {
        "seasonal_naive": naive_forecast,
        "auto_arima": 10.0,
        "lightgbm": 13.0,
    }
    snapshot_date = pipeline_tables["DailyStoreInventory"][Cfg.DATE].max()
    models = {
        model_name: FixedForecastModel(model_forecast)
        for model_name, model_forecast in daily_forecast.items()
    }
    orders = Mock(wraps=replenishment.build_order_recommendation)

    # 'runpy' re-executes run.py, so its own imports rebind from these source modules. Patching the
    # already-imported 'run' would have no effect on the copy that runs, and only this route covers
    # the '__main__' argument parsing.
    monkeypatch.setattr(config, "Cfg", replace(Cfg, DATA_DIR=tmp_path))
    for attribute, table in pipeline_tables.items():
        monkeypatch.setattr(ingest, attribute, Mock(load=Mock(return_value=table)))
    for attribute, model_name in (
        ("SeasonalNaiveModel", "seasonal_naive"),
        ("AutoARIMAModel", "auto_arima"),
        ("LightGBMModel", "lightgbm"),
    ):
        monkeypatch.setattr(forecast, attribute, Mock(return_value=models[model_name]))
    monkeypatch.setattr(replenishment, "build_order_recommendation", orders)

    module_path = getfile(run)
    monkeypatch.setattr(sys, "argv", [module_path, "--run_arima"])
    runpy.run_path(module_path, run_name="__main__")

    selected_model, selected_backtest, _, _, protection_days = orders.call_args.args
    assert selected_model is models[expected_model_name]
    assert selected_model.training_[Cfg.DATE].max() == snapshot_date
    assert len(selected_backtest) == BACKTEST_ROWS
    assert selected_backtest["origin"].nunique() == ORIGIN_COUNT
    assert selected_backtest["q50"].eq(daily_forecast[expected_model_name]).all()
    assert protection_days.iloc[0] == 2 * Cfg.DAYS

    output_dir = tmp_path / "output"
    for model_name in daily_forecast:
        backtests = read_csv(
            output_dir / f"backtest_forecasts_{model_name}.csv",
            parse_dates=["origin", Cfg.DATE],
        )
        assert len(backtests) == BACKTEST_ROWS
        assert backtests["origin"].nunique() == ORIGIN_COUNT
    assert (output_dir / "orders_next_cycle.csv").exists()
    assert (output_dir / "monitoring_signals.csv").exists()


def test_main_writes_the_scored_backtest_and_no_summary_pooled_from_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline_tables: dict[str, DataFrame],
) -> None:
    """Each model leaves its scored rows and nothing that is only a pooling of them.

    Every scorecard is recomputable from the saved backtest, so writing one costs a file that
    nothing reads and a second copy of numbers that can drift from it. Listing the directory, rather
    than checking the backtests alone, is what keeps a derived file from creeping back in unnoticed.
    """
    # 'main' is called directly here, so the doubles must replace the names 'run' already imported.
    monkeypatch.setattr(run, "Cfg", replace(Cfg, DATA_DIR=tmp_path))
    for attribute, table in pipeline_tables.items():
        monkeypatch.setattr(run, attribute, Mock(load=Mock(return_value=table)))
    monkeypatch.setattr(run, "SeasonalNaiveModel", Mock(return_value=FixedForecastModel(10.0)))
    monkeypatch.setattr(run, "LightGBMModel", Mock(return_value=FixedForecastModel(13.0)))

    run.main()

    output_dir = tmp_path / "output"
    assert sorted(path.name for path in output_dir.glob("*.csv")) == [
        "backtest_forecasts_lightgbm.csv",
        "backtest_forecasts_seasonal_naive.csv",
        "monitoring_signals.csv",
        "orders_next_cycle.csv",
    ]


def test_main_without_arima_ignores_stale_auto_arima_reports(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    pipeline_tables: dict[str, DataFrame],
) -> None:
    """Without --run_arima, AutoARIMA is neither refit nor allowed to influence the run.

    Reports left behind by an earlier AutoARIMA run must not be printed, scored, or monitored, or a
    planner would read a number no model in this run produced.
    """
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    DataFrame({"model": ["auto_arima"], "wape": [123.456789]}).to_csv(
        output_dir / "metrics_portfolio_auto_arima.csv", index=False
    )
    DataFrame({"stale": [True]}).to_csv(output_dir / "backtest_forecasts_auto_arima.csv", index=False)
    # 'main' is called directly here, so the doubles must replace the names 'run' already imported.
    monkeypatch.setattr(run, "Cfg", replace(Cfg, DATA_DIR=tmp_path))
    for attribute, table in pipeline_tables.items():
        monkeypatch.setattr(run, attribute, Mock(load=Mock(return_value=table)))
    auto_arima_model = Mock(return_value=FixedForecastModel(1_000.0))
    monkeypatch.setattr(run, "AutoARIMAModel", auto_arima_model)

    run.main()

    auto_arima_model.assert_not_called()
    assert "123.456789" not in capsys.readouterr().out
    assert (output_dir / "orders_next_cycle.csv").exists()
    signals = read_csv(output_dir / "monitoring_signals.csv")
    assert set(signals["model"]) == {"lightgbm", "seasonal_naive"}


def test_model_selection_uses_each_positions_protection_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selection scores only the days each position's order must cover."""
    origin = Timestamp("2026-01-01")
    dates = [origin + Timedelta(day, unit="D") for day in range(21)]
    rows = [
        {
            "origin": origin,
            Cfg.DATE: date,
            Cfg.PRODUCT_ID: product_id,
            Cfg.DISTRIBUTION_CENTER: "DC1",
            Cfg.SALES_UNITS: 10.0,
            "q10": 0.0,
            "q50": 10.0,
            "q90": 20.0,
        }
        for product_id in ("A", "B")
        for date in dates
    ]
    seasonal = DataFrame(rows)
    seasonal.loc[
        seasonal[Cfg.PRODUCT_ID].eq("A") & seasonal[Cfg.DATE].ge(origin + Timedelta(7, unit="D")),
        "q50",
    ] = 0.0
    lightgbm = DataFrame(rows)
    lightgbm.loc[
        lightgbm[Cfg.PRODUCT_ID].eq("B") & lightgbm[Cfg.DATE].ge(origin + Timedelta(14, unit="D")),
        "q50",
    ] = 0.0
    forecasts = {"seasonal_naive": seasonal, "lightgbm": lightgbm}
    models = {name: FixedForecastModel(10.0) for name in forecasts}
    monkeypatch.setattr(run, "SeasonalNaiveModel", lambda: models["seasonal_naive"])
    monkeypatch.setattr(run, "LightGBMModel", lambda: models["lightgbm"])

    def backtest_for(model_name: str, *_evaluation_arguments: object) -> DataFrame:
        """Return the prepared backtest by name, so reordering the candidates cannot swap them."""
        return forecasts[model_name]

    monkeypatch.setattr(run, "evaluate_model", Mock(side_effect=backtest_for))
    protection_days = Series(
        [Cfg.DAYS, 3 * Cfg.DAYS],
        index=MultiIndex.from_tuples([("A", "DC1"), ("B", "DC1")], names=Cfg.series_grain()),
    )

    selected, _, _ = run.evaluate_models(DataFrame(), date_range(origin, periods=1), 3, protection_days)

    assert selected is models["seasonal_naive"]


def test_model_selection_rejects_a_protection_period_beyond_the_horizon() -> None:
    """A partial order cycle must not be presented as a complete selection score."""
    protection_days = Series(
        [Cfg.DAYS + 1],
        index=MultiIndex.from_tuples([("A", "DC1")], names=Cfg.series_grain()),
    )

    with pytest.raises(ValueError, match="exceeds the 7-day backtest horizon"):
        run.evaluate_models(DataFrame(), date_range("2026-01-01", periods=1), 1, protection_days)
