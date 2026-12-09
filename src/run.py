"""Orchestrate leakage-safe rolling-origin model evaluation."""

from argparse import ArgumentParser
from datetime import timedelta
from pathlib import Path

from pandas import DataFrame, DatetimeIndex, Series, concat, date_range

from src.base_forecast_model import BaseForecastModel
from src.config import Cfg
from src.evaluate import backtest, pool_metrics
from src.forecast import AutoARIMAModel, LightGBMModel, SeasonalNaiveModel
from src.ingest import (
    DailySales,
    DailyStoreInventory,
    ProductCatalog,
    StoreCatalog,
    build_daily_inventory,
    build_daily_sales_table,
    build_planning_positions,
)
from src.monitor import main as run_monitoring
from src.replenishment import build_order_recommendation


def evaluate_model(
    model_name: str, model: BaseForecastModel, history: DataFrame, cutoffs: DatetimeIndex, horizon_weeks: int
) -> DataFrame:
    """Backtest one model and write the scored rows every later summary is derived from.

    Only the forecasts are saved. The scorecards this used to write beside them -- by origin, by
    horizon week, by cluster, by series, and the two portfolio summaries -- are poolings of this one
    table that nothing reads back, so they duplicated the same numbers into six more files per model.
    'pool_metrics' and 'equal_series_metrics' rebuild any of them from the saved forecasts.

    Arguments:
        model_name: stable name used in reports and filenames.
        model: forecast model to evaluate.
        history: shared historical demand table.
        cutoffs: shared weekly forecast origins.
        horizon_weeks: weeks forecast at every origin.

    Returns:
        Row-level backtest forecasts.
    """
    output_dir: Path = Cfg.DATA_DIR / "output"
    forecasts, _ = backtest(model, history, cutoffs, horizon_weeks)
    forecasts.to_csv(output_dir / f"backtest_forecasts_{model_name}.csv", index=False)
    return forecasts


def evaluate_models(
    history: DataFrame,
    cutoffs: DatetimeIndex,
    horizon_weeks: int,
    protection_days: Series,
    run_arima: bool = False,
) -> tuple[BaseForecastModel, DataFrame, dict[str, DataFrame]]:
    """Evaluate every candidate and return the fitted winner with its backtest.

    Arguments:
        history: shared historical demand table.
        cutoffs: shared weekly forecast origins.
        horizon_weeks: weeks forecast at every origin.
        protection_days: order-cycle length indexed by product and distribution centre.
        run_arima: refit AutoARIMA and let it compete. Without it AutoARIMA is neither refit nor
            eligible, because selecting a model means forecasting the next cycle with it.

    Returns:
        Selected model, its row-level forecasts, and every current backtest.

    Raises:
        ValueError: if an order cycle exceeds the backtest horizon.
    """
    if protection_days.max() > horizon_weeks * Cfg.DAYS:
        raise ValueError(
            f"{int(protection_days.max())}-day protection period exceeds the "
            f"{horizon_weeks * Cfg.DAYS}-day backtest horizon"
        )

    models: dict[str, BaseForecastModel] = {
        "seasonal_naive": SeasonalNaiveModel(),
        "lightgbm": LightGBMModel(),
    }
    if run_arima:
        models["auto_arima"] = AutoARIMAModel()
    forecasts_by_model = {
        model_name: evaluate_model(model_name, model, history, cutoffs, horizon_weeks)
        for model_name, model in models.items()
    }
    forecasts = concat(
        [
            model_forecasts.assign(model=model_name)
            for model_name, model_forecasts in forecasts_by_model.items()
        ],
        ignore_index=True,
    )
    selection_forecasts = forecasts.merge(
        protection_days.rename("protection_days").reset_index(),
        on=Cfg.series_grain(),
        how="inner",
        validate="many_to_one",
    )
    days_after_origin = selection_forecasts[Cfg.DATE].sub(selection_forecasts["origin"]).dt.days
    protection_rows = selection_forecasts.loc[days_after_origin.lt(selection_forecasts["protection_days"])]
    periods = protection_rows.groupby(
        ["model", "origin", Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER], as_index=False
    ).agg({
        Cfg.DATE: "min",
        Cfg.SALES_UNITS: "sum",
        "q50": "sum",
    })
    scores = pool_metrics(periods, ["model"])[["model", "wape", "bias"]]
    winners = scores.loc[scores["wape"].eq(scores["wape"].min()), "model"]
    best_model_name = "seasonal_naive" if winners.eq("seasonal_naive").any() else str(winners.iloc[0])
    print("\nDaily forecast accuracy for this run, pooled over every scored row")
    print(pool_metrics(forecasts, ["model"]).sort_values("wape", ignore_index=True).to_string(index=False))
    # The order only has to cover the protection period, so that is the window selection scores.
    print("\nSelection score, order-cycle WAPE over each position's protection period")
    print(scores.sort_values("wape", ignore_index=True).to_string(index=False))
    if not run_arima:
        # Selecting a model means forecasting the next cycle with it, which needs a fitted object.
        print("AutoARIMA skipped; pass --run_arima to evaluate it in this run")
    print(f"Selected model: {best_model_name}, lowest order-cycle WAPE, ties go to seasonal naive")
    return models[best_model_name], forecasts_by_model[best_model_name], forecasts_by_model


def print_order_summary(recommendation: DataFrame, order_path: Path) -> None:
    """Print the recommended order the way a planner reads it, then say where every line is.

    Arguments:
        recommendation: validated order rows returned by 'build_order_recommendation'.
        order_path: file holding the full order.
    """
    needs_stock = recommendation.loc[recommendation["recommended_order_units"].gt(0)]
    service_level = recommendation["implied_service_level"]
    order_columns = [
        Cfg.PRODUCT_ID,
        Cfg.DISTRIBUTION_CENTER,
        "recommended_order_units",
        "implied_service_level",
    ]

    print("\nRecommended order for the next cycle")
    print(
        f"{len(needs_stock)} of {len(recommendation)} positions need stock, "
        f"{recommendation['recommended_order_units'].sum():,} units in total"
    )
    print(f"Implied service level: {service_level.mean():.1%} average, {service_level.min():.1%} worst")
    # Retail value, not cost: the input schema contains prices but no costs.
    print(
        f"Against the 28-day moving-average policy: "
        f"{recommendation['incremental_order_units'].sum():+,} units and "
        f"{recommendation['incremental_working_capital_proxy'].sum():+,.0f} in retail value"
    )
    print("\nTen largest lines")
    print(needs_stock.nlargest(10, "recommended_order_units")[order_columns].to_string(index=False))
    print(f"\nEvery line is in {order_path}")


def main(run_arima: bool = False) -> None:
    """Compare enabled forecast models over one shared origin grid.

    The 18 weekly origins end one whole four-week
    horizon before the last observed day, so every model scores the same complete forecast events.

    Prints the portfolio scope, the model scorecard and the selected model, the recommended order,
    and the drift signals, so the console alone tells a planner what to buy and how much to trust it.

    Arguments:
        run_arima: whether to include the expensive row-level AutoARIMA backtest
    """
    horizon_weeks: int = 4
    daily_inventory: DataFrame = build_daily_inventory(DailyStoreInventory.load(), StoreCatalog.load())
    daily_sales_history: DataFrame = build_daily_sales_table(
        DailySales.load(), ProductCatalog.load(), daily_inventory
    )
    planning_positions: DataFrame = build_planning_positions(daily_sales_history, daily_inventory)

    last_sales_date = daily_sales_history[Cfg.DATE].max()
    snapshot_date = planning_positions[Cfg.DATE].max()
    print(
        f"{len(daily_sales_history[Cfg.series_grain()].drop_duplicates())} series, "
        f"{daily_sales_history[Cfg.PRODUCT_ID].nunique()} products across "
        f"{daily_sales_history[Cfg.DISTRIBUTION_CENTER].nunique()} distribution centres, "
        f"sales {daily_sales_history[Cfg.DATE].min().date()} to {last_sales_date.date()}"
    )
    print(
        f"Inventory snapshot {snapshot_date.date()}, "
        f"{(last_sales_date - snapshot_date).days} days behind the last sales day"
    )

    cutoffs: DatetimeIndex = date_range(
        end=last_sales_date
        - timedelta(days=horizon_weeks * Cfg.DAYS - 1),  # final holdout day is the last observed day
        periods=18,
        freq="7D",
    )

    output_dir: Path = Cfg.DATA_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    protection_days = planning_positions.set_index(Cfg.series_grain())["delivery_days"] + Cfg.DAYS
    best_model, best_backtest, backtests = evaluate_models(
        daily_sales_history, cutoffs, horizon_weeks, protection_days, run_arima
    )

    # The backtest leaves the winner fit on its final fold, which ends one horizon before the snapshot,
    # so the forward order forecast would have no recent history to stand on. Refit through the snapshot
    # and no further: a planner ordering on that date has not seen the sales that came after it.
    best_model.fit(daily_sales_history.loc[daily_sales_history[Cfg.DATE].le(snapshot_date)])

    order_recommendation = build_order_recommendation(
        best_model, best_backtest, daily_sales_history, planning_positions, protection_days
    )
    order_path = output_dir / "orders_next_cycle.csv"
    order_recommendation.to_csv(order_path, index=False)
    print_order_summary(order_recommendation, order_path)
    run_monitoring(backtests, cutoffs, output_dir)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--run_arima",
        action="store_true",
        dest="run_arima",
        help="include AutoARIMA by fitting it at every rolling origin",
    )
    args = parser.parse_args()
    main(run_arima=args.run_arima)
