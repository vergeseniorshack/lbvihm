# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Recommend the next replenishment order for each planning position."""

from math import ceil

from pandas import DataFrame, MultiIndex, Series, Timestamp, to_timedelta

from src.base_forecast_model import BaseForecastModel
from src.config import Cfg, OrderRecommendation


def historical_protection_demand(
    model_backtests: DataFrame, protection_days: Series, snapshot_date: Timestamp
) -> Series:
    """Aggregate actual demand over fully observed historical protection periods.

    Each period starts at a backtest origin and lasts for the position's lead time plus review
    period. Periods ending after the inventory snapshot are excluded.

    Arguments:
        model_backtests: rolling backtest rows with origin, forecast date, and actual demand
        protection_days: protection-period length indexed by product and DISTRIBUTION_CENTER
        snapshot_date: latest date whose actual demand is available to the planner

    Returns:
        Cumulative actual demand indexed by product, DISTRIBUTION_CENTER, and backtest origin
    """
    backtest_series = MultiIndex.from_frame(model_backtests[Cfg.series_grain()])
    backtest_protection = Series(
        protection_days.reindex(backtest_series).to_numpy(), index=model_backtests.index
    )
    days_after_origin = model_backtests[Cfg.DATE].sub(model_backtests["origin"]).dt.days
    last_protected_day = model_backtests["origin"] + to_timedelta(backtest_protection - 1, unit="D")
    within_protection = Series(
        days_after_origin.to_numpy() < backtest_protection.to_numpy(), index=model_backtests.index
    )
    observed_by_snapshot = last_protected_day.le(snapshot_date)
    return (
        model_backtests
        .loc[within_protection & observed_by_snapshot]
        .groupby([*Cfg.series_grain(), "origin"])[Cfg.SALES_UNITS]
        .sum()
    )


def order_and_service_level(
    expected_demand: Series, positions: DataFrame, protection_days: Series, period_demand: Series
) -> tuple[Series, Series]:
    """Calculate policy orders and their empirical cycle service levels.

    The target covers expected protection-period demand plus configured safety-stock days.
    Non-positive orders become zero. Positive orders meet the minimum quantity and are rounded up.
    Service level is the share of historical protection periods the target would have covered.

    Service is historical coverage of the policy target, not a stock-flow simulation.

    Arguments:
        expected_demand: protection-period demand indexed by product and DISTRIBUTION_CENTER
        positions: current inventory and replenishment policy indexed by product and DISTRIBUTION_CENTER
        protection_days: protection-period length indexed by product and DISTRIBUTION_CENTER
        period_demand: historical period demand indexed by product, DISTRIBUTION_CENTER, and origin

    Returns:
        Order units and empirical cycle service level, each indexed by product and DISTRIBUTION_CENTER
    """
    safety_stock = expected_demand / protection_days * positions["buffer_days"]
    units_needed = expected_demand + safety_stock - positions[Cfg.STOCK_UNITS]
    at_least_minimum_order = units_needed.mask(
        units_needed.lt(positions["minimum_order"]), positions["minimum_order"]
    )
    order_units = at_least_minimum_order.mask(units_needed.le(0), 0.0).apply(ceil)
    period_positions = MultiIndex.from_arrays([
        period_demand.index.get_level_values(Cfg.PRODUCT_ID),
        period_demand.index.get_level_values(Cfg.DISTRIBUTION_CENTER),
    ])
    order_up_to_target = (expected_demand + safety_stock).reindex(period_positions)
    covered = Series(period_demand.to_numpy() <= order_up_to_target.to_numpy(), index=period_demand.index)
    service_level = covered.groupby(level=Cfg.series_grain()).mean()
    return order_units, service_level


def build_order_recommendation(
    best_model: BaseForecastModel,
    model_backtests: DataFrame,
    daily_sales_history: DataFrame,
    planning_positions: DataFrame,
    protection_days: Series,
) -> DataFrame:
    """Build selected-forecast and moving-average replenishment recommendations.

    The fitted selected model is predicted once. Its demand and a trailing 28-day average baseline
    pass through the same inventory, safety-stock, minimum-quantity, and rounding policy.
    Service level is the share
    of historical protection periods covered by the policy target. Sell-out is used as demand,
    so historical stockouts can overstate service. Final schema validation rejects missing, invalid,
    or duplicate recommendations.

    Arguments:
        best_model: fitted selected model used for the single forward prediction
        model_backtests: selected model's rolling backtest rows with actual demand
        daily_sales_history: validated daily demand used by the moving-average baseline
        planning_positions: current inventory, policy, and retail price by product and DISTRIBUTION_CENTER
        protection_days: order-cycle length indexed by product and DISTRIBUTION_CENTER

    Returns:
        Validated orders, service levels, signed unit delta, and signed retail-value working-capital
        proxy by product and DISTRIBUTION_CENTER
    """
    positions = planning_positions.set_index([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER])
    protection_days = protection_days.reindex(positions.index)
    snapshot_date = positions[Cfg.DATE].max()
    future = positions.loc[positions.index.repeat(protection_days), [Cfg.UNIT_PRICE]].reset_index()
    future[Cfg.DATE] = snapshot_date + to_timedelta(
        future.groupby(Cfg.series_grain()).cumcount() + 1, unit="D"
    )
    future[Cfg.IS_PROMOTION] = 0  # no planned promotion exists anywhere in the inputs
    period_demand = historical_protection_demand(model_backtests, protection_days, snapshot_date)

    recommendation = DataFrame(index=positions.index)
    recommendation["recommended_order_units"], recommendation["implied_service_level"] = (
        order_and_service_level(
            best_model.predict(future).groupby(Cfg.series_grain())["q50"].sum(),
            positions,
            protection_days,
            period_demand,
        )
    )
    baseline_demand = (
        daily_sales_history
        .loc[daily_sales_history[Cfg.DATE].between(snapshot_date - to_timedelta(27, unit="D"), snapshot_date)]
        .groupby(Cfg.series_grain())[Cfg.SALES_UNITS]
        .mean()
        .reindex(positions.index)  # restrict to planning_positions, drop sales-only SKUs with no policy
        * protection_days
    )
    recommendation["baseline_order_units"], recommendation["baseline_implied_service_level"] = (
        order_and_service_level(baseline_demand, positions, protection_days, period_demand)
    )
    recommendation["service_level_delta_vs_baseline"] = (
        recommendation["implied_service_level"] - recommendation["baseline_implied_service_level"]
    )
    recommendation["incremental_order_units"] = (
        recommendation["recommended_order_units"] - recommendation["baseline_order_units"]
    )
    recommendation["incremental_working_capital_proxy"] = (
        recommendation["incremental_order_units"] * positions[Cfg.UNIT_PRICE]
    )
    return OrderRecommendation.validate(recommendation.reset_index(), lazy=True)
