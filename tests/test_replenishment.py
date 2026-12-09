# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for pure replenishment policy calculations."""

from math import ceil

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas import DataFrame, MultiIndex, Series, Timedelta, Timestamp
from pandas.testing import assert_series_equal

from src.config import Cfg
from src.replenishment import historical_protection_demand, order_and_service_level


@given(
    policy=st.tuples(
        st.integers(min_value=0, max_value=1_600),
        st.integers(min_value=-8_000, max_value=80_000),
        st.integers(min_value=1, max_value=28),
        st.integers(min_value=0, max_value=28),
        st.integers(min_value=1, max_value=500),
        st.lists(st.integers(min_value=0, max_value=20_000), min_size=1, max_size=8),
    )
)
def test_order_policy_and_empirical_service_level(
    policy: tuple[int, int, int, int, int, list[int]],
) -> None:
    daily_demand = policy[0] / 4
    position_index = MultiIndex.from_tuples([("A", "DC1")], names=Cfg.series_grain())
    positions = DataFrame(
        {
            Cfg.STOCK_UNITS: [policy[1] / 4],
            "buffer_days": [policy[3]],
            "minimum_order": [policy[4]],
        },
        index=position_index,
    )
    protection_days = Series([policy[2] + Cfg.DAYS], index=position_index)
    expected_demand = daily_demand * protection_days
    period_index = MultiIndex.from_tuples(
        [("A", "DC1", Timestamp("2026-01-01") + Timedelta(day, unit="D")) for day in range(len(policy[5]))],
        names=[*Cfg.series_grain(), "origin"],
    )
    period_demand = Series(policy[5], index=period_index, dtype=float)

    order_units, service_level = order_and_service_level(
        expected_demand,
        positions,
        protection_days,
        period_demand,
    )

    # Service level is scored against the order-up-to target, not against on-hand plus the order:
    # a large on-hand position covers every historical period and hides what the policy chose.
    order_up_to_target = daily_demand * (policy[2] + Cfg.DAYS + policy[3])
    units_needed = order_up_to_target - policy[1] / 4
    expected_order = 0 if units_needed <= 0 else ceil(max(units_needed, policy[4]))
    expected_service_level = sum(total <= order_up_to_target for total in policy[5]) / len(policy[5])
    assert order_units.iloc[0] == expected_order
    assert service_level.iloc[0] == pytest.approx(expected_service_level)


def test_historical_demand_uses_each_series_protection_period_and_snapshot(
    snapshot_date: Timestamp,
) -> None:
    old_a_origin = snapshot_date - Timedelta(1, unit="D")
    old_b_origin = snapshot_date - Timedelta(3, unit="D")
    periods = (
        ("A", old_a_origin, [3.0, 4.0, 900.0]),
        ("A", snapshot_date, [100.0, 100.0]),
        ("B", old_b_origin, [1.0, 2.0, 3.0, 4.0, 900.0]),
        ("B", snapshot_date - Timedelta(2, unit="D"), [100.0] * 4),
    )
    backtests = DataFrame([
        {
            Cfg.DATE: origin + Timedelta(day, unit="D"),
            Cfg.PRODUCT_ID: product_id,
            Cfg.DISTRIBUTION_CENTER: "DC1",
            "origin": origin,
            Cfg.SALES_UNITS: demand,
        }
        for product_id, origin, demands in periods
        for day, demand in enumerate(demands)
    ]).sample(frac=1, random_state=0)
    position_index = MultiIndex.from_tuples(
        [("B", "DC1"), ("A", "DC1")],
        names=Cfg.series_grain(),
    )
    protection_days = Series([4, 2], index=position_index)

    result = historical_protection_demand(backtests, protection_days, snapshot_date)

    expected = Series(
        [7.0, 10.0],
        index=MultiIndex.from_tuples(
            [("A", "DC1", old_a_origin), ("B", "DC1", old_b_origin)],
            names=[*Cfg.series_grain(), "origin"],
        ),
        name=Cfg.SALES_UNITS,
    )
    assert_series_equal(result, expected)
