# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for the sales-led daily history table contract."""

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas import DataFrame, StringDtype, Timestamp, concat
from pandas.api.types import is_datetime64_any_dtype, is_float_dtype
from pandas.errors import MergeError
from pandas.testing import assert_frame_equal, assert_series_equal
from pandera.errors import SchemaErrors
from pandera.typing import DataFrame as PanderaDataFrame

from src import ingest
from src.config import (
    Cfg,
    DailyHistoryTable,
    DailySales,
    DailyStoreInventory,
    ProductCatalog,
    StoreCatalog,
)


def test_build_daily_history_is_sales_led_and_aggregates_stores_into_one_distribution_center(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    result = ingest.build_daily_sales_table(
        sell_out, product_catalog, ingest.build_daily_inventory(store_inventory, store_catalog)
    )

    assert len(result) == len(sell_out)
    assert not result.duplicated(Cfg.sales_grain()).any()
    assert result["stock_units"].tolist() == pytest.approx([25.0, 15.0])
    assert result[Cfg.SALES_UNITS].tolist() == pytest.approx([10.0, 12.0])
    assert result["unit_price"].tolist() == pytest.approx([3.0, 2.5])
    assert result["is_promotion"].tolist() == [0, 1]
    assert result[list(Cfg.CATALOG_COLUMNS)].notna().all(axis=None)
    assert not {"item_id", "store_id", "store_name", "cumulative_demand_share"} & set(result.columns)
    assert "B" not in result[Cfg.PRODUCT_ID].array


@given(quarter_units=st.lists(st.integers(min_value=-4_000_000, max_value=4_000_000), min_size=1, max_size=8))
def test_build_daily_inventory_sums_all_positions_at_product_id_distribution_center_grain(
    quarter_units: list[int], store_catalog: PanderaDataFrame[StoreCatalog]
) -> None:
    inventory = DailyStoreInventory.validate(
        DataFrame([
            {
                Cfg.DATE: Timestamp("2026-04-01"),
                "item_id": f"P{offset}",
                Cfg.PRODUCT_ID: "A",
                "store_id": f"S{offset % 2 + 1}",
                "store_name": None,
                "stock_units": quantity / 4,
            }
            for offset, quantity in enumerate(quarter_units)
        ]),
        lazy=True,
    )

    result = ingest.build_daily_inventory(inventory, store_catalog)

    assert result.to_dict("records") == [
        {
            Cfg.DATE: Timestamp("2026-04-01"),
            Cfg.PRODUCT_ID: "A",
            Cfg.DISTRIBUTION_CENTER: "DC1",
            Cfg.STOCK_UNITS: sum(quarter_units) / 4,
        }
    ]


def test_build_daily_history_handles_recoverable_duplicate_catalog_rows(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    empty_inventory: DataFrame,
) -> None:
    duplicate = product_catalog.iloc[[0]].assign(item_id="DUPLICATE")
    duplicate_catalog = ProductCatalog.validate(
        concat([product_catalog, duplicate], ignore_index=True), lazy=True
    )

    result = ingest.build_daily_sales_table(sell_out, duplicate_catalog, empty_inventory)
    expected = ingest.build_daily_sales_table(sell_out, product_catalog, empty_inventory)

    assert_frame_equal(result, expected)


def test_build_daily_history_rejects_unmatched_product_id(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    empty_inventory: DataFrame,
) -> None:
    unmatched_sales = sell_out.copy()
    unmatched_sales.loc[0, Cfg.PRODUCT_ID] = "UNKNOWN"

    with pytest.raises(SchemaErrors):
        ingest.build_daily_sales_table(unmatched_sales, product_catalog, empty_inventory)


def test_build_daily_history_rejects_conflicting_catalog_values(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    empty_inventory: DataFrame,
) -> None:
    conflicting_item = product_catalog.iloc[[0]].copy()
    conflicting_item["total_units"] += 1
    conflicting_catalog = ProductCatalog.validate(
        concat([product_catalog, conflicting_item], ignore_index=True), lazy=True
    )

    with pytest.raises(MergeError):
        ingest.build_daily_sales_table(sell_out, conflicting_catalog, empty_inventory)


def test_build_daily_history_keeps_sales_without_inventory_as_null(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    other_distribution_center_only = DailyStoreInventory.validate(
        DataFrame([
            {
                Cfg.DATE: Timestamp("2026-04-01"),
                "item_id": "P1",
                Cfg.PRODUCT_ID: "A",
                "store_id": "S3",
                "store_name": "Store Three",
                "stock_units": 999.0,
            }
        ]),
        lazy=True,
    )
    expanded_catalog = StoreCatalog.validate(
        concat(
            [
                store_catalog,
                DataFrame([{"store_id": "S3", "store_name": "Store Three", Cfg.DISTRIBUTION_CENTER: "DC2"}]),
            ],
            ignore_index=True,
        ),
        lazy=True,
    )

    result = ingest.build_daily_sales_table(
        sell_out,
        product_catalog,
        ingest.build_daily_inventory(other_distribution_center_only, expanded_catalog),
    )

    assert result["stock_units"].isna().all()
    assert set(result[Cfg.DISTRIBUTION_CENTER]) == {"DC1"}


def test_build_daily_history_adds_causal_sales_context(history: Callable[..., DataFrame]) -> None:
    rows = [
        ("2026-01-01", "A", "DC1", 3.0),
        ("2026-01-02", "A", "DC1", 0.0),
        ("2026-01-03", "A", "DC1", 0.0),
        ("2026-01-05", "A", "DC1", 0.0),
        ("2026-01-06", "A", "DC1", 0.0),
        ("2026-01-07", "A", "DC1", 0.0),
        ("2026-01-08", "A", "DC1", 7.0),
        ("2026-01-09", "A", "DC1", 0.0),
    ]
    result = history(rows)

    assert result["base_log_sales_change_over_week"].isna().tolist() == [True] * 6 + [False, False]
    assert result["base_log_sales_change_over_week"].iloc[6] == pytest.approx(0.6931471805599453)
    assert result["base_log_sales_change_over_week"].iloc[Cfg.DAYS] == pytest.approx(0.0)
    assert result["prior_weekly_change_count"].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
    assert result["consecutive_zero_history_days"].tolist() == [0, 1, 2, 1, 2, 3, 0, 1]


def test_build_daily_history_rejects_unmapped_stores(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    inventory = store_inventory.iloc[[0]].copy()
    inventory.loc[:, "store_id"] = "UNKNOWN"

    with pytest.raises(ValueError, match=r"distribution_center mapping|unmapped store"):
        ingest.build_daily_inventory(inventory, store_catalog)


def test_build_daily_inventory_rejects_conflicting_store_mappings(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    conflicting_catalog = store_catalog.copy()
    conflicting_catalog.loc[len(conflicting_catalog)] = {
        "store_id": "S1",
        "store_name": "Store One",
        Cfg.DISTRIBUTION_CENTER: "DC2",
    }

    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(store_inventory, conflicting_catalog)


@pytest.mark.parametrize("column", [Cfg.DATE, "item_id", Cfg.PRODUCT_ID, "store_id", "stock_units"])
def test_build_daily_history_rejects_null_required_inventory_fields(
    column: str,
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    inventory = store_inventory.iloc[[0]].astype(object)
    inventory.loc[inventory.index[0], column] = None

    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(inventory, store_catalog)


def test_build_daily_history_rejects_missing_inventory_columns(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(store_inventory.drop(columns=["stock_units"]), store_catalog)


def test_build_daily_history_rejects_extra_inventory_columns(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(store_inventory.assign(unexpected="value"), store_catalog)


def test_build_daily_history_rejects_noncoercible_inventory_values(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(store_inventory.assign(stock_units="not-a-number"), store_catalog)


def test_build_daily_history_rejects_null_catalog_distribution_center(
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    catalog = store_catalog.astype(object)
    catalog.loc[0, Cfg.DISTRIBUTION_CENTER] = None

    with pytest.raises(SchemaErrors):
        ingest.build_daily_inventory(store_inventory, catalog)


def test_build_daily_history_rejects_duplicate_sales_grain(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    empty_inventory: DataFrame,
) -> None:
    duplicated = concat([sell_out, sell_out.iloc[[0]]], ignore_index=True)

    with pytest.raises(SchemaErrors):
        ingest.build_daily_sales_table(duplicated, product_catalog, empty_inventory)


def test_build_daily_history_coerces_quantity_and_declared_key_dtypes(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    inventory = store_inventory.iloc[:2].assign(stock_units=["10", "5"])

    result = ingest.build_daily_sales_table(
        sell_out, product_catalog, ingest.build_daily_inventory(inventory, store_catalog)
    )

    assert result.iloc[0]["stock_units"] == pytest.approx(15.0)
    assert is_float_dtype(result["stock_units"])
    assert is_datetime64_any_dtype(result[Cfg.DATE])
    assert isinstance(result[Cfg.PRODUCT_ID].dtype, StringDtype)
    assert isinstance(result[Cfg.DISTRIBUTION_CENTER].dtype, StringDtype)


def test_build_daily_history_does_not_mutate_inputs(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    store_inventory: PanderaDataFrame[DailyStoreInventory],
    store_catalog: PanderaDataFrame[StoreCatalog],
) -> None:
    sales_before = sell_out.copy(deep=True)
    catalog_before = product_catalog.copy(deep=True)
    inventory_before = store_inventory.copy(deep=True)
    stores_before = store_catalog.copy(deep=True)

    ingest.build_daily_sales_table(
        sell_out, product_catalog, ingest.build_daily_inventory(store_inventory, store_catalog)
    )

    assert_frame_equal(sell_out, sales_before)
    assert_frame_equal(product_catalog, catalog_before)
    assert_frame_equal(store_inventory, inventory_before)
    assert_frame_equal(store_catalog, stores_before)


def test_build_daily_history_matches_declared_output_schema(
    sell_out: PanderaDataFrame[DailySales],
    product_catalog: PanderaDataFrame[ProductCatalog],
    empty_inventory: DataFrame,
) -> None:
    result = ingest.build_daily_sales_table(sell_out, product_catalog, empty_inventory)

    DailyHistoryTable.validate(result, lazy=True)
    assert set(result.columns) == set(DailyHistoryTable.to_schema().columns)


def test_build_daily_history_synthetic_csv_contract(
    synthetic_history: PanderaDataFrame[DailyHistoryTable],
    product_catalog: PanderaDataFrame[ProductCatalog],
) -> None:
    assert len(synthetic_history) == 336
    assert synthetic_history[Cfg.DATE].min() == Timestamp("2022-01-01")
    assert synthetic_history[Cfg.DATE].max() == Timestamp("2022-03-25")
    assert not synthetic_history.duplicated(Cfg.sales_grain()).any()
    assert synthetic_history["stock_units"].notna().sum() == 7
    assert synthetic_history["stock_units"].isna().sum() == 329
    assert synthetic_history["base_log_sales_change_over_week"].notna().sum() == 308
    assert synthetic_history["base_log_sales_change_over_week"].isna().sum() == 28
    assert synthetic_history["consecutive_zero_history_days"].gt(0).sum() == 107
    assert synthetic_history["consecutive_zero_history_days"].max() == 42

    catalog_columns = list(Cfg.CATALOG_COLUMNS)
    catalog_by_product_id = product_catalog.drop_duplicates(Cfg.PRODUCT_ID).set_index(Cfg.PRODUCT_ID)
    actual = synthetic_history.sort_values(Cfg.sales_grain()).reset_index(drop=True)
    expected_attributes = DataFrame({
        column: actual[Cfg.PRODUCT_ID].map(catalog_by_product_id[column]) for column in catalog_columns
    })
    assert_frame_equal(actual[catalog_columns], expected_attributes, check_dtype=False)


def test_synthetic_history_exposes_three_series_ending_in_long_zero_runs(
    synthetic_history: PanderaDataFrame[DailyHistoryTable],
) -> None:
    """Three synthetic series end with at least 30 zero-sales days and require a trust warning."""
    terminal_rows = (
        synthetic_history
        .sort_values(Cfg.sales_grain())
        .groupby([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER], sort=False)
        .tail(1)
    )
    untrusted = terminal_rows.loc[terminal_rows["consecutive_zero_history_days"].ge(30)]

    assert len(untrusted) == 3
    assert untrusted[Cfg.SALES_UNITS].eq(0).all()
    assert sorted(untrusted["consecutive_zero_history_days"].tolist()) == [30, 35, 42]


def test_synthetic_history_preserves_fractional_quantities(
    synthetic_sales: PanderaDataFrame[DailySales],
    synthetic_history: PanderaDataFrame[DailyHistoryTable],
) -> None:
    """Fractional sales must survive CSV parsing and the history join without rounding."""
    expected = synthetic_sales.sort_values(Cfg.sales_grain())[Cfg.SALES_UNITS].reset_index(drop=True)
    actual = synthetic_history.sort_values(Cfg.sales_grain())[Cfg.SALES_UNITS].reset_index(drop=True)
    fractional_quantities = actual.mod(1).ne(0)

    assert_series_equal(actual, expected, check_exact=True)
    assert int(fractional_quantities.sum()) == 229
    assert fractional_quantities.mean() == pytest.approx(229 / 336)
