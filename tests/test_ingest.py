# free signals: https://194-242-56-10.sslip.io/m/gh
"""Tests for CSV ingestion and daily sales preparation."""

from pathlib import Path

import pytest
import typing_extensions
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy
from pandas import NA, DataFrame, Series, Timestamp, concat, read_csv
from pandas.testing import assert_frame_equal
from pandera.errors import SchemaErrors
from pandera.typing import DataFrame as SchemaDataFrame

from src import ingest
from src.config import Cfg, DailySales, DailyStoreInventory, ProductCatalog, StoreCatalog


def test_daily_item_sell_out_pricing_parses_csv_values_and_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "daily_item_sales.csv"
    csv_path.write_text(
        "date,sales_units,product_id,distribution_center,unit_price,is_promotion\n"
        "2026-04-01,10.5,00123,01,2.5,1\n"
        "2026-04-02,11.0,00456,02,3.0,0\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(DailySales, "_source_path", csv_path)
    result = DailySales.load()

    expected = DataFrame({
        Cfg.DATE: Series(["2026-04-01", "2026-04-02"], dtype="datetime64[ns]"),
        Cfg.SALES_UNITS: Series([10.5, 11.0], dtype="float64"),
        Cfg.PRODUCT_ID: Series(["00123", "00456"], dtype="string"),
        Cfg.DISTRIBUTION_CENTER: Series(["01", "02"], dtype="string"),
        "unit_price": Series([2.5, 3.0], dtype="float64"),
        "is_promotion": Series([1, 0], dtype="int64"),
    })
    assert_frame_equal(result, expected, check_exact=True)


def test_daily_store_inventory_parses_csv_values_and_types(tmp_path: Path) -> None:
    csv_path = tmp_path / "daily_store_stock_levels.csv"
    csv_path.write_text(
        "date,item_id,product_id,store_id,store_name,stock_units\n"
        "2026-04-02,0001,00123,0007,Store A,-3.0\n"
        "2026-04-03,0002,00456,0008,,12.0\n",
        encoding="utf-8",
    )

    result = DailyStoreInventory.validate(read_csv(csv_path, dtype="string"), lazy=True)

    expected = DataFrame({
        Cfg.DATE: Series(["2026-04-02", "2026-04-03"], dtype="datetime64[ns]"),
        "item_id": Series(["0001", "0002"], dtype="string"),
        Cfg.PRODUCT_ID: Series(["00123", "00456"], dtype="string"),
        "store_id": Series(["0007", "0008"], dtype="string"),
        "store_name": Series(["Store A", NA], dtype="object"),
        "stock_units": Series([-3.0, 12.0], dtype="float64"),
    })
    assert_frame_equal(result, expected, check_exact=True)


def test_daily_store_inventory_rejects_non_numeric_stock_units(tmp_path: Path) -> None:
    csv_path = tmp_path / "daily_store_stock_levels.csv"
    csv_path.write_text(
        "date,item_id,product_id,store_id,store_name,stock_units\n2026-04-02,0001,00123,0007,Store A,abc\n",
        encoding="utf-8",
    )

    with pytest.raises(SchemaErrors) as exc_info:
        DailyStoreInventory.validate(read_csv(csv_path, dtype="string"), lazy=True)

    failure_cases = typing_extensions.cast(DataFrame, vars(exc_info.value)["failure_cases"])
    assert "stock_units" in set(failure_cases["column"])
    assert "abc" in set(failure_cases["failure_case"].astype(str))


@given(
    inventory=typing_extensions.cast(
        SearchStrategy[DataFrame], DailyStoreInventory.to_schema().strategy(size=1)
    )
)
def test_daily_store_inventory_rejects_duplicate_exact_grain(inventory: DataFrame) -> None:
    DailyStoreInventory.validate(concat([inventory, inventory], ignore_index=True), lazy=True)


@pytest.mark.parametrize("column", [Cfg.SALES_UNITS, "unit_price"])
def test_daily_item_sell_out_pricing_rejects_non_numeric_value(column: str, tmp_path: Path) -> None:
    values = {Cfg.SALES_UNITS: "10.5", "unit_price": "2.5"}
    values[column] = "abc"
    csv_path = tmp_path / "daily_item_sales.csv"
    csv_path.write_text(
        "date,sales_units,product_id,distribution_center,unit_price,is_promotion\n"
        f"2026-04-01,{values[Cfg.SALES_UNITS]},00123,01,{values['unit_price']},1\n",
        encoding="utf-8",
    )

    with pytest.raises(SchemaErrors) as exc_info:
        DailySales.validate(read_csv(csv_path, dtype="string"), lazy=True)

    failure_cases = typing_extensions.cast(DataFrame, vars(exc_info.value)["failure_cases"])
    assert column in set(failure_cases["column"])
    assert "abc" in set(failure_cases["failure_case"].astype(str))


@given(is_promotion=st.one_of(st.integers(max_value=-1), st.integers(min_value=2)))
def test_daily_item_sell_out_pricing_rejects_non_binary_is_promotion(is_promotion: int) -> None:
    sales = DataFrame([
        {
            Cfg.DATE: "2026-04-01",
            Cfg.SALES_UNITS: 10.5,
            Cfg.PRODUCT_ID: "00123",
            Cfg.DISTRIBUTION_CENTER: "01",
            "unit_price": 2.5,
            "is_promotion": is_promotion,
        }
    ])

    with pytest.raises(SchemaErrors):
        DailySales.validate(sales, lazy=True)


@given(
    invalid_value=st.one_of(
        st.tuples(st.just(Cfg.SALES_UNITS), st.integers(min_value=-1_000_000, max_value=-1)),
        st.tuples(st.just("unit_price"), st.integers(min_value=-1_000_000, max_value=0)),
    )
)
def test_daily_item_sell_out_pricing_rejects_invalid_value_boundaries(invalid_value: tuple[str, int]) -> None:
    column, value = invalid_value
    sales = DataFrame([
        {
            Cfg.DATE: "2026-04-01",
            Cfg.SALES_UNITS: 10.5,
            Cfg.PRODUCT_ID: "00123",
            Cfg.DISTRIBUTION_CENTER: "01",
            "unit_price": 2.5,
            "is_promotion": 0,
        }
    ])
    sales.loc[0, column] = value

    with pytest.raises(SchemaErrors):
        DailySales.validate(sales, lazy=True)


def test_store_catalog_parses_csv_values_and_types(tmp_path: Path) -> None:
    csv_path = tmp_path / "store_to_distribution_center.csv"
    csv_path.write_text(
        "store_id,store_name,distribution_center\n0007,Store A,01\n0008,,02\n", encoding="utf-8"
    )

    result = StoreCatalog.validate(read_csv(csv_path, dtype="string"), lazy=True)

    expected = DataFrame({
        "store_id": Series(["0007", "0008"], dtype="string"),
        "store_name": Series(["Store A", NA], dtype="object"),
        Cfg.DISTRIBUTION_CENTER: Series(["01", "02"], dtype="string"),
    })
    assert_frame_equal(result, expected, check_exact=True)


@pytest.mark.parametrize("duplicate_kind", ["exact", "conflicting_distribution_center"])
@given(catalog=typing_extensions.cast(SearchStrategy[DataFrame], StoreCatalog.to_schema().strategy(size=3)))
def test_store_catalog_rejects_every_duplicate_store_number(duplicate_kind: str, catalog: DataFrame) -> None:
    """Store numbers are unique whether a repeated row is exact or changes its distribution center."""
    catalog = catalog.assign(**{Cfg.STORE_ID: [f"STORE-{index}" for index in range(len(catalog))]})
    duplicate = catalog.iloc[[0]].copy()
    store_id = str(duplicate[Cfg.STORE_ID].iloc[0])
    if duplicate_kind == "conflicting_distribution_center":
        duplicate.loc[:, Cfg.DISTRIBUTION_CENTER] = f"{duplicate[Cfg.DISTRIBUTION_CENTER].iloc[0]}-OTHER"
    invalid_catalog = concat([catalog, duplicate], ignore_index=True)

    try:
        StoreCatalog.validate(invalid_catalog, lazy=True)
    except SchemaErrors as error:
        failure_cases = typing_extensions.cast(DataFrame, vars(error)["failure_cases"])
        actual_named_values = set(failure_cases["failure_case"].astype(str))
        assert store_id in actual_named_values, (
            f"expected duplicate store {store_id!r} in schema failures, but "
            f"actual named values were {sorted(actual_named_values)}"
        )
    else:
        pytest.fail(
            f"expected duplicate store {store_id!r} ({duplicate_kind}) to be rejected, but "
            "actual validation accepted it"
        )


def test_product_catalog_parses_csv_values_and_types(tmp_path: Path) -> None:
    csv_path = tmp_path / "products.csv"
    csv_path.write_text(
        "item_id,product_id,total_units,mean_daily_units,median_daily_units,std_daily_units,"
        "center_count,history_days,demand_cv,mean_stock,peak_stock,minimum_stock,"
        "store_count,demand_share,cumulative_demand_share,volume_class,variability_class,delivery_days,minimum_order,"
        "buffer_days\n"
        "0001,00123,100.0,10.0,9.0,2.0,1,10,0.2,5.0,8.0,-1.0,2,0.4,0.4,A,X,7,100,3\n"
        "0002,00456,200.0,20.0,19.0,3.0,2,20,0.15,6.0,9.0,0.0,3,0.6,1.0,B,Y,14,200,7\n",
        encoding="utf-8",
    )

    result = ProductCatalog.validate(read_csv(csv_path, dtype="string"), lazy=True)

    expected = DataFrame({
        "item_id": Series(["0001", "0002"], dtype="string"),
        Cfg.PRODUCT_ID: Series(["00123", "00456"], dtype="string"),
        "total_units": Series([100.0, 200.0], dtype="float64"),
        "mean_daily_units": Series([10.0, 20.0], dtype="float64"),
        "median_daily_units": Series([9.0, 19.0], dtype="float64"),
        "std_daily_units": Series([2.0, 3.0], dtype="float64"),
        "center_count": Series([1, 2], dtype="int64"),
        "history_days": Series([10, 20], dtype="int64"),
        "demand_cv": Series([0.2, 0.15], dtype="float64"),
        "mean_stock": Series([5.0, 6.0], dtype="float64"),
        "peak_stock": Series([8.0, 9.0], dtype="float64"),
        "minimum_stock": Series([-1.0, 0.0], dtype="float64"),
        "store_count": Series([2, 3], dtype="int64"),
        "demand_share": Series([0.4, 0.6], dtype="float64"),
        "cumulative_demand_share": Series([0.4, 1.0], dtype="float64"),
        Cfg.CLASS_COLUMNS[0]: Series(["A", "B"], dtype="str"),
        Cfg.CLASS_COLUMNS[1]: Series(["X", "Y"], dtype="str"),
        "delivery_days": Series([Cfg.DAYS, 14], dtype="int64"),
        "minimum_order": Series([100, 200], dtype="int64"),
        "buffer_days": Series([3, Cfg.DAYS], dtype="int64"),
    })
    assert_frame_equal(result, expected, check_exact=True)


@pytest.mark.parametrize("column", ["total_units", "center_count"])
def test_product_catalog_rejects_non_numeric_value(
    column: str, product_catalog: SchemaDataFrame[ProductCatalog]
) -> None:
    invalid_catalog = product_catalog.head(1).astype("string")
    invalid_catalog[column] = "abc"

    with pytest.raises(SchemaErrors) as exc_info:
        ProductCatalog.validate(invalid_catalog, lazy=True)

    failure_cases = typing_extensions.cast(DataFrame, vars(exc_info.value)["failure_cases"])
    assert column in set(failure_cases["column"])
    assert "abc" in set(failure_cases["failure_case"].astype(str))


def test_daily_item_sell_out_pricing_rejects_null_required_value(
    sell_out: SchemaDataFrame[DailySales],
) -> None:
    daily_item_sales = sell_out.copy()
    daily_item_sales.loc[0, "unit_price"] = NA

    with pytest.raises(SchemaErrors):
        DailySales.validate(daily_item_sales, lazy=True)


def test_daily_item_sell_out_pricing_preserves_zero_sell_out(
    sell_out: SchemaDataFrame[DailySales],
) -> None:
    daily_item_sales = sell_out.head(1).copy()
    daily_item_sales.loc[:, Cfg.SALES_UNITS] = 0.0

    result = DailySales.validate(daily_item_sales, lazy=True)

    assert result[Cfg.SALES_UNITS].tolist() == pytest.approx([0.0])


@given(
    prices=st.lists(
        st.floats(min_value=0.125, max_value=1_000_000, allow_nan=False, allow_infinity=False, width=32),
        min_size=3,
        max_size=3,
    )
)
def test_build_planning_positions_uses_latest_regular_price_by_snapshot(
    prices: list[float],
    sell_out: SchemaDataFrame[DailySales],
    product_catalog: SchemaDataFrame[ProductCatalog],
    store_inventory: SchemaDataFrame[DailyStoreInventory],
    store_catalog: SchemaDataFrame[StoreCatalog],
) -> None:
    regular_price, promotional_price, future_price = prices
    sales = sell_out.assign(unit_price=[regular_price, promotional_price])
    future_sales = sales.iloc[[0]].assign(
        date=Series([Timestamp("2026-04-03")], dtype="datetime64[ns]"),
        unit_price=future_price,
        is_promotion=0,
    )
    sales = DailySales.validate(concat([sales, future_sales], ignore_index=True), lazy=True)
    inventory = ingest.build_daily_inventory(
        store_inventory.loc[store_inventory[Cfg.DATE].le(Timestamp("2026-04-02"))], store_catalog
    )
    history = ingest.build_daily_sales_table(sales, product_catalog, inventory)
    originals = history.copy(deep=True), inventory.copy(deep=True)

    result = ingest.build_planning_positions(history, inventory)

    expected = DataFrame({
        Cfg.DATE: [Timestamp("2026-04-02")],
        Cfg.PRODUCT_ID: ["A"],
        Cfg.DISTRIBUTION_CENTER: ["DC1"],
        Cfg.STOCK_UNITS: [15.0],
        "delivery_days": [Cfg.DAYS],
        "buffer_days": [3],
        "minimum_order": [100],
        "unit_price": [regular_price],
    })
    assert_frame_equal(result, expected, check_dtype=False)
    assert not result.duplicated([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER]).any()
    assert_frame_equal(history, originals[0])
    assert_frame_equal(inventory, originals[1])


@given(
    sparse_position_count=st.integers(min_value=1, max_value=12),
    additional_dense_positions=st.integers(min_value=1, max_value=12),
)
def test_build_planning_positions_prefers_max_coverage_over_latest_date(
    sparse_position_count: int, additional_dense_positions: int
) -> None:
    dense_date = Timestamp("2026-04-02")
    sparse_date = Timestamp("2026-04-09")
    dense_position_count = sparse_position_count + additional_dense_positions
    product_ids = [f"PRODUCT_ID-{index}" for index in range(dense_position_count)]
    history = DataFrame([
        {
            Cfg.DATE: Timestamp("2026-04-01"),
            Cfg.PRODUCT_ID: product_id,
            Cfg.DISTRIBUTION_CENTER: "DC",
            "is_promotion": 0,
            "unit_price": 10.0,
            "delivery_days": Cfg.DAYS,
            "buffer_days": 3,
            "minimum_order": 100,
        }
        for product_id in product_ids
    ])
    inventory = DataFrame([
        {Cfg.DATE: date, Cfg.PRODUCT_ID: product_id, Cfg.DISTRIBUTION_CENTER: "DC", Cfg.STOCK_UNITS: 1.0}
        for date, date_product_ids in (
            (dense_date, product_ids),
            (sparse_date, product_ids[:sparse_position_count]),
        )
        for product_id in date_product_ids
    ])

    result = ingest.build_planning_positions(history, inventory)

    assert len(result) == dense_position_count
    assert result[Cfg.DATE].eq(dense_date).all()
    assert set(result[Cfg.PRODUCT_ID]) == set(product_ids)


def test_daily_sales_loads_synthetic_csv(
    synthetic_sales: SchemaDataFrame[DailySales],
) -> None:
    assert synthetic_sales.shape == (336, 6)
    assert synthetic_sales[Cfg.DATE].min() == Timestamp("2022-01-01")
    assert synthetic_sales[Cfg.DATE].max() == Timestamp("2022-03-25")
