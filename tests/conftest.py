"""Fixtures shared across the test modules."""

from collections.abc import Callable
from typing import TypeAlias

import pytest
from pandas import DataFrame, Series, Timedelta, Timestamp, date_range, read_csv
from pandera.typing import DataFrame as PanderaDataFrame

from src import config, ingest
from src.config import (
    Cfg,
    DailyHistoryTable,
    DailySales,
    DailyStoreInventory,
    ProductCatalog,
    StoreCatalog,
)

SalesFrame: TypeAlias = PanderaDataFrame[config.DailySales]
HistoryFrame: TypeAlias = PanderaDataFrame[DailyHistoryTable]
ProductCatalogFrame: TypeAlias = PanderaDataFrame[config.ProductCatalog]
DailyInventoryFrame: TypeAlias = PanderaDataFrame[config.DailyStoreInventory]
StoreCatalogFrame: TypeAlias = PanderaDataFrame[config.StoreCatalog]
SalesRows: TypeAlias = list[tuple[str, str, str, float]]


@pytest.fixture(scope="session")
def product_catalog() -> ProductCatalogFrame:
    """Synthetic catalog attributes for products A and B."""
    rows = [
        {
            "item_id": f"P-{product_id}",
            Cfg.PRODUCT_ID: product_id,
            "total_units": total_units,
            "mean_daily_units": total_units / 10,
            "median_daily_units": total_units / 12,
            "std_daily_units": 2.0,
            "center_count": 1,
            "history_days": 10,
            "demand_cv": 0.2,
            "mean_stock": 5.0,
            "peak_stock": 8.0,
            "minimum_stock": 0.0,
            "store_count": 2,
            "demand_share": demand_share,
            "cumulative_demand_share": cumulative_demand_share,
            Cfg.CLASS_COLUMNS[0]: volume_class,
            Cfg.CLASS_COLUMNS[1]: variability_class,
            "delivery_days": Cfg.DAYS,
            "minimum_order": 100,
            "buffer_days": 3,
        }
        for (
            product_id,
            total_units,
            demand_share,
            cumulative_demand_share,
            volume_class,
            variability_class,
        ) in [
            ("A", 120.0, 0.6, 0.6, "A", "X"),
            ("B", 80.0, 0.4, 1.0, "B", "Y"),
        ]
    ]
    return ProductCatalog.validate(DataFrame(rows), lazy=True)


@pytest.fixture(scope="session")
def sell_out() -> SalesFrame:
    """Two consecutive sell-out days for product A at distribution center DC1, the second on promotion."""
    frame = DataFrame([
        {
            Cfg.DATE: Timestamp(date),
            Cfg.PRODUCT_ID: "A",
            Cfg.DISTRIBUTION_CENTER: "DC1",
            Cfg.SALES_UNITS: sales_units,
            "unit_price": unit_price,
            "is_promotion": is_promotion,
        }
        for date, sales_units, unit_price, is_promotion in [
            ("2026-04-01", 10.0, 3.0, 0),
            ("2026-04-02", 12.0, 2.5, 1),
        ]
    ])
    return DailySales.validate(frame, lazy=True)


@pytest.fixture(scope="session")
def snapshot_date(sell_out: SalesFrame) -> Timestamp:
    """Latest date in the shared synthetic sell-out data."""
    return max(sell_out[Cfg.DATE].tolist())


@pytest.fixture(scope="session")
def store_inventory() -> DailyInventoryFrame:
    """Two stores of distribution center DC1 holding product A, plus a product the sell-out rows never
    mention."""
    frame = DataFrame([
        {
            Cfg.DATE: Timestamp(date),
            "item_id": item_id,
            Cfg.PRODUCT_ID: product_id,
            "store_id": store_id,
            "store_name": store_name,
            "stock_units": stock_units,
        }
        for date, item_id, product_id, store_id, store_name, stock_units in [
            ("2026-04-01", "P1", "A", "S1", "Store One", 10.0),
            ("2026-04-01", "P1", "A", "S2", None, 15.0),
            ("2026-04-02", "P1", "A", "S1", "Store One", 7.0),
            ("2026-04-02", "P1", "A", "S2", None, 8.0),
            ("2026-04-03", "P9", "B", "S1", "Store One", 999.0),
        ]
    ])
    return DailyStoreInventory.validate(frame, lazy=True)


@pytest.fixture(scope="session")
def store_catalog() -> StoreCatalogFrame:
    """Both stores of distribution center DC1, one of them without a name."""
    frame = DataFrame([
        {"store_id": "S1", "store_name": "Store One", Cfg.DISTRIBUTION_CENTER: "DC1"},
        {"store_id": "S2", "store_name": None, Cfg.DISTRIBUTION_CENTER: "DC1"},
    ])
    return StoreCatalog.validate(frame, lazy=True)


@pytest.fixture(scope="session")
def pipeline_tables(
    sell_out: SalesFrame,
    snapshot_date: Timestamp,
    store_catalog: StoreCatalogFrame,
    store_inventory: DailyInventoryFrame,
    product_catalog: ProductCatalogFrame,
) -> dict[str, DataFrame]:
    """Validated synthetic loader outputs for a complete pipeline run."""
    dates = date_range(end=snapshot_date + Timedelta(28, unit="D"), periods=200)
    lookback_start = snapshot_date - Timedelta(27, unit="D")
    demand = Series(10.0, index=dates)
    demand.loc[dates < lookback_start] = 9.5
    demand.loc[dates > snapshot_date] = 10.5
    daily_sell_out = DataFrame({
        Cfg.DATE: dates,
        Cfg.PRODUCT_ID: sell_out.at[0, Cfg.PRODUCT_ID],
        Cfg.DISTRIBUTION_CENTER: sell_out.at[0, Cfg.DISTRIBUTION_CENTER],
        Cfg.SALES_UNITS: demand.to_numpy(),
        Cfg.UNIT_PRICE: sell_out.at[0, Cfg.UNIT_PRICE],
        Cfg.IS_PROMOTION: 0,
    })
    return {
        "DailyStoreInventory": store_inventory.loc[store_inventory[Cfg.PRODUCT_ID].eq("A")],
        "StoreCatalog": store_catalog,
        "DailySales": daily_sell_out,
        "ProductCatalog": product_catalog,
    }


@pytest.fixture(scope="session")
def empty_inventory() -> DataFrame:
    """Aggregated inventory covering no sales row, so `stock_units` is always null."""
    return ingest.build_daily_inventory(
        DailyStoreInventory.validate(
            DataFrame(columns=list(DailyStoreInventory.to_schema().columns)), lazy=True
        ),
        StoreCatalog.validate(DataFrame(columns=list(StoreCatalog.to_schema().columns)), lazy=True),
    )


@pytest.fixture(scope="session")
def history(product_catalog: ProductCatalogFrame, empty_inventory: DataFrame) -> Callable[..., DataFrame]:
    """Builds a history table from `(date, product_id, distribution center, sales_units)` rows, without
    inventory.

    Every test needs its own dates and quantities, so this yields a builder rather than one table.

    Arguments:
        product_catalog: catalog attributes for the synthetic products
        empty_inventory: aggregated inventory that covers no sales row

    Returns:
        Callable[..., DataFrame]: builder returning the history table sorted by series then date.
    """

    def build(rows: SalesRows, pricing: tuple[float, int] = (3.0, 0)) -> DataFrame:
        unit_price, is_promotion = pricing
        frame = DataFrame([
            {
                Cfg.DATE: Timestamp(date),
                Cfg.PRODUCT_ID: product_id,
                Cfg.DISTRIBUTION_CENTER: distribution_center,
                Cfg.SALES_UNITS: sales_units,
                "unit_price": unit_price,
                "is_promotion": is_promotion,
            }
            for date, product_id, distribution_center, sales_units in rows
        ])
        table = ingest.build_daily_sales_table(
            DailySales.validate(frame, lazy=True), product_catalog, empty_inventory
        )
        return DataFrame(table).sort_values(Cfg.sales_grain()).reset_index(drop=True)

    return build


@pytest.fixture(scope="session")
def synthetic_sales(tmp_path_factory: pytest.TempPathFactory) -> SalesFrame:
    """Four CSV-backed series with fractional sales and three known terminal zero runs."""
    dates = date_range("2022-01-01", periods=84)
    rows: list[dict[str, object]] = []
    for product_id, center, zero_days in [
        ("A", "DC1", 30),
        ("A", "DC2", 35),
        ("B", "DC1", 42),
        ("B", "DC2", 0),
    ]:
        for day, date in enumerate(dates):
            rows.append({
                Cfg.DATE: date,
                Cfg.PRODUCT_ID: product_id,
                Cfg.DISTRIBUTION_CENTER: center,
                Cfg.SALES_UNITS: 0.0 if day >= len(dates) - zero_days else 10.5 + day % 7,
                Cfg.UNIT_PRICE: 3.0,
                Cfg.IS_PROMOTION: int(day % 14 == 0),
            })
    path = tmp_path_factory.mktemp("sales") / "daily_sales.csv"
    DataFrame(rows).to_csv(path, index=False)
    return DailySales.validate(read_csv(path, dtype="string"), lazy=True)


@pytest.fixture(scope="session")
def synthetic_history(synthetic_sales: SalesFrame, product_catalog: ProductCatalogFrame) -> HistoryFrame:
    """Join synthetic sales to catalog attributes and seven days of inventory for one series."""
    inventory = DataFrame({
        Cfg.DATE: date_range("2022-03-19", periods=7),
        Cfg.PRODUCT_ID: "A",
        Cfg.DISTRIBUTION_CENTER: "DC1",
        Cfg.STOCK_UNITS: 20.0,
    })
    return ingest.build_daily_sales_table(synthetic_sales, product_catalog, inventory)
