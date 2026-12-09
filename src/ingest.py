# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Uses pandas to ingest rows into DataFrame."""

import pandera.pandas as pa
from pandas import DataFrame as PandasDataFrame
from pandera.typing import DataFrame

from src.config import (
    Cfg,
    DailyHistoryTable,
    DailySales,
    DailyStoreInventory,
    ProductCatalog,
    StoreCatalog,
)


@pa.check_types(lazy=True)
def build_daily_inventory(
    daily_store_inventory: DataFrame[DailyStoreInventory],
    store_to_distribution_center_catalog: DataFrame[StoreCatalog],
) -> PandasDataFrame:
    """Aggregates validated store-level inventory to one net on-hand quantity per date, product, and
    distribution center.

    Repeated (date, product_id, store_id) rows are separate item_id stock records for the same product,
    so they are summed, never deduplicated. Negative and zero quantities are real net positions and
    pass through unchanged. Pandera rejects null inventory quantities and repeated store mappings.
    Stores without a distribution center mapping are rejected because their inventory cannot be assigned
    to the
    output grain.

    Arguments:
        daily_store_inventory: One row per date, item, product, and store with stock_units
        store_to_distribution_center_catalog: Map of each store to its one distribution center

    Returns:
        DataFrame with one row per date, product, and distribution center holding the summed net stock_units

    Raises:
        ValueError: If an inventory store has no distribution center mapping
    """
    inventory: PandasDataFrame = daily_store_inventory.merge(
        store_to_distribution_center_catalog[[Cfg.STORE_ID, Cfg.DISTRIBUTION_CENTER]],
        on=Cfg.STORE_ID,
        how="left",
        validate="many_to_one",
    )
    if inventory[Cfg.DISTRIBUTION_CENTER].isna().any():
        raise ValueError("inventory contains stores without a distribution_center mapping")
    return inventory.groupby(Cfg.sales_grain(), as_index=False).agg(stock_units=("stock_units", "sum"))


@pa.check_types(lazy=True)
def build_daily_sales_table(
    daily_item_sales: DataFrame[DailySales],
    product_catalog: DataFrame[ProductCatalog],
    daily_inventory: PandasDataFrame,
) -> DataFrame[DailyHistoryTable]:
    """Join sales rows to product attributes and inventory at the sales grain.

    Join sell-out against the daily on-hand inventory (aggregated from store level to distribution center
    level via the store catalog) and the product catalog's delivery, ordering, and demand attributes.
    Pandera validates sales, catalog, and result schemas.

    Sales rows drive results, so inventory keys without sales are dropped. That is a data-quality event,
    not a value callers compute with, so it is warned about rather than returned. Repeated product catalog
    rows are collapsed only when all joined attributes agree.

    e.g. Sales:     (April 1, product-A, DC-1)
         Inventory: no matching key
         result => sales row retained with stock_units = null
         Inventory: (April 1, product-B, DC-1)
         Sales:     no matching key
         result => no history row for product-B, and the discarded key is warned about

    Arguments:
        daily_item_sales: Validated rows of date, product_id, distribution center, sales_units,
        unit_price, is_promotion
        product_catalog: Validated product attributes and precomputed statistics
        daily_inventory: One row per date, product_id, and distribution center with net stock_units

    Warns:
        UserWarning: if the sales-led join discarded any inventory keys

    Returns:
        The 27-column table, one row per date, product_id, and distribution center: sales, 3 causal
        context columns,
        17 Cfg.CATALOG_COLUMNS, and stock_units, which is null where no inventory key matched
    """
    sales_grain = Cfg.sales_grain()  # ["date", "product_id", "distribution_center"]
    product_catalog_attributes: PandasDataFrame = product_catalog[
        [Cfg.PRODUCT_ID, *Cfg.CATALOG_COLUMNS]
    ].drop_duplicates()  # A PRODUCT_ID can have several items with identical joined attributes.
    daily_history: PandasDataFrame = daily_item_sales.merge(
        product_catalog_attributes, on=Cfg.PRODUCT_ID, how="left", validate="many_to_one"
    ).merge(daily_inventory, on=sales_grain, how="left", validate="one_to_one")
    return DailyHistoryTable.add_sales_context(daily_history)


def build_planning_positions(
    daily_sales_history: PandasDataFrame, daily_inventory: PandasDataFrame
) -> PandasDataFrame:
    """Build planning positions to build an order recommendation.
    Takes an inventory snapshot and creates table on one row per (product_id, distribution center) with
    date, product_id distribution center,
    stock_units, delivery_days, buffer_days, minimum_order, unit_price

    Arguments:
        daily_sales_history: Daily sales history
        daily_inventory: Daily inventory by product and distribution center

    Returns:
        DataFrame representing table of info needed to recommend an order for the future
    """
    coverage = daily_inventory.groupby(Cfg.DATE).size()
    snapshot_date = coverage.loc[coverage.eq(coverage.max())].index.max()
    regular = daily_sales_history.loc[
        daily_sales_history[Cfg.DATE].le(snapshot_date) & daily_sales_history["is_promotion"].eq(0)
    ]
    regular = regular.loc[
        regular.groupby([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER])[Cfg.DATE].idxmax(),
        [
            Cfg.PRODUCT_ID,
            Cfg.DISTRIBUTION_CENTER,
            "delivery_days",
            "buffer_days",
            "minimum_order",
            "unit_price",
        ],
    ]
    snapshot = daily_inventory.loc[daily_inventory[Cfg.DATE].eq(snapshot_date)]
    return snapshot.merge(regular, on=[Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER])
