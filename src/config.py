"""Hardcoded variables for the package."""

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

import pandas
import pandera.pandas as pa
from numpy import log1p
from pandas import StringDtype, Timestamp
from pandera.typing import DataFrame, Series


@dataclass(frozen=True)
class ConfigClass:
    """Immutable constants shared by more than one module."""

    # Filepaths
    DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
    SALES_FILE: str = "daily_sales.csv"
    INVENTORY_FILE: str = "stock_levels.csv"
    STORE_CATALOG: str = "locations.csv"
    PRODUCT_CATALOG: str = "products.csv"

    # short immutable strings
    DATE: str = "date"
    PRODUCT_ID: str = "product_id"
    DISTRIBUTION_CENTER: str = "distribution_center"
    UNIT_PRICE: str = "unit_price"
    IS_PROMOTION: str = "is_promotion"
    ITEM_ID: str = "item_id"
    STORE_ID: str = "store_id"
    SALES_UNITS: str = "sales_units"
    STOCK_UNITS: str = "stock_units"
    ABC: str = "volume_class"
    XYZ: str = "variability_class"
    COUNTRY: str = "US"

    DAYS: int = 7

    # immutable composites of strings
    CLASS_COLUMNS: tuple[str, str] = (ABC, XYZ)
    SERIES_GRAIN: tuple[str, str] = (PRODUCT_ID, DISTRIBUTION_CENTER)
    SALES_GRAIN: tuple[str, str, str] = (DATE, PRODUCT_ID, DISTRIBUTION_CENTER)
    DAILY_SALES_COLUMNS: tuple[str, ...] = (*SALES_GRAIN, SALES_UNITS, UNIT_PRICE, IS_PROMOTION)
    PLANNED_SALES_COLUMNS: tuple[str, ...] = (*SALES_GRAIN, UNIT_PRICE, IS_PROMOTION)
    INVENTORY_GRAIN: tuple[str, str, str, str] = (DATE, ITEM_ID, PRODUCT_ID, STORE_ID)
    CATALOG_COLUMNS: tuple[str, ...] = (
        "volume_class",
        "variability_class",
        "delivery_days",
        "minimum_order",
        "buffer_days",
        "total_units",
        "mean_daily_units",
        "median_daily_units",
        "std_daily_units",
        "center_count",
        "history_days",
        "demand_cv",
        "mean_stock",
        "peak_stock",
        "minimum_stock",
        "store_count",
        "demand_share",
    )

    # getters because is property on class and list is mutable

    def series_grain(self) -> list[str]:
        """Column names identifying a product and planning location."""
        return list(self.SERIES_GRAIN)

    def sales_grain(self) -> list[str]:
        """Column names identifying a day, product, and planning location."""
        return list(self.SALES_GRAIN)


Cfg = ConfigClass()


class CsvModel(pa.DataFrameModel):
    """Pandera model backed by a project CSV file."""

    _source_path: ClassVar[Path]

    class Config(pa.DataFrameModel.Config):
        """Reject unknown columns and coerce every column to its declared type."""

        strict = True
        coerce = True

    @classmethod
    def load(cls) -> DataFrame[Self]:
        """Read the model's CSV file and return it as a validated DataFrame."""
        return cls.validate(pandas.read_csv(Cfg.DATA_DIR / cls._source_path, dtype="string"), lazy=True)


class DailySales(CsvModel):
    """Validated daily sell-out and pricing rows."""

    _source_path: ClassVar[Path] = Path(Cfg.SALES_FILE)
    date: Series[Timestamp]
    sales_units: Series[float] = pa.Field(ge=0)
    product_id: Series[StringDtype]
    distribution_center: Series[StringDtype]
    unit_price: Series[float] = pa.Field(gt=0)
    is_promotion: Series[int] = pa.Field(isin=[0, 1])

    class Config(CsvModel.Config):
        """Require one row per date, product, and distribution center."""

        unique = Cfg.sales_grain()


class DailyStoreInventory(CsvModel):
    """Validated daily store-level inventory rows."""

    _source_path: ClassVar[Path] = Path(Cfg.INVENTORY_FILE)
    date: Series[Timestamp]
    item_id: Series[StringDtype]
    product_id: Series[StringDtype]
    store_id: Series[StringDtype]
    store_name: Series[str] = pa.Field(nullable=True)
    stock_units: Series[float]


class StoreCatalog(CsvModel):
    """Validated store-to-distribution-center rows."""

    _source_path: ClassVar[Path] = Path(Cfg.STORE_CATALOG)
    store_id: Series[StringDtype]
    store_name: Series[str] = pa.Field(nullable=True)
    distribution_center: Series[StringDtype]

    class Config(CsvModel.Config):
        """Require exactly one distribution-center mapping per store."""

        unique = Cfg.STORE_ID


class ProductCatalog(CsvModel):
    """Validated product attributes and precomputed statistics."""

    _source_path: ClassVar[Path] = Path(Cfg.PRODUCT_CATALOG)
    item_id: Series[StringDtype]
    product_id: Series[StringDtype]
    total_units: Series[float]
    mean_daily_units: Series[float]
    median_daily_units: Series[float]
    std_daily_units: Series[float]
    center_count: Series[int]
    history_days: Series[int]
    demand_cv: Series[float]
    mean_stock: Series[float]
    peak_stock: Series[float]
    minimum_stock: Series[float]
    store_count: Series[int]
    demand_share: Series[float]
    cumulative_demand_share: Series[float]
    volume_class: Series[str]
    variability_class: Series[str]
    delivery_days: Series[int]
    minimum_order: Series[int]
    buffer_days: Series[int]


class OrderRecommendation(pa.DataFrameModel):
    """Validated replenishment order recommendation: quantity, service, and cost against baseline."""

    product_id: Series[StringDtype]
    distribution_center: Series[StringDtype]
    recommended_order_units: Series[int] = pa.Field(ge=0)
    implied_service_level: Series[float] = pa.Field(ge=0, le=1)
    baseline_order_units: Series[int] = pa.Field(ge=0)
    baseline_implied_service_level: Series[float] = pa.Field(ge=0, le=1)
    service_level_delta_vs_baseline: Series[float] = pa.Field(ge=-1, le=1)
    incremental_order_units: Series[int]
    incremental_working_capital_proxy: Series[float]

    class Config(pa.DataFrameModel.Config):
        """Require exactly these columns, coerced types, one row per product and distribution center"""

        strict = True
        coerce = True
        unique = Cfg.series_grain()


class DailyHistoryTable(pa.DataFrameModel):
    """Validated daily history table: sales, causal context, net inventory"""

    date: Series[Timestamp]
    product_id: Series[StringDtype]
    distribution_center: Series[StringDtype]
    sales_units: Series[float] = pa.Field(ge=0)
    unit_price: Series[float] = pa.Field(gt=0)
    is_promotion: Series[int] = pa.Field(isin=[0, 1])
    volume_class: Series[str]
    variability_class: Series[str]
    delivery_days: Series[int]
    minimum_order: Series[int]
    buffer_days: Series[int]
    total_units: Series[float]
    mean_daily_units: Series[float]
    median_daily_units: Series[float]
    std_daily_units: Series[float]
    center_count: Series[int]
    history_days: Series[int]
    demand_cv: Series[float]
    mean_stock: Series[float]
    peak_stock: Series[float]
    minimum_stock: Series[float]
    store_count: Series[int]
    demand_share: Series[float]
    stock_units: Series[float] = pa.Field(nullable=True)
    base_log_sales_change_over_week: Series[float] = pa.Field(nullable=True)
    prior_weekly_change_count: Series[int] = pa.Field(ge=0)
    consecutive_zero_history_days: Series[int] = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        """Require exactly these columns, coerced types, one row per date/product/distribution center"""

        strict = True
        coerce = True
        unique = Cfg.sales_grain()

    @classmethod
    def add_sales_context(cls, frame: pandas.DataFrame) -> DataFrame[Self]:
        """Derives causal sales context, calculates three context columns.
        Input is copy sales-led table join of day sales x product_id x and null inventory (one row p.
        date/product/distribution center.

        For each product x distribution center series, derives 3 columns:
        - base_log_sales_change_over_week: Difference between current log sales and log sales a week before.
        Null when no sales row exists for the product x distribution center the week before.
        - prior_weekly_change_count: Count of week-over-week comparisons before the current row.
        - consecutive_zero_history_days: Length of the current uninterrupted run

        Arguments:
            frame: product_id to item sales rows table(daily_sales.csv | products.csv)

        Returns:
            validated DataFrame with additional columns to represent outliers
        """
        target = Cfg.SALES_UNITS
        date = Cfg.DATE
        sales_grain = Cfg.sales_grain()
        sales = frame.set_index(sales_grain)[target]
        lag_keys = frame[sales_grain].copy()
        lag_keys[date] -= pandas.Timedelta(Cfg.DAYS, unit="D")
        lagged_sales = sales.reindex(pandas.MultiIndex.from_frame(lag_keys))
        frame["base_log_sales_change_over_week"] = log1p(frame[target].array) - log1p(lagged_sales.array)

        frame = frame.sort_values([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER, date], kind="stable")
        has_change = frame["base_log_sales_change_over_week"].notna().astype("int64")
        frame["prior_weekly_change_count"] = (
            has_change.groupby([frame[Cfg.PRODUCT_ID], frame[Cfg.DISTRIBUTION_CENTER]], sort=False).cumsum()
            - has_change
        )

        is_zero = frame[target].eq(0)
        previous_date = frame.groupby([Cfg.PRODUCT_ID, Cfg.DISTRIBUTION_CENTER], sort=False)[date].shift()
        previous_zero = is_zero.groupby(
            [frame[Cfg.PRODUCT_ID], frame[Cfg.DISTRIBUTION_CENTER]], sort=False
        ).shift(fill_value=False)
        continues_run = (
            is_zero & previous_zero & frame[date].sub(previous_date).eq(pandas.Timedelta(1, unit="D"))
        )
        frame["consecutive_zero_history_days"] = (
            is_zero.astype("int64").groupby((~continues_run).cumsum(), sort=False).cumsum()
        )
        # Validate the completed table.
        return cls.validate(frame.sort_index(), lazy=True)
