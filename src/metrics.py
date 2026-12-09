# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Forecast evaluation metrics."""

from sys import float_info

from numpy import isfinite, maximum
from pandas import Series


def validate(actual: Series, forecast: Series) -> None:
    """Validate a positional pair of metric inputs.

    :param actual: Observed demand.
    :param forecast: Predicted demand.

    Raises:
        ValueError: If inputs are empty, nonfinite, or different lengths.
    """
    if len(actual) != len(forecast):
        raise ValueError("actual and forecast must have equal lengths")
    if actual.empty or not isfinite(actual.to_numpy()).all() or not isfinite(forecast.to_numpy()).all():
        raise ValueError("empty sample or nonfinite values")


def wape(actual: Series, forecast: Series) -> float:
    """Return weighted absolute percentage error.

    :param actual: Observed demand.
    :param forecast: Predicted demand.
    :returns: Weighted absolute percentage error.
    """
    validate(actual, forecast)
    actual_values = actual.to_numpy()
    error = abs(actual_values - forecast.to_numpy()).mean()
    scale = abs(actual_values).mean()
    return float(error / scale) if scale else float("nan")


def bias(actual: Series, forecast: Series) -> float:
    """Return normalized bias, positive for overforecasting.

    :param actual: Observed demand.
    :param forecast: Predicted demand.
    :returns: Normalized bias, or NaN when total demand is zero.
    """
    validate(actual, forecast)
    scale = actual.abs().sum()
    return float((forecast.to_numpy() - actual.to_numpy()).sum() / scale) if scale else float("nan")


def mape(actual: Series, forecast: Series) -> float:
    """Return MAPE over rows with nonzero actual demand.

    :param actual: Observed demand.
    :param forecast: Predicted demand.
    :returns: MAPE, or NaN when every actual is zero.
    """
    validate(actual, forecast)
    actual_values = actual.to_numpy()
    included = actual_values != 0
    if not included.any():
        return float("nan")
    forecast_values = forecast.to_numpy()
    percentage_errors = abs(actual_values[included] - forecast_values[included]) / maximum(
        abs(actual_values[included]), float_info.epsilon
    )
    return float(percentage_errors.mean())


def pinball(actual: Series, forecast: Series, *, quantile: float) -> float:
    """Return mean pinball loss.

    :param actual: Observed demand.
    :param forecast: Predicted quantile.
    :param quantile: Forecast quantile.
    :returns: Mean pinball loss.

    Raises:
        ValueError: If the quantile is outside the inclusive unit interval.
    """
    validate(actual, forecast)
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in the range [0, 1]")
    residual = actual.to_numpy() - forecast.to_numpy()
    loss = quantile * maximum(residual, 0) + (1 - quantile) * maximum(-residual, 0)
    return float(loss.mean())


def interval_coverage(actual: Series, lower_forecast: Series, upper_forecast: Series) -> float:
    """Return inclusive prediction-interval coverage.

    :param actual: Observed demand.
    :param lower_forecast: Predicted lower bound.
    :param upper_forecast: Predicted upper bound.
    :returns: Fraction of actuals inside the interval.

    Raises:
        ValueError: If any lower bound exceeds its upper bound.
    """
    validate(actual, lower_forecast)
    validate(actual, upper_forecast)
    lower_values = lower_forecast.to_numpy()
    upper_values = upper_forecast.to_numpy()
    if (lower_values > upper_values).any():
        raise ValueError("lower forecast must not exceed upper forecast")
    actual_values = actual.to_numpy()
    return float(((actual_values >= lower_values) & (actual_values <= upper_values)).mean())


def mean_interval_width(lower_forecast: Series, upper_forecast: Series) -> float:
    """Return the mean distance between prediction-interval bounds.

    :param lower_forecast: Predicted lower bound.
    :param upper_forecast: Predicted upper bound.
    :returns: Mean interval width.

    Raises:
        ValueError: If inputs are invalid or any lower bound exceeds its upper bound.
    """
    validate(lower_forecast, upper_forecast)
    lower_values = lower_forecast.to_numpy()
    upper_values = upper_forecast.to_numpy()
    if (lower_values > upper_values).any():
        raise ValueError("lower forecast must not exceed upper forecast")
    return float((upper_values - lower_values).mean())


def quantile_coverage(actual: Series, forecast: Series) -> float:
    """Return empirical coverage of a forecast quantile.

    :param actual: Observed demand.
    :param forecast: Predicted quantile.
    :returns: Fraction of actuals at or below the forecast.
    """
    validate(actual, forecast)
    return float((actual.to_numpy() <= forecast.to_numpy()).mean())
