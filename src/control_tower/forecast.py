"""Forecast accuracy: is the key account's weekly forecast worth planning on?

Two measures, both weighted by volume so that small products do not dominate:

    WAPE = sum |forecast - actual| / sum actual     how far off, in either direction
    bias = sum (forecast - actual) / sum actual     above 0 = over-forecast

WAPE alone says little, so the forecast is compared with two naive baselines that need
no forecast at all (last week's orders, the average of the last four weeks) and with a
version of itself corrected for each product's recent bias. Every method uses only
information available before the week starts, and all are scored on the same weeks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .workdays import week_start

AVERAGE_WEEKS = 4
BIAS_WEEKS = 8
CORRECTION_LIMITS = (0.7, 1.4)  # never scale a forecast by more than this
BIAS_LIMIT = 0.15
SAME_DIRECTION = 0.70

METHODS = {
    "forecast": "Key account's forecast",
    "last_week": "Naive: last week's orders",
    "average": f"Naive: average of last {AVERAGE_WEEKS} weeks",
    "corrected": f"Forecast corrected for each product's last {BIAS_WEEKS} weeks of bias",
}


@dataclass
class ForecastResult:
    products: pd.DataFrame
    methods: pd.DataFrame
    summary: dict = field(default_factory=dict)


def wape(forecast, actual) -> float:
    total = np.sum(actual)
    return float(np.abs(np.subtract(forecast, actual)).sum() / total) if total else float("nan")


def bias(forecast, actual) -> float:
    total = np.sum(actual)
    return float(np.subtract(forecast, actual).sum() / total) if total else float("nan")


def weekly_tables(forecast: pd.DataFrame, orders: pd.DataFrame,
                  as_of) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast and ordered pallets, weeks x products, complete weeks only.

    The current week is left out until its Friday: comparing a full-week forecast with
    part of a week of orders would look like over-forecasting.
    """
    fc = forecast.assign(week=pd.to_datetime(forecast["week_start"]))
    fc = fc.pivot_table(index="week", columns="product_code", values="forecast_pallets",
                        aggfunc="sum")
    weeks = pd.date_range(fc.index.min(), fc.index.max(), freq="7D")
    weeks = weeks[weeks + pd.Timedelta(days=4) <= pd.Timestamp(as_of)]
    fc = fc.reindex(weeks).fillna(0)

    o = orders.assign(week=pd.to_datetime(orders["date"]).map(week_start))
    actual = o.pivot_table(index="week", columns="product_code", values="ordered_pallets",
                           aggfunc="sum")
    # a forecast product with no orders in a week is a real zero, not a missing value
    actual = actual.reindex(index=fc.index, columns=fc.columns).fillna(0)
    return fc, actual


def candidate_forecasts(fc: pd.DataFrame, actual: pd.DataFrame) -> dict[str, pd.DataFrame]:
    past_fc, past_actual = fc.shift(1), actual.shift(1)
    ratio = (past_actual.rolling(BIAS_WEEKS).sum()
             / past_fc.rolling(BIAS_WEEKS).sum().replace(0, np.nan))
    return {
        "forecast": fc,
        "last_week": past_actual,
        "average": past_actual.rolling(AVERAGE_WEEKS).mean(),
        "corrected": fc * ratio.clip(*CORRECTION_LIMITS).where(ratio.notna(), 1.0),
    }


def _pattern(b: float, over: float, under: float) -> str:
    if b >= BIAS_LIMIT and over >= SAME_DIRECTION:
        return "Over-forecast"
    if b <= -BIAS_LIMIT and under >= SAME_DIRECTION:
        return "Under-forecast"
    return ""


def forecast_accuracy(forecast: pd.DataFrame, orders: pd.DataFrame, as_of) -> ForecastResult:
    fc, actual = weekly_tables(forecast, orders, as_of)
    if len(fc) <= BIAS_WEEKS:
        raise ValueError(f"Need more than {BIAS_WEEKS} complete weeks, got {len(fc)}")

    rows = []
    for code in fc.columns:
        f, a = fc[code], actual[code]
        b, over, under = bias(f, a), float((f > a).mean()), float((f < a).mean())
        rows.append({
            "product_code": code, "weeks": len(f),
            "forecast_pallets": int(f.sum()), "ordered_pallets": int(a.sum()),
            "wape": round(wape(f, a), 3), "bias": round(b, 3),
            "weeks_over": round(over, 2), "weeks_under": round(under, 2),
            "pattern": _pattern(b, over, under),
        })
    products = pd.DataFrame(rows).sort_values("bias", ascending=False, ignore_index=True)

    scored = actual.iloc[BIAS_WEEKS:]
    methods = pd.DataFrame([
        {"method": label,
         "wape": round(wape(cand.iloc[BIAS_WEEKS:].to_numpy(), scored.to_numpy()), 3),
         "bias": round(bias(cand.iloc[BIAS_WEEKS:].to_numpy(), scored.to_numpy()), 3)}
        for label, cand in ((METHODS[k], c) for k, c in candidate_forecasts(fc, actual).items())
    ])
    by_method = methods.set_index("method")["wape"]
    summary = {
        "products": len(products),
        "complete_weeks": len(fc),
        "weeks_scored": len(scored),
        "total_bias": round(bias(fc.to_numpy(), actual.to_numpy()), 3),
        "lowest_product_bias": float(products["bias"].min()),
        "highest_product_bias": float(products["bias"].max()),
        "over_forecast_products": int((products["pattern"] == "Over-forecast").sum()),
        "under_forecast_products": int((products["pattern"] == "Under-forecast").sum()),
        **{f"wape_{k}": float(by_method[label]) for k, label in METHODS.items()},
    }
    return ForecastResult(products=products, methods=methods, summary=summary)
