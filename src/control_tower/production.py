"""Production needs: what to make, how much, and how urgently.

need = open customer demand due within the horizon
     + the key account's remaining forecast for this week
     + safety cover (days of key-account demand)
     - stock on hand
rounded up to full pallets.

Priority 1: stock does not cover what is due by the next working day.
Priority 2: short by the end of the horizon.
The production plan (work orders ready inside the horizon) is then checked
against each shortage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .allocation import stock_by_code
from .quality import normalise_code
from .workdays import add_workdays, week_start, workdays_left_in_week


@dataclass
class NeedsResult:
    needs: pd.DataFrame
    summary: dict = field(default_factory=dict)


def key_account_rest_of_week(forecast: pd.DataFrame, orders: pd.DataFrame,
                             products: pd.DataFrame, as_of) -> pd.DataFrame:
    """Forecast for this week minus what the key account has already ordered."""
    as_of = pd.Timestamp(as_of)
    wk = week_start(as_of)
    fc = forecast.assign(week_start=pd.to_datetime(forecast["week_start"]))
    fc = fc[fc["week_start"] == wk].groupby("product_code")["forecast_pallets"].sum()
    o = orders.assign(date=pd.to_datetime(orders["date"]))
    o = o[(o["date"] >= wk) & (o["date"] <= as_of)]
    ordered = o.groupby("product_code")["ordered_pallets"].sum()

    out = pd.DataFrame({"forecast_pallets": fc}).join(ordered.rename("ordered_pallets"),
                                                       how="outer")
    out = out.fillna(0)
    out["rest_pallets"] = (out["forecast_pallets"] - out["ordered_pallets"]).clip(lower=0)
    cpp = products.set_index("product_code")["case_per_pallet"]
    out["rest_cases"] = (out["rest_pallets"] * cpp.reindex(out.index)).fillna(0).astype(int)
    days_left = workdays_left_in_week(as_of)
    out["days_left"] = days_left
    out["daily_cases"] = (out["rest_cases"] / max(days_left, 1)).round(0).astype(int)
    out.index.name = "product_code"
    return out.reset_index()


def production_needs(
    alloc_lines: pd.DataFrame,
    stock: pd.DataFrame,
    products: pd.DataFrame,
    ka_rest: pd.DataFrame,
    plan: pd.DataFrame,
    as_of,
    *,
    horizon_days: int = 10,
    safety_days: float = 2,
) -> NeedsResult:
    as_of = pd.Timestamp(as_of)
    horizon_end = add_workdays(as_of, horizon_days)
    next_day = add_workdays(as_of, 1)

    lines = alloc_lines
    active = ~lines["on_hold"]
    due = lines["delivery_date"]
    in_h = active & (due.isna() | (due <= horizon_end))
    by_next = active & due.notna() & (due <= next_day)

    def per_code(mask):
        return lines.loc[mask].groupby("product_code")["open_cases"].sum()

    ka = ka_rest.set_index("product_code")
    df = pd.DataFrame({
        "open_due_horizon": per_code(in_h),
        "open_due_next_day": per_code(by_next),
        "open_later": per_code(active & ~in_h),
        "on_hold_cases": per_code(~active),
        "ka_rest_cases": ka["rest_cases"],
        "ka_daily_cases": ka["daily_cases"],
    }).fillna(0)
    df.index.name = "product_code"
    df = df.astype(int)

    master = products.set_index("product_code")
    stock_now = stock_by_code(stock)
    df["stock_cases"] = stock_now.reindex(df.index).fillna(0).astype(int)
    df["negative_stock"] = df["stock_cases"] < 0
    available = df["stock_cases"].clip(lower=0)
    df["case_per_pallet"] = master["case_per_pallet"].reindex(df.index)
    df["safety_cases"] = (safety_days * df["ka_daily_cases"]).round(0).astype(int)

    demand = df["open_due_horizon"] + df["ka_rest_cases"] + df["safety_cases"]
    df["need_cases"] = (demand - available).clip(lower=0).astype(int)
    df["need_pallets"] = np.ceil(df["need_cases"] / df["case_per_pallet"]).fillna(0).astype(int)
    p1 = available < (df["open_due_next_day"] + df["ka_daily_cases"])
    df["priority"] = np.select([p1 & (df["need_cases"] > 0), df["need_cases"] > 0], [1, 2], 0)

    short_lines = lines[(lines["short"] > 0) & active]
    df["earliest_short_date"] = short_lines.groupby("product_code")["delivery_date"].min()

    p = plan.assign(product_code=plan["product_code"].map(normalise_code),
                    ready_date=pd.to_datetime(plan["ready_date"]))
    p_in = p[p["ready_date"] <= horizon_end]
    wo = p_in.groupby("product_code").agg(wo_pallets=("wo_pallets", "sum"),
                                          wo_ready=("ready_date", "min"))
    df = df.join(wo)
    df["wo_pallets"] = df["wo_pallets"].fillna(0).astype(int)
    wo_cases = df["wo_pallets"] * df["case_per_pallet"]
    df["plan_coverage"] = np.select(
        [df["need_cases"] == 0, df["wo_pallets"] == 0, wo_cases >= df["need_cases"]],
        ["", "No plan", "Covers"], default="Partly")

    df = df.join(master[["description", "family"]])
    df = df[(df[["open_due_horizon", "open_later", "on_hold_cases", "ka_rest_cases",
                 "need_cases"]].sum(axis=1) > 0)]
    df = df.reset_index()
    df["_p"] = df["priority"].replace(0, 9)
    df = df.sort_values(["_p", "need_pallets"], ascending=[True, False]).drop(columns="_p")
    cols = ["product_code", "description", "family", "priority", "need_pallets", "need_cases",
            "stock_cases", "open_due_next_day", "open_due_horizon", "ka_rest_cases",
            "safety_cases", "open_later", "on_hold_cases", "case_per_pallet",
            "earliest_short_date", "wo_pallets", "wo_ready", "plan_coverage", "negative_stock"]
    df = df[cols].reset_index(drop=True)

    short = df["need_cases"] > 0
    summary = {
        "horizon_end": horizon_end.strftime("%Y-%m-%d"),
        "products_short": int(short.sum()),
        "priority_1": int((df["priority"] == 1).sum()),
        "priority_2": int((df["priority"] == 2).sum()),
        "need_pallets_total": int(df["need_pallets"].sum()),
        "short_with_no_plan": int((df["plan_coverage"] == "No plan").sum()),
        "short_plan_covers": int((df["plan_coverage"] == "Covers").sum()),
    }
    return NeedsResult(needs=df, summary=summary)
