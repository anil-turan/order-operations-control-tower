"""Service KPIs: OTIF (on time, in full) and order-to-delivery lead time.

An order is OTIF when every line was delivered in full by the agreed delivery date.
One late or short line fails the whole order, because that is what the customer sees.

Scope: orders due before the report date. An order due today can still ship today, and
an order on hold has no agreed date to be measured against.

Orders with a line that cannot be matched to the delivery notes (unknown code, or a Done
line whose quantity does not match) are left out and counted, not scored as failures:
the problem there is the record, not the delivery.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .quality import parse_date_cell
from .workdays import week_start, workdays_between

OUTCOMES = ["OTIF", "Complete, but late", "Part delivered", "Nothing delivered"]


@dataclass
class KpiResult:
    orders: pd.DataFrame
    weekly: pd.DataFrame
    customers: pd.DataFrame
    summary: dict = field(default_factory=dict)


def _score_orders(lines: pd.DataFrame, due: pd.Series, as_of) -> pd.DataFrame:
    """One row per order due before ``as_of``, with its outcome."""
    df = lines.assign(due=due)
    df = df[df["order_no"].notna()]
    df = df.assign(
        full=df["delivered_cases"] >= df["cases"],
        some=df["delivered_cases"] > 0,
        line_otif=(df["delivered_cases"] >= df["cases"]) & (df["last_delivery"] <= df["due"]),
        unmatched=~df["known_code"] | (df["dispatch_check"] == "Quantity differs"),
    )
    o = df.groupby("order_no").agg(
        customer=("customer", "first"), lines=("row_idx", "size"),
        lines_otif=("line_otif", "sum"),
        order_date=("order_date", "min"), due=("due", "min"),
        last_delivery=("last_delivery", "max"),
        all_full=("full", "all"), any_delivered=("some", "any"),
        unmatched=("unmatched", "any"), on_hold=("on_hold", "any"),
    ).reset_index()
    o = o[~o["on_hold"] & o["due"].notna() & (o["due"] < pd.Timestamp(as_of))].copy()
    on_time = o["last_delivery"] <= o["due"]
    o["outcome"] = "Nothing delivered"
    o.loc[o["any_delivered"], "outcome"] = "Part delivered"
    o.loc[o["all_full"], "outcome"] = "Complete, but late"
    o.loc[o["all_full"] & on_time, "outcome"] = "OTIF"
    return o.drop(columns=["on_hold", "any_delivered"])


def _otif_rate(orders: pd.DataFrame) -> float:
    return round(float((orders["outcome"] == "OTIF").mean()), 3) if len(orders) else float("nan")


def service_kpis(lines: pd.DataFrame, raw_sales: pd.DataFrame, as_of, *,
                 min_orders: int = 8) -> KpiResult:
    """``lines`` are the dispatch-checked lines, ``raw_sales`` the sales list as typed."""
    scored_all = _score_orders(lines, lines["delivery_date"], as_of)
    orders = scored_all[~scored_all["unmatched"]].drop(columns="unmatched")

    complete = orders["all_full"]
    orders = orders.assign(
        # blank unless complete: a part-delivered order has no final delivery to measure
        days_late=pd.array([(workdays_between(d, x) if x > d else 0) if done else None
                            for d, x, done in zip(orders["due"], orders["last_delivery"],
                                                  complete, strict=True)], dtype="Int64"),
        lead_days=pd.array([workdays_between(o, x) if done else None for o, x, done in
                            zip(orders["order_date"], orders["last_delivery"], complete,
                                strict=True)], dtype="Int64"),
        week_due=orders["due"].map(week_start),
    ).drop(columns="all_full")

    is_otif = orders["outcome"] == "OTIF"
    weekly = (orders.assign(otif=is_otif).groupby("week_due")
              .agg(orders=("order_no", "size"), otif=("otif", "mean")).round(3).reset_index())
    customers = (orders.assign(otif=is_otif).groupby("customer")
                 .agg(orders=("order_no", "size"), otif=("otif", "mean")).round(3).reset_index())
    customers = (customers[customers["orders"] >= min_orders]
                 .sort_values(["otif", "orders"], ascending=[True, False], ignore_index=True))

    # the same KPI if the typed dates are taken at face value: text dates drop out,
    # swapped dates count as they stand
    typed = pd.Series([d if kind == "date" else pd.NaT for d, kind, _ in
                       map(parse_date_cell, raw_sales["delivery_date"])], dtype="datetime64[ns]")
    naive = _score_orders(lines, lines["row_idx"].map(typed), as_of)
    naive = naive[~naive["unmatched"]]

    lead = orders["lead_days"].dropna().astype(float)
    late = orders.loc[orders["outcome"] == "Complete, but late", "days_late"]
    counts = orders["outcome"].value_counts()
    summary = {
        "orders_scored": len(orders),
        "orders_left_out_unmatched": int(scored_all["unmatched"].sum()),
        "otif": _otif_rate(orders),
        "line_otif": round(float(orders["lines_otif"].sum() / orders["lines"].sum()), 3)
        if len(orders) else float("nan"),
        "outcomes": {k: int(counts.get(k, 0)) for k in OUTCOMES},
        "median_days_late": float(late.median()) if len(late) else None,
        "lead_days_median": float(lead.median()) if len(lead) else None,
        "lead_days_p90": round(float(lead.quantile(0.9)), 1) if len(lead) else None,
        "otif_typed_dates": _otif_rate(naive),
        "orders_scored_typed_dates": len(naive),
    }
    return KpiResult(orders=orders.sort_values(["due", "order_no"], ignore_index=True),
                     weekly=weekly, customers=customers, summary=summary)
