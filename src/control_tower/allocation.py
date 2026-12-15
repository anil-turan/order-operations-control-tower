"""Stock allocation: which open lines can actually ship?

The common spreadsheet check compares each line with the *whole* stock of its
product ("stock >= cases, so it is ready"). When several open lines share a
product, the same stock is counted once per line and readiness is overstated.

``allocate`` gives stock to open lines in delivery-date order (earliest first,
held orders last), so each case of stock is promised only once. Optionally a
key account's remaining weekly forecast is reserved first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .quality import normalise_code
from .workdays import add_workdays


@dataclass
class AllocationResult:
    lines: pd.DataFrame
    summary: dict = field(default_factory=dict)


def stock_by_code(stock: pd.DataFrame) -> pd.Series:
    s = stock.assign(code=stock["product_code"].map(normalise_code))
    return pd.to_numeric(s["stock_cases"], errors="coerce").fillna(0).groupby(s["code"]).sum()


def allocate(
    dispatch_lines: pd.DataFrame,
    stock: pd.DataFrame,
    as_of,
    *,
    reserve: pd.Series | None = None,
    due_soon_days: int = 3,
) -> AllocationResult:
    as_of = pd.Timestamp(as_of)
    on_hand = stock_by_code(stock)
    usable = on_hand.clip(lower=0)
    if reserve is not None:
        usable = (usable - reserve.reindex(usable.index).fillna(0)).clip(lower=0)

    lines = dispatch_lines[(dispatch_lines["open_cases"] > 0) & dispatch_lines["known_code"]].copy()
    lines["_no_date"] = lines["delivery_date"].isna()
    lines = lines.sort_values(["on_hold", "_no_date", "delivery_date", "order_no", "row_idx"],
                              na_position="last").drop(columns="_no_date")

    need = lines["open_cases"]
    lines["stock_on_hand"] = lines["product_code"].map(on_hand).fillna(0).astype(int)
    lines["usable_stock"] = lines["product_code"].map(usable).fillna(0).astype(int)
    lines["needed_before"] = lines.groupby("product_code")["open_cases"].cumsum() - need
    lines["allocated"] = (lines["usable_stock"] - lines["needed_before"]).clip(lower=0)
    lines["allocated"] = np.minimum(lines["allocated"], need).astype(int)
    lines["short"] = (need - lines["allocated"]).astype(int)

    lines["status_allocated"] = np.select(
        [lines["on_hold"], lines["short"] == 0, lines["allocated"] > 0],
        ["On hold", "Ready", "Part ready"], default="No stock")
    # the row-by-row check: each line compared with the whole stock
    lines["naive_ready"] = lines["stock_on_hand"] >= need

    soon = add_workdays(as_of, due_soon_days)
    lines["overdue"] = lines["delivery_date"] < as_of
    lines["due_soon"] = lines["delivery_date"].between(as_of, soon)

    active = ~lines["on_hold"]
    naive_ready = lines["naive_ready"] & active
    ready = lines["status_allocated"] == "Ready"
    summary = {
        "open_lines": int(len(lines)),
        "by_status": lines["status_allocated"].value_counts().to_dict(),
        "naive_ready": int(naive_ready.sum()),
        "allocated_ready": int(ready.sum()),
        "overstated_ready": int((naive_ready & ~ready).sum()),
        "overdue_lines": int((lines["overdue"] & active).sum()),
        "due_soon_not_ready": int((lines["due_soon"] & active & ~ready).sum()),
        "negative_stock_codes": sorted(on_hand[on_hand < 0].index.tolist()),
    }
    return AllocationResult(lines=lines.reset_index(drop=True), summary=summary)
