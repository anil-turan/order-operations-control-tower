"""Reconcile the sales list with what really happened.

* Dispatch check: sales list lines against the delivery-note export.
  A line can be delivered but still marked Open (demand is overstated), or
  marked Done with no delivery note (something may not have shipped).
* Board check: the team's order tracking board against the sales list,
  at order level: orders missing from the board, stale statuses, and board
  items with no order behind them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .quality import normalise_code

DISPATCH_ACTION = {
    "Delivered, still Open": "Mark Done",
    "Done, no delivery note": "Check with warehouse",
    "Quantity differs": "Check the ordered quantity",
    "Part delivered": "Keep open for the balance",
    "Open": "",
    "Done": "",
}


@dataclass
class DispatchResult:
    lines: pd.DataFrame
    unmatched_notes: pd.DataFrame
    summary: dict = field(default_factory=dict)


def reconcile_dispatch(clean: pd.DataFrame, notes: pd.DataFrame) -> DispatchResult:
    n = notes.copy()
    n["code"] = n["product_code"].map(normalise_code)
    n["so"] = pd.to_numeric(n["so_number"], errors="coerce").astype("Int64")
    n["delivery_date"] = pd.to_datetime(n["delivery_date"])
    agg = (n.groupby(["so", "code"])
           .agg(delivered_cases=("qty_delivered", "sum"), last_delivery=("delivery_date", "max"),
                delivery_notes=("delivery_note", lambda s: ", ".join(sorted(set(s)))))
           .reset_index())

    lines = clean[~clean["is_duplicate"]].copy()
    lines = lines.merge(agg, how="left", left_on=["order_no", "product_code"],
                        right_on=["so", "code"]).drop(columns=["so", "code"])
    lines["delivered_cases"] = lines["delivered_cases"].fillna(0).astype(int)
    lines["delivery_notes"] = lines["delivery_notes"].fillna("")

    done = lines["status"] == "Done"
    full = lines["delivered_cases"] >= lines["cases"]
    some = lines["delivered_cases"] > 0
    qty_differs = lines["delivered_cases"] != lines["cases"]
    lines["dispatch_check"] = np.select(
        [~done & full, done & ~some, done & qty_differs, ~done & some, done],
        ["Delivered, still Open", "Done, no delivery note", "Quantity differs", "Part delivered",
         "Done"],
        default="Open",
    )
    lines["action"] = lines["dispatch_check"].map(DISPATCH_ACTION)
    # what is really still to ship: a Done line with a delivery note is closed;
    # otherwise ordered minus delivered, whatever the status says
    lines["open_cases"] = np.where(done & some, 0,
                                   (lines["cases"] - lines["delivered_cases"]).clip(lower=0))

    with_no = lines.dropna(subset=["order_no"])
    keys = set(zip(with_no["order_no"].astype(int), with_no["product_code"], strict=True))
    unmatched = agg[[(int(s), c) not in keys for s, c in zip(agg["so"], agg["code"], strict=True)]]

    stale = lines["dispatch_check"] == "Delivered, still Open"
    summary = {
        "lines_checked": len(lines),
        "by_check": lines["dispatch_check"].value_counts().to_dict(),
        "delivered_still_open_lines": int(stale.sum()),
        "delivered_still_open_cases": int(lines.loc[stale, "cases"].sum()),
        "done_no_note_lines": int((lines["dispatch_check"] == "Done, no delivery note").sum()),
        "quantity_differs_lines": int((lines["dispatch_check"] == "Quantity differs").sum()),
        "unmatched_note_lines": len(unmatched),
        "latest_note_date": n["delivery_date"].max().strftime("%Y-%m-%d") if len(n) else None,
    }
    return DispatchResult(lines=lines, unmatched_notes=unmatched.reset_index(drop=True),
                          summary=summary)


def reconcile_board(dispatch_lines: pd.DataFrame, board: pd.DataFrame) -> dict:
    """Order-level comparison. The truth for status is the delivery notes."""
    lines = dispatch_lines.dropna(subset=["order_no"])
    orders = (lines.groupby("order_no")
              .agg(customer=("customer", "first"), lines=("row_idx", "size"),
                   open_lines=("open_cases", lambda s: int((s > 0).sum())),
                   delivery_date=("delivery_date", "min"))
              .reset_index())
    orders["actual_status"] = np.where(orders["open_lines"] == 0, "Done", "Open")

    b = board.copy()
    b["order_no"] = pd.to_numeric(b["order_no"], errors="coerce").astype("Int64")
    b["board_status"] = b["status"].astype(str).str.strip().str.title()
    m = orders.merge(b[["item_id", "order_no", "board_status"]], on="order_no", how="outer",
                     indicator=True)

    missing = m[m["_merge"] == "left_only"].drop(columns=["_merge", "item_id", "board_status"])
    board_only = m[m["_merge"] == "right_only"][["item_id", "order_no", "board_status"]]
    both = m[m["_merge"] == "both"]
    stale = both[both["board_status"] != both["actual_status"]].drop(columns="_merge")

    summary = {
        "orders_in_list": len(orders),
        "board_items": len(b),
        "missing_on_board": len(missing),
        "missing_on_board_open": int((missing["actual_status"] == "Open").sum()),
        "stale_status": len(stale),
        "board_only": len(board_only),
    }
    return {"missing": missing.reset_index(drop=True), "stale": stale.reset_index(drop=True),
            "board_only": board_only.reset_index(drop=True), "summary": summary}
