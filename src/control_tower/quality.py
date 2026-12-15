"""Data quality rules for a hand-typed sales list.

The checks work on raw cell values (strings, as exported from the spreadsheet),
because that is where the problems live: a date typed month-first in a UK
spreadsheet is either silently swapped (day <= 12) or left as text (day > 12).

Each rule flags rows and, where it can, suggests a fix. ``clean`` is the list
after applying confident fixes and dropping duplicate lines: this is what the
downstream steps (reconciliation, allocation, production needs) use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SLASH_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")

SEVERITY = {
    "order_no_missing": "error",
    "code_unknown": "error",
    "duplicate_line": "error",
    "delivery_before_order": "error",
    "price_missing": "error",
    "code_format": "warning",
    "cpp_mismatch": "warning",
    "total_mismatch": "warning",
    "order_date_as_text": "warning",
    "delivery_date_as_text": "warning",
    "order_date_swap_suspect": "warning",
    "delivery_date_swap_suspect": "warning",
    "order_date_outlier": "warning",
    "delivery_far_future": "warning",
    "open_no_delivery_date": "warning",
    "on_hold": "info",
}

RULE_TEXT = {
    "order_no_missing": "Order number is empty",
    "code_unknown": "Product code is not in the product master",
    "duplicate_line": "Same line appears more than once",
    "delivery_before_order": "Delivery date is before the order date",
    "price_missing": "Unit price is empty or zero",
    "code_format": "Product code typed in a non-standard format",
    "cpp_mismatch": "Cases per pallet differs from the product master",
    "total_mismatch": "Total is not cases x unit price",
    "order_date_as_text": "Order date stored as text (typed month-first)",
    "delivery_date_as_text": "Delivery date stored as text (typed month-first)",
    "order_date_swap_suspect": "Order date out of sequence; day and month look swapped",
    "delivery_date_swap_suspect": "Delivery date implausible; day and month look swapped",
    "order_date_outlier": "Order date out of sequence with neighbouring order numbers",
    "delivery_far_future": "Delivery date unusually far after the order date",
    "open_no_delivery_date": "Open line with no delivery date",
    "on_hold": "Delivery date replaced by a note (order on hold)",
}


@dataclass
class QualityResult:
    issues: pd.DataFrame
    clean: pd.DataFrame
    summary: dict = field(default_factory=dict)


def normalise_code(raw) -> str:
    """'htw- 104 ', 'HTW 104' and 'HTW104' all become 'HTW-104'."""
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return ""
    s = re.sub(r"\s+", "", str(raw)).upper()
    return re.sub(r"^([A-Z]+)-?(\d)", r"\1-\2", s)


def swap_day_month(ts: pd.Timestamp) -> pd.Timestamp | None:
    """The date you get by swapping day and month, if that is a different valid date."""
    if ts is None or pd.isna(ts) or ts.day > 12 or ts.day == ts.month:
        return None
    return pd.Timestamp(year=ts.year, month=ts.day, day=ts.month)


def parse_date_cell(raw) -> tuple[pd.Timestamp | None, str, pd.Timestamp | None]:
    """Return (date, kind, alternative).

    kind is one of 'date', 'text_date', 'note', 'empty'. For 'date' the
    alternative is the day/month swap; for 'text_date' it is the month-first
    reading of the text.
    """
    if raw is None or (not isinstance(raw, str) and pd.isna(raw)):
        return None, "empty", None
    s = str(raw).strip()
    if not s:
        return None, "empty", None
    if ISO_RE.match(s):
        ts = pd.Timestamp(s)
        return ts, "date", swap_day_month(ts)
    m = SLASH_RE.match(s)
    if m:
        a, b, y = (int(g) for g in m.groups())
        try:
            return None, "text_date", pd.Timestamp(year=y, month=a, day=b)
        except ValueError:
            return None, "note", None
    return None, "note", None


def _expected_order_dates(order_no: pd.Series, dates: pd.Series, window: int) -> pd.Series:
    """Order numbers are issued in time order, so neighbours tell you the expected date."""
    per_order = (pd.DataFrame({"order_no": order_no, "d": dates})
                 .dropna(subset=["order_no"])
                 .groupby("order_no")["d"].first().sort_index())
    days = per_order.map(lambda t: t.value / 86_400e9 if pd.notna(t) else np.nan)
    med = days.rolling(window, center=True, min_periods=max(3, window // 3)).median()
    exp = pd.to_datetime(med * 86_400e9).dt.normalize()
    return order_no.map(exp)


def check_sales_list(
    raw: pd.DataFrame,
    products: pd.DataFrame,
    *,
    order_date_tolerance_days: int = 10,
    max_lead_days: int = 30,
    sequence_window: int = 15,
) -> QualityResult:
    df = raw.reset_index(drop=True).copy()
    n = len(df)
    master = products.set_index("product_code")
    found: list[dict] = []

    def flag(mask, rule, detail=None, fix=None):
        idx = np.flatnonzero(np.asarray(mask, dtype=bool))
        for i in idx:
            found.append({
                "row_idx": int(i),
                "rule": rule,
                "detail": (detail[i] if detail is not None else RULE_TEXT[rule]),
                "suggested_fix": ("" if fix is None or fix[i] is None else str(fix[i])),
            })

    # --- identifiers and codes
    order_no = pd.to_numeric(df["order_no"], errors="coerce")
    flag(order_no.isna(), "order_no_missing")

    code_raw = df["product_code"].astype(object).where(df["product_code"].notna(), "")
    code = code_raw.map(normalise_code)
    flag((code_raw.astype(str) != code) & (code != ""), "code_format",
         fix=code.tolist())
    known = code.isin(master.index)
    flag(~known, "code_unknown")

    # --- quantities and money
    cases = pd.to_numeric(df["cases"], errors="coerce")
    cpp_typed = pd.to_numeric(df["case_per_pallet"], errors="coerce")
    cpp_master = code.map(master["case_per_pallet"])
    cpp_bad = known & (cpp_typed != cpp_master)
    flag(cpp_bad, "cpp_mismatch",
         detail=[f"Typed {t:g}, master {m:g}" if b else "" for t, m, b in
                 zip(cpp_typed, cpp_master.fillna(0), cpp_bad, strict=True)],
         fix=[f"{m:g}" if b else None for m, b in zip(cpp_master.fillna(0), cpp_bad, strict=True)])

    price = pd.to_numeric(df["unit_price"], errors="coerce")
    total = pd.to_numeric(df["total"], errors="coerce")
    price_missing = price.isna() | (price <= 0)
    flag(price_missing, "price_missing")
    expected_total = (cases * price).round(2)
    total_bad = ~price_missing & ((total - expected_total).abs() > 0.011)
    flag(total_bad, "total_mismatch",
         fix=[f"{v:.2f}" if b else None for v, b in zip(expected_total, total_bad, strict=True)])

    # --- duplicates
    key = pd.DataFrame({"o": df["order_no"].astype(str), "c": code, "q": cases, "p": price,
                        "r": df["customer_ref"].astype(str), "d": df["delivery_date"].astype(str),
                        "cu": df["customer"].astype(str)})
    dup = key.duplicated(keep="first")
    flag(dup, "duplicate_line")

    # --- order date
    od = [parse_date_cell(v) for v in df["order_date"]]
    od_date = pd.Series([d for d, _, _ in od], dtype="datetime64[ns]")
    od_kind = [k for _, k, _ in od]
    od_alt = [a for _, _, a in od]
    od_text = pd.Series([k == "text_date" for k in od_kind])
    flag(od_text, "order_date_as_text", fix=[a.date() if a is not None else None for a in od_alt])

    expected = _expected_order_dates(order_no, od_date, sequence_window)
    tol = pd.Timedelta(days=order_date_tolerance_days)
    od_best = od_date.copy()
    od_best[od_text] = pd.Series(od_alt, dtype="datetime64[ns]")[od_text]
    swap_fix, outlier = [None] * n, [False] * n
    for i in range(n):
        d, e, alt = od_date.iloc[i], expected.iloc[i], od_alt[i]
        if od_kind[i] != "date" or pd.isna(e) or abs(d - e) <= tol:
            continue
        if alt is not None and abs(alt - e) <= tol:
            swap_fix[i] = alt
            od_best.iloc[i] = alt
        else:
            outlier[i] = True
    flag([f is not None for f in swap_fix], "order_date_swap_suspect",
         fix=[f.date() if f is not None else None for f in swap_fix])
    flag(outlier, "order_date_outlier",
         detail=[f"Expected around {e.date()}" if o else "" for e, o in
                 zip(expected, outlier, strict=True)])

    # --- delivery date
    dd = [parse_date_cell(v) for v in df["delivery_date"]]
    dd_date = pd.Series([d for d, _, _ in dd], dtype="datetime64[ns]")
    dd_kind = [k for _, k, _ in dd]
    dd_alt = [a for _, _, a in dd]
    status = df["status"].astype(str).str.strip().str.title()
    dd_best = dd_date.copy()
    lead_ok = lambda d, o: 0 <= (d - o).days <= max_lead_days  # noqa: E731

    on_hold = pd.Series([k == "note" for k in dd_kind])
    flag(on_hold, "on_hold",
         detail=[f"Note: {v}" if h else ""
                 for v, h in zip(df["delivery_date"], on_hold, strict=True)])
    flag(pd.Series([k == "empty" for k in dd_kind]) & (status == "Open"), "open_no_delivery_date")

    as_text, swap, before, far = ([False] * n for _ in range(4))
    fixes = [None] * n
    for i in range(n):
        o = od_best.iloc[i]
        if dd_kind[i] == "text_date":
            as_text[i] = True
            fixes[i] = dd_alt[i]
            dd_best.iloc[i] = dd_alt[i]
            continue
        if dd_kind[i] != "date" or pd.isna(o):
            continue
        d, alt = dd_date.iloc[i], dd_alt[i]
        if lead_ok(d, o):
            continue
        if alt is not None and lead_ok(alt, o):
            swap[i] = True
            fixes[i] = alt
            dd_best.iloc[i] = alt
        elif d < o:
            before[i] = True
        else:
            far[i] = True
    flag(as_text, "delivery_date_as_text", fix=[f.date() if f is not None else None for f in fixes])
    flag(swap, "delivery_date_swap_suspect",
         fix=[f.date() if f is not None else None for f in fixes])
    flag(before, "delivery_before_order")
    flag(far, "delivery_far_future")

    # --- issue table
    issues = pd.DataFrame(found, columns=["row_idx", "rule", "detail", "suggested_fix"])
    issues["severity"] = issues["rule"].map(SEVERITY)
    issues["excel_row"] = issues["row_idx"] + 2
    issues["order_no"] = df["order_no"].reindex(issues["row_idx"]).to_numpy()
    issues["product_code"] = df["product_code"].reindex(issues["row_idx"]).to_numpy()
    issues = issues[["excel_row", "row_idx", "order_no", "product_code", "severity", "rule",
                     "detail", "suggested_fix"]]
    issues = issues.sort_values(["row_idx", "rule"]).reset_index(drop=True)

    # --- clean list for downstream steps
    clean = pd.DataFrame({
        "row_idx": np.arange(n),
        "order_no": order_no.astype("Int64"),
        "customer": df["customer"],
        "rep": df["rep"],
        "product_code": code,
        "known_code": known,
        "cases": cases.fillna(0).astype(int),
        "case_per_pallet": cpp_master.fillna(cpp_typed),
        "unit_price": price,
        "status": status,
        "order_date": od_best,
        "delivery_date": dd_best,
        "on_hold": on_hold,
        "hold_note": df["delivery_date"].where(on_hold, ""),
        "is_duplicate": dup,
    })

    real = issues[issues["severity"] != "info"]
    summary = {
        "lines": n,
        "lines_with_issue": int(real["row_idx"].nunique()),
        "pct_lines_with_issue": round(100 * real["row_idx"].nunique() / max(n, 1), 1),
        "lines_on_hold": int(on_hold.sum()),
        "by_rule": issues["rule"].value_counts().to_dict(),
    }
    return QualityResult(issues=issues, clean=clean, summary=summary)
