"""Synthetic data for a fictional B2B paper-products distributor.

The generator first builds the *true* state of the business (orders, deliveries,
stock, a key account's forecast and orders, production plan). It then builds the
*observed* files the operations team actually works from: a hand-typed sales list
and a tracking board, with realistic data-entry problems injected at known rates.

Every injected problem is written to a ground-truth table, so the checks in
``quality.py`` and ``reconcile.py`` can be scored for recall and precision.
All company, customer, person and product names are fictional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .workdays import add_workdays, week_start


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    start: str = "2025-09-01"
    as_of: str = "2025-11-20"  # report date, a Thursday
    n_customers: int = 60
    orders_per_day: float = 6.0
    key_account_products: int = 24
    forecast_weeks: int = 26
    # data-entry problems in the observed sales list
    rate_delivery_date_swap: float = 0.20  # order typed M/D into a D/M (UK) spreadsheet
    rate_order_date_swap: float = 0.03
    rate_code_format: float = 0.05
    rate_cpp_typo: float = 0.03
    rate_duplicate: float = 0.012
    rate_price_missing: float = 0.01
    rate_total_mismatch: float = 0.01
    rate_unknown_code: float = 0.005
    rate_order_no_missing: float = 0.003
    rate_qty_typo: float = 0.015  # plausible but wrong quantity: no rule can see it
    rate_on_hold: float = 0.05
    # status drift
    stale_open_recent: float = 0.20  # delivered in the last 8 working days, still Open
    stale_open_old: float = 0.015
    rate_done_no_delivery: float = 0.08  # orders marked Done that never shipped
    rate_board_missing: float = 0.12
    rate_board_stale: float = 0.06
    rate_cancelled: float = 0.01


FAMILIES = [
    # prefix, family, n products, pack sizes, cases per pallet options, price range (GBP/case)
    ("TIS", "Toilet tissue", 30, ["4X10", "9X4", "12X6", "12X10", "36X1"], [32, 36, 44, 52, 64, 72],
     (3.5, 9.0)),
    ("KTR", "Kitchen roll", 18, ["2X12", "3X8", "12X2", "6X4"], [16, 22, 26, 28, 45], (4.0, 10.0)),
    ("HTW", "Hand towel", 22, ["C-FOLD 1X24", "Z-FOLD 1X20", "V-FOLD 1X15", "ROLL 6X150M"],
     [54, 66, 70, 75, 80], (6.0, 14.0)),
    ("CFD", "Centrefeed roll", 20, ["6X150M", "6X300M", "2X400M"], [63, 77, 88, 96, 108],
     (8.0, 16.0)),
    ("NAP", "Napkin", 18, ["33CM 1X2000", "40CM 1X1000", "24CM 1X3000"], [34, 38, 46, 55],
     (7.0, 15.0)),
    ("HYG", "Hygiene roll", 12, ["50CM 9X40M", "60CM 6X50M"], [27, 39, 48], (9.0, 18.0)),
]
VARIANTS = ["WHITE", "RECYCLED", "FSC", "EMBOSSED", "QUILTED", "BLUE", "NATURAL", "ECO"]

NAME_A = ["Ashby", "Brookvale", "Carrow", "Denholm", "Elmstead", "Fairhaven", "Glenmoor",
          "Hartwell", "Ivydale", "Juniper", "Kestrel", "Larkspur", "Marlowe", "Northcote",
          "Oakhurst", "Pemberly", "Quayview", "Redbrook", "Stanwell", "Thornleigh", "Upwood",
          "Valewood", "Westcombe", "Yardell", "Alderly", "Birchmere", "Coldharbour", "Dunmore"]
NAME_B = ["Foods Ltd", "Catering Supplies", "Hygiene Ltd", "Wholesale Ltd", "Packaging Ltd",
          "Facilities Ltd", "Cash and Carry", "Retail Group", "Janitorial Ltd", "Hospitality Ltd"]
REPS = ["J. Ashworth", "P. Mensah", "R. Kaur", "T. Doyle", "S. Novak", "M. Ellis"]
KEY_ACCOUNT = "Meridian Wholesale (key account)"
HOLD_NOTES = {"awaiting payment": 0.7, "awaiting delivery date": 0.3}


# ----------------------------------------------------------------------------- master data
def _make_products(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for prefix, family, n, packs, cpps, (lo, hi) in FAMILIES:
        for i in range(n):
            ply = int(rng.choice([1, 2, 3], p=[0.2, 0.55, 0.25]))
            name = f"{family.upper()} {ply}PLY {rng.choice(packs)} {rng.choice(VARIANTS)}"
            rows.append({
                "product_code": f"{prefix}-{101 + i}",
                "description": name,
                "family": family,
                "case_per_pallet": int(rng.choice(cpps)),
                "base_price": round(float(rng.uniform(lo, hi)), 2),
            })
    products = pd.DataFrame(rows)
    # popularity: a long tail, like most product ranges
    pop = 1.0 / np.arange(1, len(products) + 1) ** 0.8
    products["popularity"] = rng.permutation(pop / pop.sum())
    return products


def _make_customers(rng: np.random.Generator, cfg: GeneratorConfig) -> pd.DataFrame:
    combos = [f"{a} {b}" for a in NAME_A for b in NAME_B]
    names = rng.choice(combos, size=cfg.n_customers, replace=False)
    weight = 1.0 / np.arange(1, cfg.n_customers + 1) ** 0.9
    return pd.DataFrame({
        "customer": names,
        "rep": rng.choice(REPS, size=cfg.n_customers),
        "weight": weight / weight.sum(),
        "discount": rng.uniform(0.85, 1.05, size=cfg.n_customers).round(3),
    })


# ----------------------------------------------------------------------------- true orders
def _make_orders(rng, cfg, products, customers) -> pd.DataFrame:
    days = pd.bdate_range(cfg.start, cfg.as_of)
    pref = {
        c: rng.choice(len(products), size=int(rng.integers(5, 16)), replace=False,
                      p=products["popularity"].to_numpy())
        for c in range(len(customers))
    }
    rows, order_no, cancelled = [], 14001, []
    for d in days:
        n_orders = rng.poisson(cfg.orders_per_day * (1.25 if d.weekday() == 0 else 1.0))
        for _ in range(n_orders):
            if rng.random() < cfg.rate_cancelled:  # number used, order later cancelled
                cancelled.append((order_no, d))
                order_no += 1
                continue
            c = int(rng.choice(len(customers), p=customers["weight"].to_numpy()))
            order_date = add_workdays(d, -int(rng.choice([0, 0, 0, 1, 2])))
            prods = rng.choice(pref[c], size=min(1 + rng.poisson(2.9), len(pref[c]), 10),
                               replace=False)
            hold = rng.random() < cfg.rate_on_hold
            hold_note = rng.choice(list(HOLD_NOTES), p=list(HOLD_NOTES.values())) if hold else ""
            lead = int(rng.choice([2, 3, 4, 5, 5, 7, 10, 10, 15]))
            due = pd.NaT if hold else add_workdays(order_date, lead)
            ref = f"PO{rng.integers(100000, 999999)}" if rng.random() < 0.8 else ""
            for p in prods:
                prod = products.iloc[int(p)]
                cpp = int(prod["case_per_pallet"])
                if rng.random() < 0.6:  # full pallets
                    cases = cpp * int(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20]))
                else:
                    cases = int(rng.integers(max(1, cpp // 4), cpp * 3))
                price = prod["base_price"] * customers.at[c, "discount"] * rng.uniform(0.97, 1.03)
                rows.append({
                    "order_no": order_no,
                    "customer": customers.at[c, "customer"],
                    "rep": customers.at[c, "rep"],
                    "product_code": prod["product_code"],
                    "cases": cases,
                    "case_per_pallet": cpp,
                    "unit_price": round(float(price), 2),
                    "customer_ref": ref,
                    "order_date": order_date,
                    "entry_date": d,
                    "requested_date": due,
                    "hold_note": hold_note,
                })
            order_no += 1
    orders = pd.DataFrame(rows)
    orders.attrs["cancelled"] = cancelled
    return orders


def _simulate_fulfilment(rng, cfg, orders: pd.DataFrame, as_of) -> pd.DataFrame:
    """Decide, per order and line, what was really delivered and when."""
    o = orders.copy()
    o["delivered_cases"] = 0
    o["delivery_date"] = pd.NaT
    for idx in o.groupby("order_no").groups.values():
        first = o.loc[idx[0]]
        if first["hold_note"]:
            # some held orders get paid / dated and go out later
            if first["order_date"] <= add_workdays(as_of, -15) and rng.random() < 0.4:
                when = add_workdays(first["order_date"], int(rng.integers(8, 18)))
            else:
                continue
        else:
            due = first["requested_date"]
            if due > as_of:
                if rng.random() >= 0.05:  # not due yet; a few go early
                    continue
                span = max((as_of - first["order_date"]).days, 0)
                when = add_workdays(
                    first["order_date"] + pd.Timedelta(days=int(rng.integers(0, span + 1))), 0)
            else:
                late = rng.random() < 0.1  # stock or transport problem
                delay = (int(rng.integers(4, 20)) if late
                         else int(rng.choice([0] * 7 + [-1, 1, 1, 2, 3])))
                when = max(add_workdays(due, delay), first["order_date"])
        if when > as_of:
            continue
        for i in idx:
            r = rng.random()
            when_i = when
            if r < 0.04:  # short-shipped, goes later as a backorder
                when_i = add_workdays(when, int(rng.integers(3, 20)))
                if when_i > as_of:
                    continue
            qty = o.at[i, "cases"]
            if 0.04 <= r < 0.07:  # part delivery; the balance stays open
                qty = max(1, int(qty * rng.uniform(0.5, 0.9)))
            o.at[i, "delivered_cases"] = qty
            o.at[i, "delivery_date"] = when_i
    o["fully_delivered"] = o["delivered_cases"] >= o["cases"]
    # a held order that shipped got a real date in the end
    released = (o["hold_note"] != "") & o["delivery_date"].notna()
    o.loc[released, "requested_date"] = o.loc[released, "delivery_date"]
    o.loc[released, "hold_note"] = ""
    return o


def _make_delivery_notes(rng, lines: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    d = lines[lines["delivered_cases"] > 0].copy()
    d = d.sort_values(["delivery_date", "order_no"]).reset_index(drop=True)
    keys = d[["order_no", "delivery_date"]].drop_duplicates().reset_index(drop=True)
    keys["delivery_note"] = [f"DN{50001 + i}" for i in range(len(keys))]
    keys["invoice_ref"] = [f"INV{70001 + i}" for i in range(len(keys))]
    d = d.merge(keys, on=["order_no", "delivery_date"])
    d = d.merge(products[["product_code", "description"]], on="product_code")
    out = pd.DataFrame({
        "delivery_note": d["delivery_note"],
        "invoice_ref": d["invoice_ref"],
        "invoice_date": d["delivery_date"].dt.strftime("%Y-%m-%d"),
        "customer_ref": d["customer_ref"],
        "customer": d["customer"],
        "delivery_date": d["delivery_date"].dt.strftime("%Y-%m-%d"),
        "so_number": d["order_no"],
        "product_code": d["product_code"],
        "description": d["description"],
        "qty_delivered": d["delivered_cases"],
    })
    return out


# ----------------------------------------------------------------------------- key account
def _make_key_account(rng, cfg, products, as_of):
    tissue = products[products["family"].isin(["Toilet tissue", "Kitchen roll"])]
    w = np.sqrt(tissue["popularity"].to_numpy())
    pick = rng.choice(len(tissue), size=cfg.key_account_products, replace=False, p=w / w.sum())
    chosen = tissue.iloc[np.sort(pick)]
    this_week = week_start(as_of)
    weeks = [this_week - pd.Timedelta(weeks=k) for k in range(cfg.forecast_weeks - 1, -1, -1)]
    fc_rows, ord_rows = [], []
    for _, p in chosen.iterrows():
        base = float(rng.lognormal(np.log(7), 0.6))
        bias = float(rng.normal(0.05, 0.12))  # some products are over-forecast, some under
        for w_i, w in enumerate(weeks):
            season = 1 + 0.12 * np.sin(2 * np.pi * w_i / 13)
            fc = max(0, round(base * season * rng.uniform(0.85, 1.15)))
            fc_rows.append({"week_start": w.strftime("%Y-%m-%d"),
                            "product_code": p["product_code"], "forecast_pallets": fc})
            actual = max(0.0, fc * (1 - bias) * rng.lognormal(0, 0.18))
            split = rng.dirichlet(np.ones(5) * 3) * actual
            for k in range(5):
                day = w + pd.Timedelta(days=k)
                if day > as_of:
                    break
                ordered = int(round(split[k]))
                if ordered == 0:
                    continue
                delivered = (ordered if rng.random() > 0.08
                             else int(ordered * rng.uniform(0.7, 0.95)))
                ord_rows.append({"date": day.strftime("%Y-%m-%d"),
                                 "product_code": p["product_code"],
                                 "ordered_pallets": ordered, "delivered_pallets": delivered})
    return pd.DataFrame(fc_rows), pd.DataFrame(ord_rows)


# ----------------------------------------------------------------------------- stock and plan
def _make_stock(rng, products, lines, ka_fc, ka_orders, as_of) -> pd.DataFrame:
    open_mask = (lines["hold_note"] == "") & ~lines["fully_delivered"]
    open_cases = (lines.loc[open_mask, "cases"] - lines.loc[open_mask, "delivered_cases"])
    demand = open_cases.groupby(lines.loc[open_mask, "product_code"]).sum()
    wk = week_start(as_of).strftime("%Y-%m-%d")
    fc = ka_fc[ka_fc["week_start"] == wk].set_index("product_code")["forecast_pallets"]
    cpp = products.set_index("product_code")["case_per_pallet"]
    ka_cases = (fc * cpp.reindex(fc.index)).fillna(0)
    rows = []
    for _, p in products.iterrows():
        code = p["product_code"]
        need = float(demand.get(code, 0) + ka_cases.get(code, 0))
        r = rng.random()
        if need == 0:
            qty = int(rng.integers(0, 12)) * p["case_per_pallet"] if r < 0.7 else 0
        elif r < 0.35:
            qty = int(need * rng.uniform(0.0, 0.8))
        elif r < 0.9:
            qty = int(need * rng.uniform(1.2, 3.0))
        else:
            qty = 0
        rows.append({"product_code": code, "description": p["description"], "stock_cases": qty})
    stock = pd.DataFrame(rows)
    # an ERP quirk: a few codes show negative stock (booked out before booked in)
    neg = rng.choice(len(stock), size=3, replace=False)
    stock.loc[neg, "stock_cases"] = -rng.integers(5, 60, size=3)
    return stock


def _make_production_plan(rng, products, lines, stock, as_of) -> pd.DataFrame:
    open_mask = (lines["hold_note"] == "") & ~lines["fully_delivered"]
    demand = (lines.loc[open_mask, "cases"] - lines.loc[open_mask, "delivered_cases"]).groupby(
        lines.loc[open_mask, "product_code"]).sum()
    st = stock.set_index("product_code")["stock_cases"].clip(lower=0)
    short = (demand - st.reindex(demand.index).fillna(0))
    short = short[short > 0]
    cpp = products.set_index("product_code")["case_per_pallet"]
    rows = []
    for code, gap in short.items():
        if rng.random() > 0.7:  # not every shortage is on the plan yet
            continue
        pallets = max(1, int(np.ceil(gap / cpp[code] * rng.uniform(0.6, 1.4))))
        planned = add_workdays(as_of, int(rng.integers(0, 9)))
        rows.append({"product_code": code, "wo_pallets": pallets,
                     "planned_date": planned.strftime("%Y-%m-%d"),
                     "ready_date": add_workdays(planned, int(rng.integers(1, 3)))
                     .strftime("%Y-%m-%d")})
    for code in rng.choice(products["product_code"], size=4, replace=False):
        planned = add_workdays(as_of, int(rng.integers(0, 9)))
        rows.append({"product_code": code, "wo_pallets": int(rng.integers(2, 20)),
                     "planned_date": planned.strftime("%Y-%m-%d"),
                     "ready_date": add_workdays(planned, 1).strftime("%Y-%m-%d")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- observed files
def _typed_month_first(d: pd.Timestamp) -> str | None:
    """What a UK spreadsheet stores when someone types a date month-first.

    Day <= 12: it silently becomes another valid date (day and month swapped).
    Day > 12: it is not a valid UK date, so it stays as text like '10/25/2025'.
    Day == month: nothing changes. Returns None in that case.
    """
    if d.day == d.month:
        return None
    if d.day <= 12:
        return pd.Timestamp(year=d.year, month=d.day, day=d.month).strftime("%Y-%m-%d")
    return f"{d.month:02d}/{d.day:02d}/{d.year}"


def _make_sales_list(rng, cfg, lines: pd.DataFrame, products: pd.DataFrame, as_of):
    lines = lines.sort_values(["order_no", "product_code"]).reset_index(drop=True)
    n = len(lines)
    issues: list[list[str]] = [[] for _ in range(n)]

    # status as the team would have it
    status = np.where(lines["fully_delivered"], "Done", "Open").astype(object)
    recent = add_workdays(as_of, -8)
    for idx in lines.groupby("order_no").groups.values():
        idx = list(idx)
        grp = lines.loc[idx]
        if grp["fully_delivered"].all():
            is_recent = grp["delivery_date"].max() >= recent
            p = cfg.stale_open_recent if is_recent else cfg.stale_open_old
            if rng.random() < p:
                status[idx] = "Open"
                for i in idx:
                    issues[i].append("delivered_still_open")
        elif (grp["delivered_cases"] == 0).all() and grp["hold_note"].iloc[0] == "":
            due = grp["requested_date"].iloc[0]
            if due <= add_workdays(as_of, 5) and rng.random() < cfg.rate_done_no_delivery:
                status[idx] = "Done"
                for i in idx:
                    issues[i].append("done_not_delivered")

    order_date = lines["order_date"].dt.strftime("%Y-%m-%d").astype(object)
    delivery = lines["requested_date"].dt.strftime("%Y-%m-%d").astype(object)
    held = lines["hold_note"] != ""
    delivery[held] = lines.loc[held, "hold_note"]

    for idx in lines.groupby("order_no").groups.values():
        idx = list(idx)
        first = lines.loc[idx[0]]
        if not first["hold_note"] and rng.random() < cfg.rate_delivery_date_swap:
            typed = _typed_month_first(first["requested_date"])
            if typed is not None:
                for i in idx:
                    delivery[i] = typed
                    issues[i].append("delivery_date_swap")
        if rng.random() < cfg.rate_order_date_swap:
            typed = _typed_month_first(first["order_date"])
            if typed is not None:
                for i in idx:
                    order_date[i] = typed
                    issues[i].append("order_date_swap")

    code = lines["product_code"].astype(object).copy()
    cpp = lines["case_per_pallet"].astype(int).copy()
    price = lines["unit_price"].astype(float).copy()
    cases = lines["cases"].astype(int).copy()
    order_no_col = lines["order_no"].astype(str).astype(object)
    cpp_options = sorted({c for f in FAMILIES for c in f[4]})
    for i in range(n):
        c = code[i]
        if rng.random() < cfg.rate_unknown_code:
            code[i] = f"{c.split('-')[0]}-{int(rng.integers(300, 400))}"  # old / mistyped code
            issues[i].append("unknown_code")
        elif rng.random() < cfg.rate_code_format:
            prefix, num = c.split("-")
            code[i] = str(rng.choice([f"{prefix}- {num}", c.lower(), f"{c} ", f"{prefix} {num}"]))
            issues[i].append("code_format")
        if rng.random() < cfg.rate_cpp_typo:
            choices = [v for v in cpp_options if v != cpp[i]] + [cpp[i] + 1, cpp[i] - 2]
            wrong = int(rng.choice(choices))
            cpp[i] = wrong
            issues[i].append("cpp_typo")
        if rng.random() < cfg.rate_qty_typo:
            q = str(cases[i])
            if len(q) >= 2 and q[0] != q[1]:
                typo = q[1] + q[0] + q[2:]  # transposed digits: 120 -> 210
            else:
                typo = q + "0"  # extra zero
            cases[i] = int(typo)
            issues[i].append("cases_typo")
    total = (cases * price).round(2)  # the sheet's formula column
    for i in range(n):
        if rng.random() < cfg.rate_price_missing:
            price[i], total[i] = 0.0, 0.0
            issues[i].append("price_missing")
        elif rng.random() < cfg.rate_total_mismatch:
            total[i] = round(total[i] + float(rng.choice([-1, 1])) * float(rng.uniform(10, 500)), 2)
            issues[i].append("total_mismatch")
        if rng.random() < cfg.rate_order_no_missing:
            order_no_col[i] = ""
            issues[i].append("order_no_missing")

    observed = pd.DataFrame({
        "order_no": order_no_col,
        "customer": lines["customer"],
        "product_code": code,
        "cases": cases,
        "case_per_pallet": cpp,
        "pallets": (cases / cpp).round(2),
        "unit_price": price.round(2),
        "total": total,
        "customer_ref": lines["customer_ref"],
        "status": status,
        "order_date": order_date,
        "delivery_date": delivery,
        "rep": lines["rep"],
    })
    observed["_issues"] = [";".join(x) for x in issues]

    # duplicated lines (pasted twice)
    dup_idx = np.flatnonzero(rng.random(n) < cfg.rate_duplicate)
    pieces, last = [], 0
    for i in dup_idx:
        pieces.append(observed.iloc[last:i + 1])
        copy = observed.iloc[[i]].copy()
        copy["_issues"] = ";".join(filter(None, [copy["_issues"].iloc[0], "duplicate_line"]))
        pieces.append(copy)
        last = i + 1
    pieces.append(observed.iloc[last:])
    observed = pd.concat(pieces, ignore_index=True)

    truth = (observed["_issues"].str.split(";").explode().rename("issue_type").reset_index()
             .rename(columns={"index": "row_idx"}))
    truth = truth[truth["issue_type"] != ""].reset_index(drop=True)
    return observed.drop(columns="_issues"), truth


def _make_board(rng, cfg, lines: pd.DataFrame, cancelled, as_of):
    orders = lines.groupby("order_no").agg(
        customer=("customer", "first"),
        requested_date=("requested_date", "first"),
        done=("fully_delivered", "all"),
        entry_date=("entry_date", "first"),
    ).reset_index()
    rows, truth = [], []
    recent = add_workdays(as_of, -10)
    for _, o in orders.iterrows():
        p_missing = cfg.rate_board_missing * (1.8 if o["entry_date"] >= recent else 0.8)
        if rng.random() < p_missing:
            truth.append({"order_no": o["order_no"], "issue_type": "missing_on_board"})
            continue
        st = "Done" if o["done"] else "Open"
        if o["done"] and rng.random() < cfg.rate_board_stale:
            st = "Open"
            truth.append({"order_no": o["order_no"], "issue_type": "stale_on_board"})
        rd = o["requested_date"]
        rows.append({"order_no": o["order_no"], "customer": o["customer"],
                     "delivery_date": rd.strftime("%Y-%m-%d") if pd.notna(rd) else "",
                     "status": st})
    for order_no, _entry_date in cancelled:
        rows.append({"order_no": order_no, "customer": "", "delivery_date": "", "status": "Open"})
        truth.append({"order_no": order_no, "issue_type": "board_only"})
    board = pd.DataFrame(rows).sort_values("order_no").reset_index(drop=True)
    board.insert(0, "item_id", [f"B{1001 + i}" for i in range(len(board))])
    return board, pd.DataFrame(truth)


# ----------------------------------------------------------------------------- entry point
def generate(cfg: GeneratorConfig | None = None) -> dict[str, pd.DataFrame]:
    """Build every input file plus ground-truth tables. Deterministic for a given seed."""
    cfg = cfg or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    as_of = pd.Timestamp(cfg.as_of)

    products = _make_products(rng)
    customers = _make_customers(rng, cfg)
    orders = _make_orders(rng, cfg, products, customers)
    cancelled = orders.attrs.pop("cancelled")
    lines = _simulate_fulfilment(rng, cfg, orders, as_of)
    delivery_notes = _make_delivery_notes(rng, lines, products)
    ka_fc, ka_orders = _make_key_account(rng, cfg, products, as_of)
    stock = _make_stock(rng, products, lines, ka_fc, ka_orders, as_of)
    plan = _make_production_plan(rng, products, lines, stock, as_of)
    sales_list, issues_truth = _make_sales_list(rng, cfg, lines, products, as_of)
    board, board_truth = _make_board(rng, cfg, lines, cancelled, as_of)

    return {
        "products": products[["product_code", "description", "family", "case_per_pallet"]],
        "customers": customers[["customer", "rep"]],
        "sales_list": sales_list,
        "delivery_notes": delivery_notes,
        "stock": stock,
        "production_plan": plan,
        "key_account_forecast": ka_fc,
        "key_account_orders": ka_orders,
        "tracking_board": board,
        "truth/sales_list_issues": issues_truth,
        "truth/board_issues": board_truth,
    }


def write_dataset(data: dict[str, pd.DataFrame], out_dir) -> None:
    from pathlib import Path

    out = Path(out_dir)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    for name, df in data.items():
        df.to_csv(out / f"{name}.csv", index=False)
