import pandas as pd
import pytest

from control_tower import generator as g
from control_tower.kpis import service_kpis

AS_OF = "2025-11-20"  # Thursday


def line(order, cases=10, delivered=10, due="2025-11-12", last="2025-11-12",
         ordered="2025-11-05", check="Done", known=True, hold=False, customer="A"):
    return {"order_no": order, "customer": customer, "known_code": known, "cases": cases,
            "order_date": pd.Timestamp(ordered), "delivery_date": pd.Timestamp(due),
            "on_hold": hold, "delivered_cases": delivered,
            "last_delivery": pd.Timestamp(last) if delivered else pd.NaT,
            "dispatch_check": check}


def score(rows, typed=None, **kw):
    df = pd.DataFrame(rows)
    df["row_idx"] = range(len(df))
    df["order_no"] = df["order_no"].astype("Int64")
    raw = pd.DataFrame({"delivery_date": typed or df["delivery_date"].dt.strftime("%Y-%m-%d")})
    return service_kpis(df, raw, AS_OF, **kw)


def test_outcomes():
    r = score([line(1), line(2, last="2025-11-14"), line(3, delivered=4), line(4, delivered=0)])
    assert r.orders.set_index("order_no")["outcome"].to_dict() == {
        1: "OTIF", 2: "Complete, but late", 3: "Part delivered", 4: "Nothing delivered"}
    assert r.summary["otif"] == 0.25
    assert r.summary["median_days_late"] == 2


def test_one_late_line_fails_the_whole_order():
    r = score([line(1), line(1), line(1), line(1, last="2025-11-13")])
    assert r.summary["otif"] == 0
    assert r.summary["line_otif"] == 0.75


def test_orders_not_yet_due_or_on_hold_are_not_scored():
    r = score([line(1), line(2, due=AS_OF, delivered=0), line(3, hold=True, delivered=0)])
    assert r.orders["order_no"].tolist() == [1]


def test_unmatched_orders_are_counted_not_failed():
    r = score([line(1), line(2, known=False, delivered=0),
               line(3, cases=210, delivered=120, check="Quantity differs"),
               line(None, delivered=0)])
    assert r.summary["orders_scored"] == 1
    assert r.summary["orders_left_out_unmatched"] == 2
    assert r.summary["otif"] == 1


def test_lead_time_counts_working_days_of_complete_orders_only():
    # Wednesday to the next Wednesday is 5 working days
    r = score([line(1), line(2, delivered=4)])
    assert r.summary["lead_days_median"] == 5
    assert r.orders.set_index("order_no")["lead_days"].isna().to_dict() == {1: False, 2: True}


def test_typed_dates_lose_text_dates_and_keep_swapped_ones():
    # order 2 is text; order 3, due 10 November, was typed month-first and reads as 11 October
    r = score([line(1), line(2, due="2025-11-14"), line(3, due="2025-11-10", last="2025-11-10")],
              typed=["2025-11-12", "11/14/2025", "2025-10-11"])
    assert r.summary["otif"] == 1
    assert r.summary["orders_scored_typed_dates"] == 2
    assert r.summary["otif_typed_dates"] == 0.5


def test_small_customers_are_left_out_of_the_ranking():
    r = score([line(1), line(2), line(3, customer="B")], min_orders=2)
    assert r.customers["customer"].tolist() == ["A"]


def test_nothing_to_score():
    r = score([line(1, due="2025-12-01", delivered=0)])
    assert r.summary["orders_scored"] == 0 and r.summary["lead_days_median"] is None


def test_outcomes_match_what_the_generator_did(result):
    """Rebuild the shipments behind the default data and compare order by order."""
    import numpy as np
    cfg, as_of = g.GeneratorConfig(), pd.Timestamp(AS_OF)
    rng = np.random.default_rng(cfg.seed)
    products = g._make_products(rng)
    customers = g._make_customers(rng, cfg)
    orders = g._make_orders(rng, cfg, products, customers)
    t = g._simulate_fulfilment(rng, cfg, orders, as_of)
    t["ok"] = t["fully_delivered"] & (t["delivery_date"] <= t["requested_date"])
    truth = t.groupby("order_no")["ok"].all()
    k = result.kpis.orders.set_index("order_no")["outcome"].eq("OTIF")
    assert (truth.reindex(k.index).astype(bool) == k.astype(bool)).mean() == pytest.approx(1)
