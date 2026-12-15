import pandas as pd

from control_tower.allocation import allocate
from control_tower.production import key_account_rest_of_week, production_needs
from control_tower.quality import check_sales_list
from control_tower.reconcile import reconcile_board, reconcile_dispatch

AS_OF = "2025-11-20"


def notes(*rows):
    cols = ["delivery_note", "so_number", "product_code", "qty_delivered", "delivery_date"]
    return pd.DataFrame([(f"DN{i}", so, code, qty, "2025-11-10")
                         for i, (so, code, qty) in enumerate(rows)], columns=cols)


def test_dispatch_categories(make_sales, products):
    raw = make_sales(
        {"order_no": 1, "status": "Open"},               # delivered in full, still Open
        {"order_no": 2, "status": "Done"},               # Done, nothing shipped
        {"order_no": 3, "status": "Open"},               # part delivered
        {"order_no": 4, "status": "Done"},               # Done, quantity differs
        {"order_no": 5, "status": "Done"},               # fine
        {"order_no": 6, "status": "Open"},               # fine, not shipped yet
    )
    clean = check_sales_list(raw, products).clean
    res = reconcile_dispatch(clean, notes((1, "TIS-101", 40), (3, "tis-101", 10),
                                          (4, "TIS-101", 30), (5, "TIS-101", 40),
                                          (99, "TIS-101", 5)))
    got = res.lines.set_index("order_no")["dispatch_check"].to_dict()
    assert got == {1: "Delivered, still Open", 2: "Done, no delivery note", 3: "Part delivered",
                   4: "Quantity differs", 5: "Done", 6: "Open"}
    open_cases = res.lines.set_index("order_no")["open_cases"].to_dict()
    assert open_cases == {1: 0, 2: 40, 3: 30, 4: 0, 5: 0, 6: 40}
    assert res.summary["unmatched_note_lines"] == 1


def test_board_check(make_sales, products):
    raw = make_sales({"order_no": 1, "status": "Done"}, {"order_no": 2}, {"order_no": 3})
    clean = check_sales_list(raw, products).clean
    disp = reconcile_dispatch(clean, notes((1, "TIS-101", 40))).lines
    board = pd.DataFrame({"item_id": ["B1", "B2", "B3"], "order_no": ["1", "2", "77"],
                          "status": ["Open", "Open", "Open"]})
    res = reconcile_board(disp, board)
    assert res["missing"]["order_no"].tolist() == [3]
    assert res["stale"]["order_no"].tolist() == [1]
    assert res["board_only"]["order_no"].tolist() == [77]


def _open_lines(make_sales, products, rows, stock_cases):
    clean = check_sales_list(make_sales(*rows), products).clean
    disp = reconcile_dispatch(clean, notes()).lines
    stock = pd.DataFrame({"product_code": list(stock_cases),
                          "stock_cases": list(stock_cases.values())})
    return disp, stock


def test_allocation_stops_double_counting(make_sales, products):
    rows = [{"order_no": 2, "cases": 50, "delivery_date": "2025-11-25"},
            {"order_no": 1, "cases": 80, "delivery_date": "2025-11-21"}]
    disp, stock = _open_lines(make_sales, products, rows, {"TIS-101": 100})
    res = allocate(disp, stock, AS_OF)
    lines = res.lines.set_index("order_no")
    # row by row, both lines look ready against 100 cases
    assert lines["naive_ready"].all()
    # allocated by delivery date: the earlier line gets 80, the later one only 20
    assert lines.loc[1, "status_allocated"] == "Ready"
    assert lines.loc[2, "status_allocated"] == "Part ready"
    assert (lines.loc[2, "allocated"], lines.loc[2, "short"]) == (20, 30)
    assert res.summary["overstated_ready"] == 1


def test_allocation_holds_last_reserve_and_negative_stock(make_sales, products):
    rows = [{"order_no": 1, "cases": 30, "delivery_date": "awaiting payment"},
            {"order_no": 2, "cases": 30, "delivery_date": "2025-11-28"},
            {"order_no": 3, "cases": 10, "product_code": "TIS-102", "case_per_pallet": 50}]
    disp, stock = _open_lines(make_sales, products, rows, {"TIS-101": 40, "TIS-102": -5})
    res = allocate(disp, stock, AS_OF, reserve=pd.Series({"TIS-101": 5}))
    lines = res.lines.set_index("order_no")
    assert lines.loc[2, "allocated"] == 30          # dated order first
    assert lines.loc[1, "allocated"] == 5           # 40 - 5 reserved - 30
    assert lines.loc[1, "status_allocated"] == "On hold"
    assert lines.loc[3, "status_allocated"] == "No stock"
    assert res.summary["negative_stock_codes"] == ["TIS-102"]


def test_key_account_rest_of_week(products):
    fc = pd.DataFrame({"week_start": ["2025-11-17", "2025-11-10"],
                       "product_code": ["TIS-101", "TIS-101"], "forecast_pallets": [10, 99]})
    orders = pd.DataFrame({"date": ["2025-11-17", "2025-11-19", "2025-11-21"],
                           "product_code": ["TIS-101"] * 3, "ordered_pallets": [3, 4, 50],
                           "delivered_pallets": [3, 4, 50]})
    ka = key_account_rest_of_week(fc, orders, products, AS_OF).set_index("product_code")
    assert ka.loc["TIS-101", "rest_pallets"] == 3       # 10 - (3 + 4); Friday not yet
    assert ka.loc["TIS-101", "rest_cases"] == 120
    assert ka.loc["TIS-101", "daily_cases"] == 120      # one working day left


def test_production_needs_priority_pallets_and_plan(make_sales, products):
    rows = [{"order_no": 1, "cases": 100, "delivery_date": "2025-11-21"},           # tomorrow
            {"order_no": 2, "cases": 45, "product_code": "KTR-101", "case_per_pallet": 20,
             "delivery_date": "2025-12-01"},                                        # in horizon
            {"order_no": 3, "cases": 500, "product_code": "TIS-102", "case_per_pallet": 50,
             "delivery_date": "2026-01-15"}]                                        # later
    disp, stock = _open_lines(make_sales, products, rows,
                              {"TIS-101": 30, "KTR-101": 10, "TIS-102": 0})
    alloc = allocate(disp, stock, AS_OF)
    ka = pd.DataFrame(columns=["product_code", "rest_cases", "daily_cases"])
    plan = pd.DataFrame({"product_code": ["TIS-101", "KTR-101"], "wo_pallets": [1, 5],
                         "planned_date": ["2025-11-21", "2025-11-24"],
                         "ready_date": ["2025-11-24", "2025-11-25"]})
    res = production_needs(alloc.lines, stock, products, ka, plan, AS_OF, safety_days=0)
    n = res.needs.set_index("product_code")
    assert n.loc["TIS-101", "need_cases"] == 70
    assert n.loc["TIS-101", "need_pallets"] == 2          # 70 / 40 rounded up
    assert n.loc["TIS-101", "priority"] == 1
    assert n.loc["TIS-101", "plan_coverage"] == "Partly"  # 1 pallet planned
    assert n.loc["KTR-101", "need_pallets"] == 2          # 35 / 20 rounded up
    assert n.loc["KTR-101", "priority"] == 2
    assert n.loc["KTR-101", "plan_coverage"] == "Covers"
    assert n.loc["TIS-102", "need_cases"] == 0            # beyond the horizon
    assert n.loc["TIS-102", "open_later"] == 500
    assert res.needs["product_code"].tolist()[0] == "TIS-101"
