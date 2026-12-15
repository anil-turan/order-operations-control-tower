import pandas as pd
import pytest

from control_tower.quality import check_sales_list, normalise_code, parse_date_cell


def rules_for(result, row_idx):
    return set(result.issues.loc[result.issues["row_idx"] == row_idx, "rule"])


@pytest.mark.parametrize("raw", ["TIS-101", "tis-101", "TIS- 101", "TIS 101", " TIS-101 ",
                                 "TIS101"])
def test_normalise_code(raw):
    assert normalise_code(raw) == "TIS-101"


def test_parse_date_cell_kinds():
    d, kind, alt = parse_date_cell("2025-11-07")
    assert (kind, d, alt) == ("date", pd.Timestamp("2025-11-07"), pd.Timestamp("2025-07-11"))
    assert parse_date_cell("10/25/2025") == (None, "text_date", pd.Timestamp("2025-10-25"))
    assert parse_date_cell("awaiting payment")[1] == "note"
    assert parse_date_cell("")[1] == "empty"
    assert parse_date_cell("2025-11-20")[2] is None  # day > 12: no swap possible


def test_clean_line_has_no_issues(make_sales, products):
    res = check_sales_list(make_sales({}), products)
    assert res.issues.empty
    assert res.summary["lines_with_issue"] == 0


def test_line_level_rules(make_sales, products):
    raw = make_sales(
        {"order_no": 1, "product_code": "tis- 101"},           # 0 format
        {"order_no": 2, "product_code": "TIS-999"},            # 1 unknown
        {"order_no": 3, "case_per_pallet": "48"},              # 2 cpp mismatch
        {"order_no": 4, "unit_price": "0", "total": "0"},      # 3 price missing
        {"order_no": 5, "total": "999"},                       # 4 total mismatch
        {"order_no": ""},                                      # 5 order no missing
        {"order_no": 7, "product_code": "KTR-101", "case_per_pallet": "20"},  # 6 clean
        {"order_no": 7, "product_code": "KTR-101", "case_per_pallet": "20"},  # 7 duplicate
    )
    res = check_sales_list(raw, products)
    assert "code_format" in rules_for(res, 0)
    assert rules_for(res, 1) == {"code_unknown"}
    assert rules_for(res, 2) == {"cpp_mismatch"}
    assert rules_for(res, 3) == {"price_missing"}
    assert rules_for(res, 4) == {"total_mismatch"}
    assert rules_for(res, 5) == {"order_no_missing"}
    assert rules_for(res, 6) == set()
    assert rules_for(res, 7) == {"duplicate_line"}
    fix = res.issues.query("rule == 'cpp_mismatch'")["suggested_fix"].iloc[0]
    assert fix == "40"
    assert res.clean.loc[0, "product_code"] == "TIS-101"


def test_delivery_date_rules(make_sales, products):
    raw = make_sales(
        {"delivery_date": "11/14/2025"},          # 0 typed month-first, day > 12: text
        {"delivery_date": "2025-07-11"},          # 1 11 Jul: swap of 7 Nov, which fits
        {"delivery_date": "2025-10-20"},          # 2 before order, no swap available
        {"delivery_date": "2026-01-20"},          # 3 far future, no swap
        {"delivery_date": "awaiting payment"},    # 4 on hold
        {"delivery_date": ""},                    # 5 open, no date
    )
    res = check_sales_list(raw, products)
    assert rules_for(res, 0) == {"delivery_date_as_text"}
    assert rules_for(res, 1) == {"delivery_date_swap_suspect"}
    assert rules_for(res, 2) == {"delivery_before_order"}
    assert rules_for(res, 3) == {"delivery_far_future"}
    assert rules_for(res, 4) == {"on_hold"}
    assert rules_for(res, 5) == {"open_no_delivery_date"}
    assert res.clean.loc[0, "delivery_date"] == pd.Timestamp("2025-11-14")
    assert res.clean.loc[1, "delivery_date"] == pd.Timestamp("2025-11-07")
    assert bool(res.clean.loc[4, "on_hold"])
    # on hold is information, not an error
    assert res.summary["lines_with_issue"] == 5


def test_order_date_swap_found_from_order_number_sequence(make_sales, products):
    days = pd.bdate_range("2025-10-20", periods=20)
    rows = [{"order_no": 14001 + i, "order_date": d.strftime("%Y-%m-%d"),
             "delivery_date": (d + pd.Timedelta(days=7)).strftime("%Y-%m-%d")}
            for i, d in enumerate(days)]
    # order 14010 was placed on 3 Nov but typed 11/03: stored as 11 March
    rows[9]["order_date"] = "2025-03-11"
    rows[9]["delivery_date"] = "2025-11-10"
    res = check_sales_list(make_sales(*rows), products)
    assert rules_for(res, 9) == {"order_date_swap_suspect"}
    assert res.clean.loc[9, "order_date"] == pd.Timestamp("2025-11-03")
    others = res.issues[res.issues["row_idx"] != 9]
    assert others.empty
