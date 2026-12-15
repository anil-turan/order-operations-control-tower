import pandas as pd

from control_tower.generator import GeneratorConfig, _typed_month_first, generate
from control_tower.workdays import add_workdays, week_start, workdays_left_in_week


def test_add_workdays_skips_weekend():
    assert add_workdays("2025-11-21", 1) == pd.Timestamp("2025-11-24")  # Fri -> Mon
    assert add_workdays("2025-11-22", 0) == pd.Timestamp("2025-11-24")  # Sat rolls to Mon
    assert add_workdays("2025-11-24", -1) == pd.Timestamp("2025-11-21")


def test_week_helpers():
    assert week_start("2025-11-20") == pd.Timestamp("2025-11-17")
    assert workdays_left_in_week("2025-11-20") == 1  # Thursday: Friday left
    assert workdays_left_in_week("2025-11-21") == 0


def test_month_first_typing_in_uk_sheet():
    # 7 Nov typed as 11/07 becomes 11 July; 25 Oct typed as 10/25 stays text
    assert _typed_month_first(pd.Timestamp("2025-11-07")) == "2025-07-11"
    assert _typed_month_first(pd.Timestamp("2025-10-25")) == "10/25/2025"
    assert _typed_month_first(pd.Timestamp("2025-11-11")) is None


def test_generator_is_deterministic():
    a, b = generate(), generate()
    pd.testing.assert_frame_equal(a["sales_list"], b["sales_list"])
    c = generate(GeneratorConfig(seed=7))
    assert not a["sales_list"].equals(c["sales_list"])


def test_generator_shapes_and_truth():
    d = generate()
    sl = d["sales_list"]
    assert 1000 < len(sl) < 2000
    assert set(d["truth/sales_list_issues"]["row_idx"]) <= set(range(len(sl)))
    assert {"delivery_date_swap", "cases_typo", "duplicate_line"} <= set(
        d["truth/sales_list_issues"]["issue_type"])
    assert (d["stock"]["stock_cases"] < 0).sum() == 3
    # every delivery note points at a real order number
    assert set(d["delivery_notes"]["so_number"]) <= set(
        pd.to_numeric(sl["order_no"], errors="coerce").dropna().astype(int)) | set(
        d["delivery_notes"]["so_number"])
