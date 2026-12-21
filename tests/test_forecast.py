import pandas as pd
import pytest

from control_tower.forecast import bias, forecast_accuracy, wape, weekly_tables


def make(weeks, fc_by_code, actual_by_code, start="2025-08-04"):
    """Weekly forecast and orders; each week's orders are placed on its Wednesday."""
    fc, orders = [], []
    for code in fc_by_code:
        for i in range(weeks):
            wk = pd.Timestamp(start) + pd.Timedelta(weeks=i)
            fc.append({"week_start": wk.strftime("%Y-%m-%d"), "product_code": code,
                       "forecast_pallets": fc_by_code[code]})
            qty = actual_by_code[code]
            qty = qty[i] if isinstance(qty, list) else qty
            if qty:
                orders.append({"date": (wk + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                               "product_code": code, "ordered_pallets": qty})
    return pd.DataFrame(fc), pd.DataFrame(orders)


def test_wape_and_bias_by_hand():
    assert wape([12, 8], [10, 10]) == pytest.approx(0.2)
    assert bias([12, 8], [10, 10]) == 0  # errors cancel in bias, not in WAPE
    assert bias([12, 12], [10, 10]) == pytest.approx(0.2)
    assert pd.isna(wape([5], [0])) and pd.isna(bias([5], [0]))


def test_current_week_is_left_out_until_friday():
    fc, orders = make(3, {"A": 10}, {"A": 10})  # third week is Mon 18 to Fri 22 August
    assert len(weekly_tables(fc, orders, "2025-08-21")[0]) == 2
    assert len(weekly_tables(fc, orders, "2025-08-22")[0]) == 3


def test_week_without_orders_counts_as_zero():
    fc, orders = make(3, {"A": 10}, {"A": [10, 0, 10]})
    _, actual = weekly_tables(fc, orders, "2025-08-31")
    assert actual["A"].tolist() == [10, 0, 10]


def test_opposite_biases_cancel_in_the_total_but_are_flagged_per_product():
    fc, orders = make(12, {"HIGH": 12, "LOW": 8, "OK": 10}, {"HIGH": 10, "LOW": 10, "OK": 10})
    r = forecast_accuracy(fc, orders, "2025-12-31")
    assert r.summary["total_bias"] == 0
    p = r.products.set_index("product_code")["pattern"]
    assert p.to_dict() == {"HIGH": "Over-forecast", "OK": "", "LOW": "Under-forecast"}
    # a constant bias is fully removed by the correction
    assert r.summary["wape_forecast"] > 0 and r.summary["wape_corrected"] == 0


def test_one_large_miss_is_not_called_a_pattern():
    fc, orders = make(12, {"A": 10}, {"A": [10] * 11 + [70]})
    r = forecast_accuracy(fc, orders, "2025-12-31")
    assert r.products.loc[0, "bias"] < -0.15
    assert r.products.loc[0, "pattern"] == ""


def test_methods_only_use_the_past():
    fc, orders = make(12, {"A": 10}, {"A": 10})
    before = forecast_accuracy(fc, orders, "2025-12-31").summary
    fc2, orders2 = make(12, {"A": 10}, {"A": [10] * 11 + [20]})
    after = forecast_accuracy(fc2, orders2, "2025-12-31").summary
    # only the last week changed: every method misses it by the same 10 pallets
    miss = round(10 / 50, 3)
    for m in ("forecast", "last_week", "average", "corrected"):
        assert before[f"wape_{m}"] == 0
        assert after[f"wape_{m}"] == miss


def test_too_little_history_is_refused():
    fc, orders = make(8, {"A": 10}, {"A": 10})
    with pytest.raises(ValueError, match="complete weeks"):
        forecast_accuracy(fc, orders, "2025-12-31")


def test_on_the_synthetic_data_products_hide_behind_a_small_total(result):
    s = result.forecast.summary
    assert abs(s["total_bias"]) < 0.10
    assert s["highest_product_bias"] > 0.25 and s["lowest_product_bias"] < -0.15
    assert s["wape_corrected"] < s["wape_forecast"]
