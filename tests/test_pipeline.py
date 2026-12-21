import json

from openpyxl import load_workbook

from control_tower.cli import main
from control_tower.report import write_reports


def test_rule_checks_catch_what_they_were_built_for(result):
    q = result.scores["quality_recall"].set_index("problem")
    designed = q.drop(index="cases_typo")
    assert (designed["recall"] >= 0.95).all()
    # a plausible wrong quantity breaks no rule: only a second source can see it
    assert q.loc["cases_typo", "recall"] == 0
    d = result.scores["dispatch"].set_index("problem")
    assert d.loc["cases_typo", "recall"] > 0.5


def test_rule_precision_is_high(result):
    assert (result.scores["rule_precision"]["precision"] >= 0.9).all()


def test_dispatch_check_reduces_overstated_needs(result):
    ba = result.before_after
    assert ba["need_pallets_before"] > ba["need_pallets_after"]
    assert ba["false_shortages"] > 0


def test_allocation_never_promises_more_than_stock(result):
    lines = result.allocation.lines
    used = lines.groupby("product_code")["allocated"].sum()
    usable = lines.groupby("product_code")["usable_stock"].first()
    assert (used <= usable).all()
    assert result.allocation.summary["naive_ready"] >= result.allocation.summary["allocated_ready"]


def test_reports_written(result, tmp_path):
    paths = write_reports(result, tmp_path)
    wb = load_workbook(paths["workbook"], read_only=True)
    assert wb.sheetnames == ["Summary", "Production Needs", "Open Orders", "Dispatch Check",
                             "Board Check", "Data Checks", "Key Account Week",
                             "Forecast Accuracy", "OTIF Orders", "OTIF by Customer",
                             "OTIF by Week", "Check Accuracy"]
    assert len(list((tmp_path / "figures").glob("*.png"))) == 7
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["production_needs"]["need_pallets_total"] > 0


def test_cli_round_trip(tmp_path):
    assert main(["generate", "--out", str(tmp_path / "d")]) == 0
    assert main(["run", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "r")]) == 0
    assert (tmp_path / "r" / "control_tower_2025-11-20.xlsx").exists()
