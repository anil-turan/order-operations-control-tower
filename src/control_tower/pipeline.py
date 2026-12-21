"""Run every step on a folder of input files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import evaluation
from .allocation import AllocationResult, allocate
from .forecast import ForecastResult, forecast_accuracy
from .kpis import KpiResult, service_kpis
from .production import NeedsResult, key_account_rest_of_week, production_needs
from .quality import QualityResult, check_sales_list
from .reconcile import DispatchResult, reconcile_board, reconcile_dispatch

INPUTS = ["products", "sales_list", "delivery_notes", "stock", "production_plan",
          "key_account_forecast", "key_account_orders", "tracking_board"]


@dataclass
class Settings:
    as_of: str = "2025-11-20"
    horizon_days: int = 10
    safety_days: float = 2
    reserve_key_account: bool = True
    due_soon_days: int = 3


@dataclass
class RunResult:
    settings: Settings
    inputs: dict
    quality: QualityResult
    dispatch: DispatchResult
    board: dict
    ka_rest: pd.DataFrame
    allocation: AllocationResult
    needs: NeedsResult
    forecast: ForecastResult
    kpis: KpiResult
    scores: dict = field(default_factory=dict)
    before_after: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "as_of": self.settings.as_of,
            "data_quality": dict(self.quality.summary),
            "dispatch": self.dispatch.summary,
            "board": self.board["summary"],
            "allocation": self.allocation.summary,
            "production_needs": self.needs.summary,
            "forecast_accuracy": self.forecast.summary,
            "service_kpis": self.kpis.summary,
            "needs_without_dispatch_check": {k: v for k, v in self.before_after.items()
                                             if k != "table"},
        }


def load_inputs(data_dir) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    out = {}
    for name in INPUTS:
        # the sales list is read as text, exactly as exported: the checks need raw cells
        dtype = str if name in ("sales_list", "tracking_board") else None
        out[name] = pd.read_csv(d / f"{name}.csv", dtype=dtype, keep_default_na=False,
                                na_values=[""] if dtype is None else [])
    for name in ("sales_list_issues", "board_issues"):
        p = d / "truth" / f"{name}.csv"
        if p.exists():
            out[f"truth/{name}"] = pd.read_csv(p)
    return out


def run(inputs: dict[str, pd.DataFrame], settings: Settings | None = None) -> RunResult:
    s = settings or Settings()
    products = inputs["products"]
    quality = check_sales_list(inputs["sales_list"], products)
    dispatch = reconcile_dispatch(quality.clean, inputs["delivery_notes"])
    board = reconcile_board(dispatch.lines, inputs["tracking_board"])
    ka_rest = key_account_rest_of_week(inputs["key_account_forecast"],
                                       inputs["key_account_orders"], products, s.as_of)
    reserve = ka_rest.set_index("product_code")["rest_cases"] if s.reserve_key_account else None
    alloc = allocate(dispatch.lines, inputs["stock"], s.as_of, reserve=reserve,
                     due_soon_days=s.due_soon_days)
    needs = production_needs(alloc.lines, inputs["stock"], products, ka_rest,
                             inputs["production_plan"], s.as_of,
                             horizon_days=s.horizon_days, safety_days=s.safety_days)

    forecast = forecast_accuracy(inputs["key_account_forecast"], inputs["key_account_orders"],
                                 s.as_of)
    kpis = service_kpis(dispatch.lines, inputs["sales_list"], s.as_of)

    # "before": what the needs list says if you trust the Open/Done status column
    # and keep duplicate lines, i.e. no dispatch check
    naive_lines = quality.clean.copy()
    naive_lines["open_cases"] = (naive_lines["status"] == "Open") * naive_lines["cases"]
    naive_alloc = allocate(naive_lines, inputs["stock"], s.as_of, reserve=reserve,
                           due_soon_days=s.due_soon_days)
    naive_needs = production_needs(naive_alloc.lines, inputs["stock"], products, ka_rest,
                                   inputs["production_plan"], s.as_of,
                                   horizon_days=s.horizon_days, safety_days=s.safety_days)
    before_after = compare_needs(naive_needs.needs, needs.needs)

    scores = {}
    truth = inputs.get("truth/sales_list_issues")
    if truth is not None:
        scores["quality_recall"] = evaluation.score_quality(quality.issues, truth)
        scores["rule_precision"] = evaluation.score_rules(quality.issues, truth)
        scores["dispatch"] = evaluation.score_dispatch(dispatch.lines, truth)
    btruth = inputs.get("truth/board_issues")
    if btruth is not None:
        scores["board"] = evaluation.score_board(board, btruth)

    return RunResult(settings=s, inputs=inputs, quality=quality, dispatch=dispatch, board=board,
                     ka_rest=ka_rest, allocation=alloc, needs=needs, forecast=forecast,
                     kpis=kpis, scores=scores, before_after=before_after)


def compare_needs(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """Production needs with and without the dispatch check."""
    b = before.set_index("product_code")["need_pallets"]
    a = after.set_index("product_code")["need_pallets"]
    both = pd.concat([b.rename("before"), a.rename("after")], axis=1).fillna(0).astype(int)
    diff = both["before"] - both["after"]
    return {
        "need_pallets_before": int(both["before"].sum()),
        "need_pallets_after": int(both["after"].sum()),
        "products_short_before": int((both["before"] > 0).sum()),
        "products_short_after": int((both["after"] > 0).sum()),
        "products_overstated": int((diff > 0).sum()),
        "products_understated": int((diff < 0).sum()),
        "false_shortages": int(((both["before"] > 0) & (both["after"] == 0)).sum()),
        "missed_shortages": int(((both["before"] == 0) & (both["after"] > 0)).sum()),
        "table": both.assign(difference=diff)[diff != 0].sort_values("difference"),
    }
