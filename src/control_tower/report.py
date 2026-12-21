"""Outputs: the Excel control workbook, figures and a JSON summary."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

from .quality import RULE_TEXT  # noqa: E402

HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
HEADER_FONT = Font(bold=True, color="FFFFFF")
FILLS = {
    "red": PatternFill("solid", fgColor="F8D7DA"),
    "amber": PatternFill("solid", fgColor="FFF3CD"),
    "green": PatternFill("solid", fgColor="D4EDDA"),
    "grey": PatternFill("solid", fgColor="E9ECEF"),
}
STATUS_FILL = {
    "Ready": "green", "Part ready": "amber", "No stock": "red", "On hold": "grey",
    1: "red", 2: "amber", "No plan": "red", "Partly": "amber", "Covers": "green",
    "error": "red", "warning": "amber", "info": "grey",
    "Delivered, still Open": "amber", "Done, no delivery note": "red",
    "Quantity differs": "red", "Part delivered": "grey",
    "Over-forecast": "amber", "Under-forecast": "red",
    "OTIF": "green", "Complete, but late": "amber", "Nothing delivered": "red",
    "missing": "red", "stale": "amber", "board_only": "grey",
}
PALETTE = {"blue": "#2F5D8A", "light": "#9DB4CC", "red": "#C0392B", "amber": "#E0A100",
           "grey": "#8C8C8C", "green": "#3C8D5A"}


# ----------------------------------------------------------------------------- Excel
def _style_sheet(ws, color_col: str | None = None, widths: dict | None = None):
    for cell in ws[1]:
        cell.fill, cell.font = HEADER_FILL, HEADER_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "B2"
    if ws.max_row > 1:
        ws.auto_filter.ref = ws.dimensions
    headers = [c.value for c in ws[1]]
    for i, h in enumerate(headers, start=1):
        letter = get_column_letter(i)
        sample = [len(str(c.value)) for c in ws[letter][1:200] if c.value is not None]
        width = min(max([len(str(h))] + sample) + 2, 48)
        ws.column_dimensions[letter].width = (widths or {}).get(h, width)
        for c in ws[letter][1:]:
            if hasattr(c.value, "year"):
                c.number_format = "DD/MM/YYYY"
    if color_col and color_col in headers:
        col = headers.index(color_col) + 1
        for row in ws.iter_rows(min_row=2):
            key = row[col - 1].value
            fill = FILLS.get(STATUS_FILL.get(key, ""), None)
            if fill:
                row[col - 1].fill = fill


def _summary_rows(r) -> list[tuple]:
    q, d, b, a, n = (r.quality.summary, r.dispatch.summary, r.board["summary"],
                     r.allocation.summary, r.needs.summary)
    ba, f, k = r.before_after, r.forecast.summary, r.kpis.summary
    return [
        ("Report date", r.settings.as_of, ""),
        ("", "", ""),
        ("PRODUCTION NEEDS", "", ""),
        ("Products short (horizon to " + n["horizon_end"] + ")", n["products_short"], ""),
        ("  Priority 1: short for tomorrow", n["priority_1"], "Production Needs sheet"),
        ("  Priority 2: short by horizon end", n["priority_2"], ""),
        ("Pallets needed", n["need_pallets_total"], ""),
        ("Shortages with no work order", n["short_with_no_plan"], ""),
        ("", "", ""),
        ("OPEN ORDERS", "", ""),
        ("Open lines", a["open_lines"], "Open Orders sheet"),
        ("  Ready (stock allocated by delivery date)", a["allocated_ready"], ""),
        ("  'Ready' if each line looks at the whole stock", a["naive_ready"], ""),
        ("  Overstated readiness (same stock counted twice)", a["overstated_ready"], ""),
        ("Overdue lines", a["overdue_lines"], ""),
        ("Due in 3 working days, not ready", a["due_soon_not_ready"], ""),
        ("", "", ""),
        ("DISPATCH CHECK (sales list vs delivery notes)", "", ""),
        ("Delivered, still Open", d["delivered_still_open_lines"], "Mark Done"),
        ("Done, no delivery note", d["done_no_note_lines"], "Check with warehouse"),
        ("Quantity differs", d["quantity_differs_lines"], "Check the ordered quantity"),
        ("Needs list without this check (pallets)", ba["need_pallets_before"],
         f"vs {ba['need_pallets_after']} with it; {ba['false_shortages']} false shortages"),
        ("", "", ""),
        ("TRACKING BOARD CHECK", "", ""),
        ("Orders missing on the board", b["missing_on_board"],
         f"{b['missing_on_board_open']} of them still open"),
        ("Stale status on the board", b["stale_status"], ""),
        ("Board items with no order", b["board_only"], ""),
        ("", "", ""),
        ("KEY ACCOUNT FORECAST", "", ""),
        ("Forecast error (WAPE)", f"{f['wape_forecast']:.1%}",
         f"vs {f['wape_average']:.1%} for a 4-week average"),
        ("Forecast error after bias correction", f"{f['wape_corrected']:.1%}", ""),
        ("Products regularly forecast too high / too low",
         f"{f['over_forecast_products']} / {f['under_forecast_products']}",
         "Forecast Accuracy sheet"),
        ("", "", ""),
        ("SERVICE (orders due before the report date)", "", ""),
        ("OTIF: orders on time and in full", f"{k['otif']:.1%}",
         f"{k['orders_scored']} orders scored, {k['orders_left_out_unmatched']} left out"),
        ("  Complete, but late", k["outcomes"]["Complete, but late"], "OTIF Orders sheet"),
        ("  Part delivered", k["outcomes"]["Part delivered"], ""),
        ("  Nothing delivered", k["outcomes"]["Nothing delivered"], ""),
        ("Order to last delivery, median working days", k["lead_days_median"],
         f"90th percentile {k['lead_days_p90']:.0f} days (completed orders only)"),
        ("", "", ""),
        ("DATA QUALITY", "", ""),
        ("Lines in the sales list", q["lines"], ""),
        ("Lines with at least one issue", q["lines_with_issue"], f"{q['pct_lines_with_issue']}%"),
        ("Lines on hold (note instead of a date)", q["lines_on_hold"], ""),
    ]


def write_workbook(r, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    needs = r.needs.needs.rename(columns={"negative_stock": "negative_stock_flag"})
    open_cols = ["order_no", "customer", "product_code", "open_cases", "delivery_date",
                 "status_allocated", "allocated", "short", "naive_ready", "stock_on_hand",
                 "overdue", "due_soon", "hold_note", "rep"]
    open_orders = r.allocation.lines[open_cols].sort_values(
        ["status_allocated", "delivery_date"])
    disp_cols = ["order_no", "customer", "product_code", "cases", "delivered_cases", "status",
                 "dispatch_check", "action", "last_delivery", "delivery_notes"]
    exceptions = r.dispatch.lines[~r.dispatch.lines["dispatch_check"].isin(["Done", "Open"])]
    board = pd.concat([
        r.board["missing"].assign(check="missing"),
        r.board["stale"].assign(check="stale"),
        r.board["board_only"].assign(check="board_only"),
    ], ignore_index=True)
    board = board[["check", "order_no", "item_id", "customer", "actual_status", "board_status",
                   "open_lines", "delivery_date"]]
    issues = r.quality.issues.assign(rule_text=r.quality.issues["rule"].map(RULE_TEXT))
    issues = issues[["excel_row", "order_no", "product_code", "severity", "rule", "rule_text",
                     "detail", "suggested_fix"]]

    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(_summary_rows(r), columns=["Measure", "Value", "Note"]).to_excel(
            xw, sheet_name="Summary", index=False)
        needs.to_excel(xw, sheet_name="Production Needs", index=False)
        open_orders.to_excel(xw, sheet_name="Open Orders", index=False)
        exceptions[disp_cols].to_excel(xw, sheet_name="Dispatch Check", index=False)
        board.to_excel(xw, sheet_name="Board Check", index=False)
        issues.to_excel(xw, sheet_name="Data Checks", index=False)
        r.ka_rest.to_excel(xw, sheet_name="Key Account Week", index=False)
        r.forecast.products.to_excel(xw, sheet_name="Forecast Accuracy", index=False)
        r.kpis.orders.to_excel(xw, sheet_name="OTIF Orders", index=False)
        r.kpis.customers.to_excel(xw, sheet_name="OTIF by Customer", index=False)
        r.kpis.weekly.to_excel(xw, sheet_name="OTIF by Week", index=False)
        if r.scores:
            rows = []
            for name, df in r.scores.items():
                rows.append(pd.DataFrame({df.columns[0]: [name.upper().replace("_", " ")]}))
                rows.append(df)
                rows.append(pd.DataFrame({df.columns[0]: [""]}))
            pd.concat(rows, ignore_index=True).to_excel(
                xw, sheet_name="Check Accuracy", index=False)

        wb = xw.book
        _style_sheet(wb["Summary"], widths={"Measure": 52, "Value": 14, "Note": 48})
        for c in wb["Summary"]["A"]:
            if c.value and str(c.value).isupper():
                c.font = Font(bold=True, color="1F3A5F")
        _style_sheet(wb["Production Needs"], color_col="priority")
        _style_sheet(wb["Open Orders"], color_col="status_allocated")
        _style_sheet(wb["Dispatch Check"], color_col="dispatch_check")
        _style_sheet(wb["Board Check"], color_col="check")
        _style_sheet(wb["Data Checks"], color_col="severity")
        _style_sheet(wb["Key Account Week"])
        _style_sheet(wb["Forecast Accuracy"], color_col="pattern")
        for row in wb["Forecast Accuracy"].iter_rows(min_row=2, min_col=5, max_col=8):
            for c in row:
                c.number_format = "0%"
        _style_sheet(wb["OTIF Orders"], color_col="outcome")
        for name in ("OTIF by Customer", "OTIF by Week"):
            _style_sheet(wb[name])
            for c in wb[name]["C"][1:]:
                c.number_format = "0%"
        if "Check Accuracy" in wb.sheetnames:
            _style_sheet(wb["Check Accuracy"])
        ws = wb["Production Needs"]
        hdr = [c.value for c in ws[1]]
        col = hdr.index("plan_coverage") + 1
        for row in ws.iter_rows(min_row=2):
            fill = FILLS.get(STATUS_FILL.get(row[col - 1].value, ""), None)
            if fill:
                row[col - 1].fill = fill
    return path


# ----------------------------------------------------------------------------- figures
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_data_quality(r, path):
    iss = r.quality.issues[r.quality.issues["severity"] != "info"]
    counts = iss.groupby(["rule", "severity"])["row_idx"].nunique().reset_index()
    counts = counts.sort_values("row_idx")
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE["red"] if s == "error" else PALETTE["amber"] for s in counts["severity"]]
    ax.barh(counts["rule"], counts["row_idx"], color=colors)
    for y, v in enumerate(counts["row_idx"]):
        ax.text(v + 2, y, str(v), va="center", fontsize=8)
    q = r.quality.summary
    ax.set_title(f"Sales list: {q['lines_with_issue']} of {q['lines']} lines "
                 f"({q['pct_lines_with_issue']}%) have at least one issue", fontsize=11)
    ax.set_xlabel("Lines flagged (red = error, amber = warning)")
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def fig_readiness(r, path):
    lines = r.allocation.lines[~r.allocation.lines["on_hold"]]
    fam = r.inputs["products"].set_index("product_code")["family"]
    lines = lines.assign(family=lines["product_code"].map(fam))
    g = lines.groupby("family").agg(
        naive=("naive_ready", "sum"),
        allocated=("status_allocated", lambda s: (s == "Ready").sum()),
        open_lines=("row_idx", "size")).sort_values("open_lines", ascending=False)
    x = range(len(g))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - 0.2 for i in x], g["naive"], 0.4, color=PALETTE["light"],
           label="Row-by-row check (each line sees the whole stock)")
    ax.bar([i + 0.2 for i in x], g["allocated"], 0.4, color=PALETTE["blue"],
           label="Allocated by delivery date")
    ax.set_xticks(list(x), g.index, rotation=0, fontsize=9)
    ax.set_ylabel("Open lines shown as ready")
    a = r.allocation.summary
    ax.set_title(f"{a['overstated_ready']} of {a['naive_ready']} 'ready' lines are not ready: "
                 "the same stock is counted more than once", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def fig_production_needs(r, path, top: int = 15):
    n = r.needs.needs[r.needs.needs["need_pallets"] > 0].nlargest(top, "need_pallets")
    n = n.iloc[::-1]
    colors = [PALETTE["red"] if p == 1 else PALETTE["amber"] for p in n["priority"]]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.barh(n["product_code"], n["need_pallets"], color=colors)
    for bar, cov in zip(bars, n["plan_coverage"], strict=True):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, cov, va="center",
                fontsize=8, color=PALETTE["grey"])
    ax.set_xlabel("Pallets to produce (red = priority 1, amber = priority 2; "
                  "label = plan coverage)")
    ax.set_title(f"Production needs: top {len(n)} products by pallets short", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def fig_before_after(r, path):
    ba = r.before_after
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, (key_b, key_a, label) in zip(axes, [
        ("need_pallets_before", "need_pallets_after", "Pallets to produce"),
        ("products_short_before", "products_short_after", "Products short"),
    ], strict=True):
        vals = [ba[key_b], ba[key_a]]
        ax.bar(["Status column only", "With dispatch check"], vals,
               color=[PALETTE["light"], PALETTE["blue"]])
        for i, v in enumerate(vals):
            ax.text(i, v, str(v), ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, max(vals) * 1.15 or 1)
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Trusting the status column overstates what production must make", fontsize=11)
    _save(fig, path)


def fig_check_accuracy(r, path):
    if not r.scores:
        return
    q = r.scores["quality_recall"][["problem", "recall"]].assign(source="Rules on the sales list")
    d = r.scores["dispatch"][["problem", "recall"]].assign(source="Dispatch check")
    df = pd.concat([q, d], ignore_index=True)
    df["label"] = df["problem"] + "  (" + df["source"] + ")"
    df = df.iloc[::-1]
    colors = [PALETTE["blue"] if s.startswith("Rules") else PALETTE["green"] for s in df["source"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(df["label"], df["recall"].fillna(0), color=colors)
    for y, v in enumerate(df["recall"].fillna(0)):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=8)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of injected problems caught (recall)")
    ax.set_title("What the checks catch, and what only a second source can", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def fig_forecast(r, path):
    p, m = r.forecast.products.iloc[::-1], r.forecast.methods.iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.5), width_ratios=[1.1, 1])
    colors = [PALETTE["amber"] if x == "Over-forecast" else PALETTE["red"]
              if x == "Under-forecast" else PALETTE["light"] for x in p["pattern"]]
    left.barh(p["product_code"], p["bias"] * 100, color=colors)
    left.axvline(0, color=PALETTE["grey"], lw=0.8)
    left.set_xlabel("Bias, % of orders (amber = consistently over, red = consistently under)")
    left.set_title(f"Total bias is {r.forecast.summary['total_bias']:+.0%}, "
                   "but products differ widely", fontsize=11)
    left.tick_params(axis="y", labelsize=8)
    labels = [textwrap.fill(x, 28) for x in m["method"]]
    right.barh(labels, m["wape"] * 100,
               color=[PALETTE["green"] if "corrected" in x else PALETTE["blue"]
                      if "account" in x else PALETTE["light"] for x in m["method"]])
    for y, v in enumerate(m["wape"]):
        right.text(v * 100 + 0.3, y, f"{v:.1%}", va="center", fontsize=9)
    right.set_xlim(0, m["wape"].max() * 115)
    right.set_xlabel("WAPE, % (lower is better)")
    right.set_title("Forecast error against simple baselines", fontsize=11)
    right.tick_params(axis="y", labelsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def fig_service(r, path):
    k, lead = r.kpis.summary, r.kpis.orders["lead_days"].dropna().astype(int)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    out = pd.Series(k["outcomes"]).iloc[::-1]
    colors = {"OTIF": PALETTE["green"], "Complete, but late": PALETTE["amber"]}
    left.barh(out.index, out, color=[colors.get(x, PALETTE["red"]) for x in out.index])
    for y, v in enumerate(out):
        left.text(v + 1, y, f"{v} ({v / k['orders_scored']:.0%})", va="center", fontsize=9)
    left.set_xlim(0, out.max() * 1.2)
    left.set_xlabel("Orders due before the report date")
    left.set_title(f"OTIF is {k['otif']:.0%}: most failures are late, not short", fontsize=11)
    right.hist(lead, bins=range(0, lead.max() + 2), align="left", color=PALETTE["light"],
               edgecolor="white")
    for v, name, c in [(k["lead_days_median"], "median", PALETTE["blue"]),
                       (k["lead_days_p90"], "90th percentile", PALETTE["red"])]:
        right.axvline(v, color=c, lw=1.5, label=f"{name}: {v:.0f} days")
    right.legend(frameon=False, fontsize=9)
    right.set_xlabel("Working days from order to last delivery (completed orders)")
    right.set_ylabel("Orders")
    right.set_title("Lead time has a long tail", fontsize=11)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    _save(fig, path)


def write_reports(r, out_dir) -> dict:
    out = Path(out_dir)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    wb = write_workbook(r, out / f"control_tower_{r.settings.as_of}.xlsx")
    fig_data_quality(r, figs / "01_data_quality.png")
    fig_readiness(r, figs / "02_readiness_naive_vs_allocated.png")
    fig_before_after(r, figs / "03_needs_before_after.png")
    fig_production_needs(r, figs / "04_production_needs.png")
    fig_check_accuracy(r, figs / "05_check_accuracy.png")
    fig_forecast(r, figs / "06_forecast_accuracy.png")
    fig_service(r, figs / "07_service_kpis.png")
    summary = r.summary()
    if r.scores:
        summary["check_accuracy"] = {k: v.to_dict(orient="records") for k, v in r.scores.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"workbook": str(wb), "figures": str(figs), "summary": str(out / "summary.json")}
