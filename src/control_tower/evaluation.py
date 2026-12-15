"""Score the checks against the generator's ground truth.

Only possible because the data is synthetic: every injected problem is known.
Recall answers "how many real problems did the checks catch?", precision answers
"when a check fires, how often is there a real problem behind it?".
"""

from __future__ import annotations

import pandas as pd

# which rules count as catching each injected problem
DETECTED_BY: dict[str, set[str]] = {
    "delivery_date_swap": {"delivery_date_as_text", "delivery_date_swap_suspect",
                           "delivery_before_order", "delivery_far_future"},
    "order_date_swap": {"order_date_as_text", "order_date_swap_suspect", "order_date_outlier"},
    "code_format": {"code_format"},
    "unknown_code": {"code_unknown"},
    "cpp_typo": {"cpp_mismatch"},
    "duplicate_line": {"duplicate_line"},
    "price_missing": {"price_missing"},
    "total_mismatch": {"total_mismatch"},
    "order_no_missing": {"order_no_missing"},
    # a plausible wrong quantity breaks no rule inside the sales list
    "cases_typo": set(),
}
RECON_DETECTED_BY = {
    "delivered_still_open": {"Delivered, still Open"},
    "done_not_delivered": {"Done, no delivery note"},
    # only visible once the line ships and the delivery note disagrees
    "cases_typo": {"Quantity differs"},
}


def score_quality(issues: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per injected problem type: injected, caught, recall."""
    flagged = issues.groupby("row_idx")["rule"].apply(set)
    rows = []
    for issue_type, rules in DETECTED_BY.items():
        t = truth.loc[truth["issue_type"] == issue_type, "row_idx"].unique()
        caught = sum(bool(flagged.get(r, set()) & rules) for r in t)
        rows.append({"problem": issue_type, "injected_lines": len(t), "caught_lines": caught,
                     "recall": round(caught / len(t), 3) if len(t) else None})
    return pd.DataFrame(rows)


def score_rules(issues: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """One row per rule: lines flagged and the share backed by a real problem."""
    truth_sets = truth.groupby("row_idx")["issue_type"].apply(set)
    rows = []
    for rule, grp in issues[issues["severity"] != "info"].groupby("rule"):
        targets = {p for p, rules in DETECTED_BY.items() if rule in rules}
        hits = sum(bool(truth_sets.get(r, set()) & targets) for r in grp["row_idx"].unique())
        n = grp["row_idx"].nunique()
        rows.append({"rule": rule, "flagged_lines": n, "true_problem": hits,
                     "precision": round(hits / n, 3) if n else None})
    return pd.DataFrame(rows).sort_values("flagged_lines", ascending=False).reset_index(drop=True)


def score_dispatch(lines: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Recall and precision of the dispatch check against injected status drift."""
    rows = []
    cat = lines.set_index("row_idx")["dispatch_check"]
    for issue_type, cats in RECON_DETECTED_BY.items():
        t = set(truth.loc[truth["issue_type"] == issue_type, "row_idx"]) & set(cat.index)
        flagged = set(cat[cat.isin(cats)].index)
        tp = len(t & flagged)
        rows.append({"problem": issue_type, "injected_lines": len(t), "flagged_lines": len(flagged),
                     "caught_lines": tp,
                     "recall": round(tp / len(t), 3) if t else None,
                     "precision": round(tp / len(flagged), 3) if flagged else None})
    return pd.DataFrame(rows)


def score_board(board_check: dict[str, pd.DataFrame], truth: pd.DataFrame) -> pd.DataFrame:
    mapping = {"missing_on_board": "missing", "stale_on_board": "stale", "board_only": "board_only"}
    rows = []
    for issue_type, key in mapping.items():
        t = set(truth.loc[truth["issue_type"] == issue_type, "order_no"].astype(int))
        flagged = set(board_check[key]["order_no"].astype(int))
        tp = len(t & flagged)
        rows.append({"problem": issue_type, "injected_orders": len(t),
                     "flagged_orders": len(flagged), "caught_orders": tp,
                     "recall": round(tp / len(t), 3) if t else None,
                     "precision": round(tp / len(flagged), 3) if flagged else None})
    return pd.DataFrame(rows)
