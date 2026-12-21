# Order Operations Control Tower

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458)](https://pandas.pydata.org/)
[![tests](https://github.com/anil-turan/order-operations-control-tower/actions/workflows/tests.yml/badge.svg)](https://github.com/anil-turan/order-operations-control-tower/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)](tests/)

A daily control workbook for the order-to-dispatch process of a B2B distributor. It checks a
hand-typed sales list for data errors, reconciles it with delivery notes and the team's tracking
board, allocates stock to open orders in delivery-date order, and turns the result into a
prioritised production needs list.

**Background.** The project is informed by my experience in order operations at a UK distributor.
It is written from scratch and runs on **fully synthetic data**: no company data, files or code
are used. The scenario, company, customers, products, people and dates are fictional, and the
results below describe the synthetic dataset only.

**Stack:** Python 3.11+ · pandas · openpyxl (Excel output) · matplotlib · pytest

---

## The problem

Many small and mid-sized distributors run orders from a shared spreadsheet that is typed by
hand. The planning question is simple: *what must production make, and how urgently?* The
answer depends on several sources that are kept separately: the sales list, ERP stock, delivery
notes, the production plan, a key account's forecast and orders, and an order tracking board.

The scenario models four common problems with this setup:

1. **Dates.** In a spreadsheet set to UK format (day/month), a date typed month-first goes wrong
   quietly. 7 November typed as `11/07` becomes 11 July. 25 October typed as `10/25` is not a
   valid UK date, so it stays as text.
2. **Status drift.** Lines that have shipped are still marked *Open*, so demand looks bigger than
   it is. Other lines are marked *Done* although nothing has shipped.
3. **Stock counted more than once.** If each line is compared with the *whole* stock of its
   product, three open orders for 80 cases all look ready against 100 cases in stock.
4. **A tracking board that falls behind** the sales list: orders missing, statuses out of date.

## What the pipeline does

```
 sales list (typed by hand) ──► 1. data quality rules ──► clean list (fixes applied, duplicates removed)
                                                              │
 delivery-note export ───────────────────────────────► 2. dispatch check ──► what is really still open
 tracking board ─────────────────────────────────────► 3. board check
 ERP stock + key-account rest-of-week forecast ──────► 4. allocation by delivery date ──► ready / part / no stock
 production plan (work orders) ──────────────────────► 5. production needs ──► priority 1 / 2, pallets, plan coverage
                                                              │
                                              Excel control workbook + figures + summary.json
```

| Step | Module | What it answers |
|---|---|---|
| 1 | `quality.py` | Which lines are wrong, and what is the likely fix? 16 rules: swapped and text dates, code format, unknown codes, cases-per-pallet against the master, missing prices, totals, duplicates |
| 2 | `reconcile.py` | Which lines shipped but are still *Open*, which are *Done* with no delivery note, and where does the delivered quantity differ? |
| 3 | `reconcile.py` | Which orders are missing from the board or show a stale status? |
| 4 | `allocation.py` | Which open lines can really ship? Stock goes to the earliest delivery date first, held orders last, after reserving the key account's remaining weekly forecast |
| 5 | `production.py` | What to make: open demand in the horizon + key-account rest of week + safety cover − stock, rounded up to full pallets. Priority 1 = short for tomorrow. Checked against work orders |

**Detecting swapped dates without a second source.** Order numbers are issued in time order, so
the neighbouring orders tell you roughly when an order was placed. If an order date is far from
its neighbours and swapping day and month brings it back in line, it is flagged with the
swapped date as the fix. Delivery dates are checked the same way against a plausible lead time.

## Results on the synthetic dataset

1,401 sales list lines, 362 orders, 120 products, 60 customers, report date 20 Nov 2025.

| Finding | Number |
|---|---|
| Sales list lines with at least one data issue | **438 (31.3%)** |
| Open lines that look ready under the row-by-row stock check | 153 |
| ... of which are not ready once stock is allocated by delivery date | **19 (12.4%)** |
| Lines delivered but still marked *Open* | 49 |
| Pallets the needs list asks for if you trust the status column | **407** |
| Pallets actually needed after the dispatch check | **265** |
| Products that look short but are not (false shortages) | 8 |
| Orders missing from the tracking board (11 still open) | 34 |
| Shortages with no work order planned | 10 |
| Orders delivered on time and in full (OTIF) | **43%** of 284 |
| Key-account products the forecast regularly gets wrong in one direction | 8 of 24 |

| Data issues by rule | Readiness: row-by-row vs allocated |
|---|---|
| ![Data quality](reports/figures/01_data_quality.png) | ![Readiness](reports/figures/02_readiness_naive_vs_allocated.png) |

| Needs list with and without the dispatch check | Production needs |
|---|---|
| ![Before and after](reports/figures/03_needs_before_after.png) | ![Production needs](reports/figures/04_production_needs.png) |

The full output is in [`reports/control_tower_2025-11-20.xlsx`](reports/control_tower_2025-11-20.xlsx):
Summary, Production Needs, Open Orders, Dispatch Check, Board Check, Data Checks, Key Account
Week, Forecast Accuracy, OTIF (by order, customer and week) and Check Accuracy sheets, colour-coded and filterable.

## Do customers get their orders on time and in full?

An order is OTIF when **every line** was delivered in full by the agreed date. `kpis.py` scores
the orders due before the report date and measures lead time from order to last delivery.

![Service KPIs](reports/figures/07_service_kpis.png)

1. **Lateness is the main problem, not shortage.** OTIF is 43%. Of the 161 orders that failed,
   116 (72%) arrived complete but late, by a median of 3 working days. 39 were part delivered
   and 6 had nothing delivered.
2. **The definition changes the number.** Counted by line, the rate is 53%. One late line fails
   the whole order, so the order rate is lower, but it is closer to what the customer sees.
3. **Typed dates understate the service.** Taking the delivery dates as typed gives 41%. Five
   on-time orders wrongly look late, and 40 orders drop out because their date is text or was
   swapped into the future. The gap is small, but it went the same way on 20 other random seeds.
4. **Quote the range, not only the median.** Lead time has a median of 7 working days, but one
   order in ten takes more than 16.

20 orders are left out because an unknown code or a quantity mismatch means they cannot be
compared with the delivery notes. They are counted in the summary, not scored as failures.
The outcomes match the generator's own shipment record for all 284 scored orders.

## Is the key account's forecast worth planning on?

Production plans around the key account's weekly forecast, so its errors turn directly into
stock or shortages. `forecast.py` measures it over 25 complete weeks and 24 products.

![Forecast accuracy](reports/figures/06_forecast_accuracy.png)

| Method (same 17 weeks for all) | WAPE | Bias |
|---|---|---|
| Key account's forecast | 22.0% | +4.8% |
| Naive: last week's orders | 27.0% | +0.2% |
| Naive: average of last 4 weeks | 22.5% | +1.4% |
| **Forecast corrected for each product's recent bias** | **18.6%** | +0.2% |

1. **The total hides the problem.** Overall bias is about +5%, which looks fine. By product it
   runs from -25% to +81%. Six products are regularly over-forecast and two under-forecast, so
   one builds stock while another runs short. The +81% is a very small product (27 pallets in 25
   weeks), so it matters less than its percentage suggests.
2. **On this dataset the forecast is barely better than a 4-week average** (22.0% vs 22.5%).
   Without a baseline, 22% on its own would say nothing.
3. **A simple correction helps.** Scaling each product by its last 8 weeks of bias cuts the
   error by about 15%, using only information available before each week starts.

How stable is this? Over 20 other random seeds, the forecast beat the 4-week average in 17 and
the correction beat the raw forecast in 17. The generator gives each product a constant bias,
which is the best case for this correction. Real bias can drift, so it should be tested again on
real data. The production needs step still uses the uncorrected forecast.

## How good are the checks?

Because the data is synthetic, every injected problem is known and logged to
`data/truth/`. That makes it possible to score each check for recall (how many real problems
it caught) and precision (how often a flag points to a real problem).

![Check accuracy](reports/figures/05_check_accuracy.png)

**Read this with care.** The rules target common failure modes, and the generator injects
those same failure modes. So near-100% recall on them is expected and says little about
other data. Three results are more useful:

1. **Some errors break no rule.** A quantity typed as 210 instead of 120 is a valid, plausible
   number. No rule on the sales list can see it (0% recall). The delivery-note comparison
   catches 78% of them, but only after the goods have shipped. The better fix is at
   the source, for example an order form that shows the quantity in pallets and asks for
   confirmation when it is unusual for that customer.
2. **Every false alarm in the reconciliation came from an upstream data error.** The
   *Done, no delivery note* check has 62% precision, and the stale-status board check has
   81%. All 8 false alarms in the dispatch check and all 5 on the board trace back to an
   unknown product code, a missing order number or a wrong quantity, which broke the match with
   the delivery notes. The order of operations matters: fix data quality first, then reconcile.
3. **Business impact is in the dispatch check, not the rules.** Trusting the status column
   would have asked production for 54% more pallets than needed (407 vs 265).

| Check | Problem | Injected | Recall | Precision |
|---|---|---|---|---|
| Rules | Date typed month-first (delivery / order) | 250 / 45 lines | 100% | 100% |
| Rules | Cases per pallet typo | 48 | 100% | 100% |
| Rules | Quantity typo | 23 | **0%** | n/a |
| Dispatch | Delivered, still *Open* | 50 | 98% | 100% |
| Dispatch | *Done*, nothing shipped | 13 | 100% | **62%** |
| Dispatch | Quantity typo | 23 | 78% | 100% |
| Board | Missing on board | 34 orders | 100% | 100% |
| Board | Stale status | 22 orders | 95% | **81%** |

## Design decisions

- **Excel is the output, not a side effect.** Operations teams often work in Excel, so
  the deliverable is a workbook they can filter. Python is the engine, so the logic can be
  tested.
- **The checks read raw cells.** The sales list is loaded as text, exactly as exported,
  because the date problems are only visible in the raw values.
- **Suggest fixes, then use them.** Each flag carries a suggested fix where one exists.
  Downstream steps use the fixed dates and drop duplicate lines, which is what the operations
  person does after reviewing the Data Checks sheet.
- **What shipped wins over what the status says.** Open demand is ordered minus delivered,
  from the delivery notes. The status column is only used to raise exceptions.
- **The key account goes first.** Its remaining weekly forecast is reserved before stock is
  allocated to other customers. This can be turned off (`--no-reserve`).

## Limitations

- Synthetic data cannot show how the checks behave on failure modes I did not anticipate.
- No bank holidays in the working-day calendar.
- Production needs ignore production capacity and changeover time. They answer *what* and
  *how much*, not *when the line can run it*.
- OTIF is measured against the latest agreed date, because the sales list does not keep the
  original one. A date that was moved, or set when a held order was released, hides a delay.
  Orders still on hold are not scored.
- Lead time covers completed orders only. Slow orders that are still open are missing from it,
  so the true figure is probably longer.
- A delivery-note export is a snapshot. Lines shipped after the export look open until the
  next one.

## Roadmap (v2)

- **XmR control chart** for daily order intake, to separate real changes from normal noise.
- **Use the corrected forecast** in the production needs step, and measure what it changes.

## Project structure

```
order-operations-control-tower/
├── src/control_tower/
│   ├── generator.py    # synthetic business + observed files with injected, logged problems
│   ├── quality.py      # 16 data quality rules on raw cells, suggested fixes, clean list
│   ├── reconcile.py    # sales list vs delivery notes; sales list vs tracking board
│   ├── allocation.py   # stock allocated by delivery date vs the row-by-row check
│   ├── production.py   # key-account rest of week, production needs, plan coverage
│   ├── forecast.py     # forecast accuracy: WAPE, bias, naive baselines, bias correction
│   ├── kpis.py         # OTIF by order, customer and week; order-to-delivery lead time
│   ├── evaluation.py   # recall and precision of every check against ground truth
│   ├── pipeline.py     # runs every step, before/after comparison
│   ├── report.py       # Excel workbook, figures, summary.json
│   ├── workdays.py     # working-day helpers
│   └── cli.py          # control-tower generate | run
├── data/               # synthetic inputs (CSV) and data/truth/ ground truth
├── reports/            # workbook, figures, summary.json
└── tests/              # 45 tests
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

control-tower generate --seed 42          # writes data/
control-tower run --as-of 2025-11-20      # writes reports/
pytest -q
```

Options for `run`: `--horizon-days` (default 10), `--safety-days` (default 2, in days of
key-account demand), `--no-reserve`.

## Putting it into practice

The analysis is the easy part. A workbook like this only helps if the people who own the
process use it every day, so it has to fit their routine (paste three exports, read one
summary) and be built with them, not for them. I would also measure the before and after
from day one: the time the morning routine takes and the number of corrections per order are
what make the result visible.

## License

MIT
