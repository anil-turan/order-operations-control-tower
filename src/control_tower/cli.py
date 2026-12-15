"""Command line: ``control-tower generate`` and ``control-tower run``."""

from __future__ import annotations

import argparse
import json

from .generator import GeneratorConfig, generate, write_dataset
from .pipeline import Settings, load_inputs, run
from .report import write_reports


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="control-tower", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write a synthetic dataset")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--as-of", default="2025-11-20")

    r = sub.add_parser("run", help="run all checks and write the workbook and figures")
    r.add_argument("--data", default="data")
    r.add_argument("--out", default="reports")
    r.add_argument("--as-of", default="2025-11-20")
    r.add_argument("--horizon-days", type=int, default=10)
    r.add_argument("--safety-days", type=float, default=2)
    r.add_argument("--no-reserve", action="store_true",
                   help="do not reserve stock for the key account's rest-of-week forecast")

    args = p.parse_args(argv)
    if args.cmd == "generate":
        write_dataset(generate(GeneratorConfig(seed=args.seed, as_of=args.as_of)), args.out)
        print(f"Synthetic dataset written to {args.out}/")
        return 0

    settings = Settings(as_of=args.as_of, horizon_days=args.horizon_days,
                        safety_days=args.safety_days, reserve_key_account=not args.no_reserve)
    result = run(load_inputs(args.data), settings)
    paths = write_reports(result, args.out)
    print(json.dumps({k: v for k, v in result.summary().items()
                      if k in ("production_needs", "needs_without_dispatch_check")}, indent=2))
    print(f"\nWorkbook: {paths['workbook']}\nFigures:  {paths['figures']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
