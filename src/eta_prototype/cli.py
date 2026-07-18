from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_baseline_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate leakage-safe ETA baselines on NYC TLC data.")
    parser.add_argument("--input", required=True, type=Path, help="Monthly Yellow Taxi Parquet file")
    parser.add_argument("--output", required=True, type=Path, help="JSON evaluation report")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit")
    parser.add_argument("--validation-days", type=int, default=7)
    parser.add_argument("--min-group-count", type=int, default=20)
    parser.add_argument("--expected-month", default=None, help="YYYY-MM; inferred from the standard filename when omitted")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_baseline_pipeline(
        args.input,
        max_rows=args.max_rows,
        validation_days=args.validation_days,
        min_group_count=args.min_group_count,
        expected_month=args.expected_month,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
