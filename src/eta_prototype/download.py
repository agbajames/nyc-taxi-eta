from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path


BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"


def download_month(month: str, output: Path) -> None:
    year, month_number = month.split("-", maxsplit=1)
    if len(year) != 4 or len(month_number) != 2 or not year.isdigit() or not month_number.isdigit():
        raise ValueError("month must use YYYY-MM format")
    if not 1 <= int(month_number) <= 12:
        raise ValueError("month number must be between 01 and 12")
    url = f"{BASE_URL}/yellow_tripdata_{year}-{month_number}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "nyc-taxi-eta-prototype/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, output.open("wb") as target:
        shutil.copyfileobj(response, target)


def download_url(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "nyc-taxi-eta-prototype/0.2"})
    with urllib.request.urlopen(request, timeout=120) as response, output.open("wb") as target:
        shutil.copyfileobj(response, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download one official NYC TLC Yellow Taxi month.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--month", help="Yellow Taxi month in YYYY-MM format")
    source.add_argument("--taxi-zones", action="store_true", help="Download the official taxi-zone ZIP")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.taxi_zones:
        download_url(ZONES_URL, args.output)
    else:
        download_month(args.month, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
