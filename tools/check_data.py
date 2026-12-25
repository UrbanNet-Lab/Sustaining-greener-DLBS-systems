"""Validate public sample shapes and, optionally, compare them with authorized local orders.

No network calls, extraction, printing of records or writes. Inputs may be plain CSVs or
single-city ZIPs in the order directory. Coordinates are compared at ten decimal places.
"""
import argparse
import csv
from contextlib import contextmanager
from decimal import Decimal
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

PUBLIC = Path(__file__).resolve().parents[1] / "data"
KEYS = ("bikeid", "start_time", "end_time", "start_lng", "start_lat", "end_lng", "end_lat")
SOURCES = {
    "BEIJING": ("Mobike_bj2", ("orderid", "userid", "bikeid", "biketype", *KEYS[1:])),
    "SHANGHAI": ("lak3", ("orderid", "userid", "bikeid", "count_bike", "start_time", "end_time",
                          "start_location_x", "start_location_y", "end_location_x", "end_location_y")),
    "CHENGDU": ("mobai_cd3", KEYS),
    "XI'AN": ("mobai_xa3", KEYS),
    "XIAMEN": ("dc_xm3", KEYS),
}
ALIASES = {"starttime": "start_time", "endtime": "end_time", "start_x": "start_lng",
           "start_y": "start_lat", "end_x": "end_lng", "end_y": "end_lat"}


@contextmanager
def original(directory, name):
    plain = directory / (name + ".csv")
    if plain.exists():
        with plain.open(encoding="utf-8-sig", newline="") as f:
            yield f
    else:
        with ZipFile(directory / (name + ".zip")) as archive:
            with archive.open(plain.name) as member, TextIOWrapper(member, encoding="utf-8-sig", newline="") as f:
                yield f


def normalized(row, fields):
    keys = tuple(row[key] for key in fields[:-4])
    coords = tuple(Decimal(row[key]).quantize(Decimal("0.0000000001")) for key in fields[-4:])
    if not all(keys) or not all(d.is_finite() and abs(d) <= bound for d, bound in zip(coords, [180, 90, 180, 90])):
        raise ValueError("Incomplete fields or invalid coordinates")
    return keys, coords


def check(city, orders=None):
    stem, fields = SOURCES[city]
    with (PUBLIC / f"SAMPLE_{city}.CSV").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError("Unexpected public sample columns")
        rows = [normalized(row, fields) for row in reader]
    if len(rows) != 3000:
        raise ValueError(f"Expected 3000 sample rows, found {len(rows)}")
    if orders:
        with original(orders, stem) as f:
            reader = csv.DictReader(f)
            reader.fieldnames = [ALIASES.get(k, k) for k in reader.fieldnames]
            for pos, expected in enumerate(rows, 1):
                actual = next(reader, None)
                if actual is None or normalized(actual, fields) != expected:
                    raise ValueError(f"Source mismatch at row {pos}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, help="Optional local order directory")
    args = parser.parse_args()
    for city in SOURCES:
        try:
            count = check(city, args.orders)
        except Exception as exc:
            raise SystemExit(f"{city}: validation failed ({type(exc).__name__})") from None
        print(city, count, "source rows matched" if args.orders else "sample rows checked")
