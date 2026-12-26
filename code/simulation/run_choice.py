"""Run the five bike-choice experiments on preprocessed trips, without changing the input files."""
import argparse
from bisect import bisect_right
from itertools import accumulate
from math import isfinite
from pathlib import Path
from random import Random

import pandas as pd
from rtree import index

TRIP_FIELDS = ["BikeID", "StartTime", "EndTime", "StartLng", "StartLat",
               "EndLng", "EndLat", "d(km)", "duration"]
PREFIX = {"random": "bikeid_random", "spatial": "bikeid_near_t",
          "newest": "bikeid_new_t", "top10": "bikeid_com_t", "empirical": "bikeid_com_t"}


def read_trips(path, limit=None):
    # Only read simulation columns. Never propagate passenger or trip identifiers.
    trips = pd.read_csv(path, usecols=TRIP_FIELDS, nrows=limit)[TRIP_FIELDS]
    if trips.empty or trips[TRIP_FIELDS[:7]].isna().any().any():
        raise ValueError("Expected nonempty trips with complete IDs, times and coordinates")
    if not pd.api.types.is_integer_dtype(trips.BikeID) or not trips.BikeID.between(0, 2**63 - 1).all():
        raise ValueError("BikeID must be a nonnegative signed 64-bit integer")
    for name in TRIP_FIELDS[3:7]:
        bound = 180 if name.endswith("Lng") else 90
        if not trips[name].between(-bound, bound).all():
            raise ValueError(f"Invalid {name}")
    for name in ("StartTime", "EndTime"):
        trips[name] = pd.to_datetime(trips[name], errors="raise")
    if not trips.StartTime.is_monotonic_increasing or (trips.EndTime < trips.StartTime).any():
        raise ValueError("Sort by StartTime and check that EndTime is not earlier than StartTime")
    return trips


def rank_weights(path, column):
    ranks = pd.read_csv(path, usecols=[column])[column].dropna()
    if ranks.empty or not ((ranks >= 1) & (ranks % 1 == 0)).all():
        raise ValueError(f"{column} must contain positive integer ranks")
    # The archived simulation444.py used the sorted observed frequencies, skipping missing ranks.
    return list(accumulate(int(n) for n in ranks.value_counts().sort_index().values))


def minutes(t):
    # Preserve the historical month/day/minute convention for the September 2020 experiments.
    return ((t.month * 30 + t.day) * 24 + t.hour) * 60 + t.minute


def point(coords):
    return (*coords, *coords)


def simulate(trips, mode, radius, rng, weights=None, initial_time="2020-09-13 23:30:00"):
    fleet = trips.drop_duplicates("BikeID")
    locations = dict(zip(fleet.BikeID, zip(fleet.StartLng, fleet.StartLat)))
    if mode == "random":
        ids = sorted(locations)
        return [rng.choice(ids) for _ in range(len(trips))]
    if mode == "empirical" and not weights:
        raise ValueError("Empirical choice requires rank frequencies")
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Search half-width must be positive and finite")
    uses = dict.fromkeys(locations, 1)
    initial = pd.Timestamp(initial_time)
    if mode in ("top10", "empirical") and (
        initial.year != trips.StartTime.iloc[0].year or initial > trips.StartTime.iloc[0]
        or trips.EndTime.max().year != initial.year
    ):
        raise ValueError("Set --initial-time to a time before the trips in the same calendar year")
    last = dict.fromkeys(locations, minutes(initial))
    spatial = index.Index()
    chosen = []
    try:
        for bike, coords in locations.items():
            spatial.insert(bike, point(coords))
        for row in trips.itertuples(index=False):
            x, y = row.StartLng, row.StartLat
            box = tuple(round(v, 4) for v in (x-radius, y-radius, x+radius, y+radius))
            candidates = list(spatial.intersection(box))
            if not candidates:
                chosen.append(None)
                continue
            if mode == "spatial":
                bike = rng.choice(sorted(candidates))
            else:
                now = minutes(row.StartTime)
                if mode == "newest":
                    candidates.sort(key=lambda b: (uses[b], b))
                else:
                    candidates.sort(key=lambda b: (uses[b] * (now - last[b]), b))
                if mode == "empirical":
                    k = min(len(candidates), len(weights))
                    draw = rng.randrange(weights[k-1])
                    bike = candidates[bisect_right(weights, draw, hi=k)]
                else:
                    bike = rng.choice(candidates[:10])
            chosen.append(bike)
            spatial.delete(bike, point(locations[bike]))
            locations[bike] = (row.EndLng, row.EndLat)
            spatial.insert(bike, point(locations[bike]))
            uses[bike] += 1
            last[bike] = minutes(row.EndTime)
    finally:
        spatial.close()
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trips", type=Path, required=True)
    parser.add_argument("--mode", choices=PREFIX, required=True)
    parser.add_argument("--ranks", type=Path, help="Rank frequency source for empirical mode")
    parser.add_argument("--rank-column", default="rank_300")
    parser.add_argument("--radius", type=float, help="Search square half-width in degrees")
    parser.add_argument("--initial-time", default="2020-09-13 23:30:00")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Use the first N rows, for pipeline checks only")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path, preferably outside Git")
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeats and --limit must be positive")
    if args.mode == "empirical" and not args.ranks:
        parser.error("empirical mode requires --ranks")
    if args.output.exists():
        parser.error("Output exists. Choose a new file.")
    radius = args.radius if args.radius is not None else {
        "top10": 0.003, "empirical": 0.0025
    }.get(args.mode, 0.001)
    trips = read_trips(args.trips, args.limit)
    weights = rank_weights(args.ranks, args.rank_column) if args.mode == "empirical" else None
    rng = Random(args.seed)
    result = trips.copy()
    for i in range(1, args.repeats + 1):
        values = simulate(trips, args.mode, radius, rng, weights, args.initial_time)
        result[PREFIX[args.mode] + str(i)] = pd.array(values, dtype="Int64")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, mode="x", index=False)
    print(f"{args.mode}: {len(result)} trips, {args.repeats} repeats, seed={args.seed}, output={args.output}")


if __name__ == "__main__":
    main()
