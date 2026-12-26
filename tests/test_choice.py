import ast
import contextlib
import io
import random
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "simulation"))
import run_choice as choice

TRIPS = ROOT / "examples" / "synthetic_trips.csv"
RANKS = ROOT / "examples" / "synthetic_ranks.csv"


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.trips = choice.read_trips(TRIPS)

    def test_all_modes_reproduce_with_seed(self):
        for mode in choice.PREFIX:
            with self.subTest(mode=mode):
                def draw():
                    return choice.simulate(self.trips, mode, 0.0025, random.Random(42), [3, 5, 6])
                bikes = draw()
                self.assertEqual(bikes, draw())
                self.assertEqual(len(bikes), 6)
                self.assertTrue(set(bikes) <= {101, 102, 103})

    def test_empirical_only_first_rank_and_position_updates(self):
        bikes = choice.simulate(self.trips, "empirical", 0.0025, random.Random(42), [1])
        self.assertEqual(bikes[:2], [101, 102])

    def test_no_nearby_bike(self):
        trips = self.trips.iloc[:2].copy()
        trips.loc[1, "BikeID"] = 101
        self.assertEqual(choice.simulate(trips, "spatial", 0.001, random.Random(4)), [101, None])

    def test_rank_frequencies(self):
        self.assertEqual(choice.rank_weights(RANKS, "rank_300"), [3, 5, 6])
        with self.assertRaises(ValueError):
            choice.rank_weights(RANKS, "missing")

    def test_input_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "reverse.csv"
            self.trips.iloc[::-1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Sort"):
                choice.read_trips(path)

    def test_cli_columns_and_protected_output(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "simulation5.csv"
            args = ["run_choice.py", "--mode", "empirical", "--trips", str(TRIPS),
                    "--ranks", str(RANKS), "--output", str(out)]
            with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                choice.main()
                before = out.read_bytes()
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    choice.main()
            self.assertEqual(before, out.read_bytes())
            data = pd.read_csv(out)
            self.assertEqual(list(data), choice.TRIP_FIELDS + [f"bikeid_com_t{i}" for i in range(1, 11)])
            self.assertEqual(len(data), 6)

    def test_ten_run_rank_mean_and_legacy_default(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "simulation5.csv"
            frame = self.trips.iloc[:1].copy()
            for i in range(1, 11):
                frame[f"bikeid_com_t{i}"] = 101
            frame.to_csv(path, index=False)
            for flag, expected in [([], 0.1), (["--average-runs"], 1.0)]:
                out = Path(temp) / f"share-{expected}.csv"
                subprocess.run([sys.executable, "-B", str(ROOT / "code" / "scaling.py"),
                                "--input", str(path), "--output", str(out), *flag], check=True)
                self.assertEqual(pd.read_csv(out).visit_share.tolist(), [expected])

    def test_source_syntax(self):
        for path in (ROOT / "code").rglob("*.py"):
            with self.subTest(script=path.name):
                ast.parse(path.read_bytes(), filename=str(path))


if __name__ == "__main__":
    unittest.main()
