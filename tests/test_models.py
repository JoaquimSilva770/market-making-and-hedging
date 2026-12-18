import math
import subprocess
import tempfile
import unittest
from itertools import pairwise, product
from pathlib import Path

from models import delta_hedged_pnl, fair_quotes, hedge_steps


class ModelTests(unittest.TestCase):
    def close(self, actual, expected):
        self.assertTrue(
            math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-10),
            f"{actual} != {expected}",
        )

    def test_bid_and_ask(self):
        for p, a, bid, ask in [
            (0.5, 0, 50, 50),
            (0.5, 0.2, 40, 60),
            (0.5, 0.4, 30, 70),
            (0.5, 0.8, 10, 90),
            (0.6, 0.2, 50, 900 / 13),
            (0.4, 0.2, 400 / 13, 50),
            (0.25, 0.5, 10, 50),
            (0.75, 0.5, 50, 90),
            (0.6, 0, 60, 60),
            (0.3, 0, 30, 30),
            (0.6, 1, 0, 100),
            (0, 0.2, 0, 0),
            (1, 0.2, 100, 100),
        ]:
            with self.subTest(p=p, a=a):
                actual_bid, actual_ask = fair_quotes(p, a)
                self.close(actual_bid, bid)
                self.close(actual_ask, ask)

    def test_prior_mirror_and_order_weights(self):
        for p, a in product([0, 0.01, 0.25, 0.5, 0.6, 0.99, 1], [0, 0.2, 0.8, 1]):
            if a == 1 and p in (0, 1):
                continue
            with self.subTest(p=p, a=a):
                bid, ask = fair_quotes(p, a)
                self.assertLessEqual(bid, 100 * p + 1e-10)
                self.assertGreaterEqual(ask, 100 * p - 1e-10)
                other_bid, other_ask = fair_quotes(1 - p, a)
                self.close(bid, 100 - other_ask)
                self.close(ask, 100 - other_bid)
                buy = a * p + (1 - a) / 2
                self.close((1 - buy) * bid + buy * ask, 100 * p)

    def test_impossible_orders_and_invalid_probabilities(self):
        for p in (0, 1):
            with self.assertRaisesRegex(ValueError, "both order directions"):
                fair_quotes(p, 1)
        for bad in (-0.01, 1.01, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                fair_quotes(bad, 0.2)
            with self.assertRaises(ValueError):
                fair_quotes(0.6, bad)

    def test_rebalance_and_both_legs(self):
        path = [96.2, 96.7, 96.2]
        before = path.copy()
        up, down = hedge_steps(path, 30, 0.4, 0.2, 2500)
        self.assertEqual(up, (96.2, 96.7, 0.4, 12, -16875, 15000, 0.5))
        self.assertEqual(down, (96.7, 96.2, 0.5, 15, 16875, -18750, 0.4))
        self.close(up.net, -1875)
        self.close(down.net, -1875)
        other = hedge_steps(path, 30, 0.7, 0.2, 2500)[0]
        self.close(other.futures_held, 21)
        self.close(other.futures_pnl, 26250)
        self.close(other.short_calls_pnl, -28125)
        self.close(delta_hedged_pnl(path, 30, 0.7, 0.2, 2500), -3750)
        self.assertEqual(path, before)

    def test_hedged_pnl(self):
        trip = [96.2, 96.7, 96.2]
        for path, expected in [
            ([96.2], 0),
            ([96.2] * 3, 0),
            ([96.2, 96.7], -1875),
            ([96.2, 95.7], -1875),
            ([96.2, 96.45, 96.7], -937.5),
            (trip, -3750),
            (trip + trip[1:], -7500),
        ]:
            self.close(delta_hedged_pnl(path, 30, 0.4, 0.2, 2500), expected)
        self.close(delta_hedged_pnl(trip, 3, 0.4, 0.2, 2500), -375)
        self.close(delta_hedged_pnl(trip, 30, 0.4, 0, 2500), 0)
        self.close(delta_hedged_pnl([100, 101, 99, 100], 10, 0.4, 0.1, 1), -3)

    def test_squared_moves(self):
        for path in product([99.9, 100, 100.25], repeat=4):
            squares = math.fsum((b - a) ** 2 for a, b in pairwise(path))
            for gamma in (0, 0.12, 0.2):
                expected = -0.5 * 7 * 1250 * gamma * squares
                self.close(delta_hedged_pnl(path, 7, 0.37, gamma, 1250), expected)

    def test_invalid_hedges(self):
        with self.assertRaises(ValueError):
            hedge_steps([], 1, 0.4, 0.2, 1)
        for count in (True, 1.5, 0, -1):
            with self.assertRaises(ValueError):
                hedge_steps([100], count, 0.4, 0.2, 1)
        for params in [(2, 1.2, 0.2, 1), (2, 0.4, -0.2, 1), (2, 0.4, 0.2, 0)]:
            with self.assertRaises(ValueError):
                hedge_steps([100], *params)
        for bad in (math.inf, -math.inf, math.nan):
            for path in ([bad], [100, bad]):
                with self.assertRaises(ValueError):
                    hedge_steps(path, 1, 0.4, 0.2, 1)
            for params in [(1, bad, 0.2, 1), (1, 0.4, bad, 1), (1, 0.4, 0.2, bad)]:
                with self.assertRaises(ValueError):
                    hedge_steps([100], *params)

    def test_cpp_cases(self):
        source = Path(__file__).with_suffix(".cpp")
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "checks"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-DNDEBUG",
                    str(source),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            cases = subprocess.check_output([binary, "--cases"], text=True)

        quotes = hedges = 0
        for line in cases.splitlines():
            kind, *args = line.split()
            with self.subTest(case=line):
                if kind == "quote":
                    p, a, bid, ask = map(float, args)
                    py_bid, py_ask = fair_quotes(p, a)
                    self.close(py_bid, bid)
                    self.close(py_ask, ask)
                    quotes += 1
                else:
                    self.assertEqual(kind, "hedge")
                    delta, gamma, multiplier, pnl, *path = map(float, args[1:])
                    self.close(delta_hedged_pnl(path, int(args[0]), delta, gamma, multiplier), pnl)
                    hedges += 1
        self.assertEqual((quotes, hedges), (13, 11))

    def test_certain_payoff_has_no_spread(self):
        for share in (0.3, 0.9, 0.99999):
            self.assertEqual(fair_quotes(1, share), (100, 100))
