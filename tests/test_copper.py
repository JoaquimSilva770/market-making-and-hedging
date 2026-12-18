import math
import unittest

from copper import black76, payoffs


class CopperTests(unittest.TestCase):
    def test_expiry(self):
        cases = [
            (3.9, 0, 0),
            (4.0, 0, 0),
            (4.05, 1000, 500),
            (4.10, 1000, 1000),
            (4.20, 1000, 1000),
        ]
        for price, expected_digital, expected_spread in cases:
            digital, spread = payoffs(price, 4, 0.10, 1000)
            self.assertEqual(digital, expected_digital)
            self.assertAlmostEqual(spread, expected_spread)

    def test_replication_bounds(self):
        for tick in range(3900, 4201):
            price = tick / 1000
            digital, wide = payoffs(price, 4, 0.10, 1000)
            _, narrow = payoffs(price, 4, 0.01, 1000)
            self.assertTrue(0 <= wide <= narrow <= digital <= 1000)
            self.assertEqual(wide < digital, 4 < price < 4.10)
            self.assertEqual(narrow < digital, 4 < price < 4.01)
            call_difference = max(price - 4, 0) - max(price - 4.10, 0)
            self.assertAlmostEqual(wide, 10000 * call_difference)

    def test_black76(self):
        for width, spread, gap, probability in [
            (0.10, 428.420725, 27.159946, 0.0549884337),
            (0.01, 452.829845, 2.750826, 0.0056091983),
        ]:
            result = black76(4, 4, width, 1000, 0.5, 0.25, 0.04)
            self.assertAlmostEqual(result.digital_pv, 455.580671, delta=1e-6)
            self.assertAlmostEqual(result.spread_pv, spread, delta=1e-6)
            self.assertAlmostEqual(result.gap_pv, gap, delta=1e-6)
            self.assertAlmostEqual(result.partial_probability, probability, delta=1e-8)
            self.assertTrue(0 < result.spread_pv < result.digital_pv < 1000)

    def test_narrow_spread_converges_from_below(self):
        scale = 0.25 * math.sqrt(0.5)
        density = math.exp(-scale**2 / 8) / (4 * scale * math.sqrt(2 * math.pi))
        previous = math.inf
        for width in (1e-3, 1e-5, 1e-8, 1e-10, 1e-12):
            values = black76(4, 4, width, 1000, 0.5, 0.25, 0.04)
            self.assertLess(values.gap_pv, previous)
            self.assertGreaterEqual(values.gap_pv, 0)
            self.assertAlmostEqual(values.partial_probability / width, density, delta=0.0002)
            expected_gap = 1000 * math.exp(-0.02) * width * density / 2
            self.assertAlmostEqual(values.gap_pv, expected_gap, delta=expected_gap * 0.001)
            previous = values.gap_pv

    def test_narrow_spread_far_above_strike(self):
        values = black76(24, 4, 1e-8, 1000, 1, 0.25, 0.02)
        self.assertGreaterEqual(values.gap_pv, 0)
        self.assertGreater(values.partial_probability, 0)

    def test_invalid_terms(self):
        for index in range(7):
            for bad in (math.nan, math.inf, -math.inf, 0, -0.1):
                if index == 6 and math.isfinite(bad):
                    continue  # Zero and negative rates are valid.
                params = [4, 4, 0.10, 1000, 0.5, 0.25, 0.04]
                params[index] = bad
                with self.assertRaises(ValueError):
                    black76(*params)
        for width in (0, -0.10, math.nan, 1e-20):
            with self.assertRaises(ValueError):
                payoffs(4, 4, width, 1000)
