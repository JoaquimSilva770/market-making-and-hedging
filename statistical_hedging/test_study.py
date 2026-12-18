import unittest

try:
    import numpy as np
    from numpy.testing import assert_allclose

    from statistical_hedging.study import (
        ALPHAS,
        SIGMA,
        break_even,
        compare_models,
        generate_data,
        population_variances,
        sample_variances,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"numpy", "sklearn"}:
        raise
    raise unittest.SkipTest("Install statistical_hedging/requirements.txt for ridge tests") from exc


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = generate_data()
        cls.result = compare_models(cls.x, cls.y)

    def test_holdout_errors_and_penalties(self):
        self.assertEqual(self.x.shape, (150, 3))
        self.assertEqual(self.result.alpha, 0.05)
        scores = self.result.cv_mse
        self.assertEqual(min(scores, key=scores.get), 0.5)
        for name, expected in [
            ("Training mean", 3.20706448),
            ("OLS", 1.83577134),
            ("Ridge", 1.83590214),
        ]:
            self.assertAlmostEqual(self.result.test_mse[name], expected)

    def test_ols_with_explicit_intercept(self):
        design = np.column_stack((np.ones(len(self.x)), self.x))
        weights = np.linalg.lstsq(design[:90], self.y[:90], rcond=None)[0]
        errors = self.y[120:] - design[120:] @ weights
        self.assertAlmostEqual(self.result.test_mse["OLS"], errors @ errors / 30)

    def test_hedge_from_training_normal_equations(self):
        x, y = self.x[:90], self.y[:90]
        scale = x.std(axis=0)
        z = (x - x.mean(axis=0)) / scale
        weights = np.linalg.solve(z.T @ z + 0.05 * np.eye(3), z.T @ (y - y.mean()))
        assert_allclose(self.result.ratios, weights / scale, atol=1e-12)
        assert_allclose(self.result.ratios, [1.572334, -0.036805, 0.061324], atol=5e-7)

    def test_fold_scores_with_local_scaling(self):
        x, y = self.x[:90], self.y[:90]
        for alpha in ALPHAS:
            errors = []
            for fold in np.array_split(np.arange(90), 3):
                fit = np.ones(90, dtype=bool)
                fit[fold] = False
                z = (x - x[fit].mean(axis=0)) / x[fit].std(axis=0)
                mean = y[fit].mean()
                w = np.linalg.solve(
                    z[fit].T @ z[fit] + alpha * np.eye(3), z[fit].T @ (y[fit] - mean)
                )
                errors.extend(y[fold] - mean - z[fold] @ w)
            self.assertAlmostEqual(self.result.cv_mse[alpha], np.mean(np.square(errors)))

    def test_holdout_cannot_change_selection_or_fit(self):
        for field in ("target", "features"):
            with self.subTest(field=field):
                x, y = self.x.copy(), self.y.copy()
                if field == "target":
                    y[120:] += 1000
                else:
                    x[120:] *= 1000
                changed = compare_models(x, y)
                self.assertEqual(changed.alpha, self.result.alpha)
                self.assertEqual(changed.validation_mse, self.result.validation_mse)
                self.assertEqual(changed.cv_mse, self.result.cv_mse)
                assert_allclose(changed.ratios, self.result.ratios)
                self.assertNotEqual(changed.test_mse["Ridge"], self.result.test_mse["Ridge"])

    def test_paired_sample_stress(self):
        x, y, h = self.x[120:], self.y[120:], self.result.ratios
        for s, expected in [(1, (3.22489308, 1.89706495)), (0, (1.91121663, 4.47659588))]:
            before, after = sample_variances(x, y, h, s)
            assert_allclose([before, after], expected)
            exposure = y - (1 - s) * (x @ np.array([1.8, -0.05, 0.08]))
            cov = np.cov(np.column_stack((exposure, x)), rowvar=False)
            positions = np.r_[1, -h]
            self.assertAlmostEqual(after, positions @ cov @ positions)

    def test_column_vectors_cannot_broadcast_across_observations(self):
        x, y, h = self.x, self.y, self.result.ratios
        with self.assertRaises(ValueError):
            compare_models(x, y[:, None])
        with self.assertRaises(ValueError):
            sample_variances(x, y[:, None], h, 1)
        with self.assertRaises(ValueError):
            sample_variances(x, y, h[:, None], 1)
        with self.assertRaises(ValueError):
            sample_variances(x[:1], y[:1], h, 1)
        with self.assertRaises(ValueError):
            population_variances(h[:, None], 1)
        with self.assertRaises(ValueError):
            break_even(h[:, None])

    def test_population_from_independent_shocks(self):
        # Rows give the instruments' loadings on three independent unit shocks.
        loadings = np.array([[1, 0, 0], [15 * 0.75, 15 * 0.65, 0], [0, 0, 8]])
        assert_allclose(SIGMA, loadings @ loadings.T)
        h = self.result.ratios
        for s in np.linspace(0, 1, 11):
            target = s * np.array([1.8, -0.05, 0.08]) @ loadings
            residual = target - h @ loadings
            assert_allclose(
                population_variances(h, s),
                [2.25 + target @ target, 2.25 + residual @ residual],
            )

    def test_break_even_and_direction(self):
        h = self.result.ratios
        crossing = break_even(h)
        self.assertAlmostEqual(crossing, 0.44505972)
        before, after = population_variances(h, crossing)
        self.assertAlmostEqual(before, after)
        self.assertLess(*population_variances(h, crossing - 0.001))
        self.assertGreater(*population_variances(h, crossing + 0.001))
        with self.assertRaises(ValueError):
            break_even(-h)
