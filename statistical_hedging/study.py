"""Fit a ridge hedge once, then vary the exposure it is supposed to offset."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ALPHAS = (0.05, 0.5, 5.0, 50.0)
BETA = np.array([1.8, -0.05, 0.08])
NOISE_SD = 1.5
SIGMA = np.array([
    [1.0, 11.25, 0.0],
    [11.25, 221.625, 0.0],
    [0.0, 0.0, 64.0],
])


def generate_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(17)
    n = 150
    x1 = rng.normal(size=n)
    x2 = 15 * (0.75 * x1 + rng.normal(scale=0.65, size=n))
    x3 = rng.normal(loc=50, scale=8, size=n)
    x = np.column_stack((x1, x2, x3))
    y = 6 + BETA[0] * x1 + BETA[1] * x2 + BETA[2] * x3 + rng.normal(scale=NOISE_SD, size=n)
    return x, y


@dataclass
class Results:
    validation_mse: dict[float, float]
    cv_mse: dict[float, float]
    alpha: float
    ratios: np.ndarray
    test_mse: dict[str, float]


def compare_models(x: np.ndarray, y: np.ndarray) -> Results:
    if x.shape != (150, 3) or y.shape != (150,):
        raise ValueError("The 90/30/30 split requires X shaped (150, 3) and y shaped (150,)")
    x_train, x_val, x_test = x[:90], x[90:120], x[120:]
    y_train, y_val, y_test = y[:90], y[90:120], y[120:]
    validation_mse = {}
    cv_mse = {}
    models = {}
    folds = KFold(n_splits=3, shuffle=False)

    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        # Cross-validation clones the entire pipeline, including the scaler.
        scores = cross_val_score(
            model, x_train, y_train, cv=folds, scoring="neg_mean_squared_error"
        )
        cv_mse[alpha] = float(-scores.mean())
        models[alpha] = model.fit(x_train, y_train)
        validation_mse[alpha] = mean_squared_error(y_val, model.predict(x_val))

    # Keep the original 90-row fit. The fold scores are a separate comparison.
    selected = min(validation_mse, key=validation_mse.get)
    ridge = models[selected]
    ratios = ridge["ridge"].coef_ / ridge["standardscaler"].scale_
    ols = LinearRegression().fit(x_train, y_train)
    test_mse = {
        "Training mean": mean_squared_error(y_test, np.full(len(y_test), y_train.mean())),
        "OLS": mean_squared_error(y_test, ols.predict(x_test)),
        "Ridge": mean_squared_error(y_test, ridge.predict(x_test)),
    }
    return Results(validation_mse, cv_mse, selected, ratios, test_mse)


def sample_variances(
    x_test: np.ndarray, y_test: np.ndarray, h: np.ndarray, s: float
) -> tuple[float, float]:
    if x_test.ndim != 2 or x_test.shape[1] != 3 or h.shape != (3,):
        raise ValueError("Expected three instruments and a vector of three hedge ratios")
    if y_test.shape != (len(x_test),) or len(x_test) < 2:
        raise ValueError("Expected a target vector matching at least two rows of instrument moves")
    # Remove part of the original exposure without drawing new shocks.
    exposure = y_test - (1 - s) * (x_test @ BETA)
    residual = exposure - x_test @ h
    return float(exposure.var(ddof=1)), float(residual.var(ddof=1))


def population_variances(h: np.ndarray, s: float) -> tuple[float, float]:
    if h.shape != (3,):
        raise ValueError("Expected a vector of three hedge ratios")
    exposure = s * BETA
    residual = exposure - h
    unhedged = NOISE_SD**2 + exposure @ SIGMA @ exposure
    hedged = NOISE_SD**2 + residual @ SIGMA @ residual
    return float(unhedged), float(hedged)


def break_even(h: np.ndarray) -> float:
    if h.shape != (3,):
        raise ValueError("Expected a vector of three hedge ratios")
    covariance = h @ SIGMA @ BETA
    if covariance <= 0:
        raise ValueError("A positive break-even requires positive hedge covariance")
    return float((h @ SIGMA @ h) / (2 * covariance))


def plot_variance(h: np.ndarray, path: Path) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    grid = np.linspace(0, 1, 201)
    unhedged, hedged = np.array([population_variances(h, s) for s in grid]).T
    threshold = break_even(h)
    crossing, _ = population_variances(h, threshold)

    fig = Figure(figsize=(8, 4.3), layout="constrained")
    ax = fig.subplots()
    ax.set(xlim=(0, 1), ylim=(2, 4.6), ylabel="Population variance")
    ax.set_xlabel("Share of the original exposure remaining", labelpad=9)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E0E6EA")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#A3B1BA")
    ax.plot(grid, unhedged, color="#294D81", lw=2.6, label="Unhedged")
    ax.plot(grid, hedged, color="#AE4820", lw=2.6, ls="--", label="Fixed hedge")
    ax.axvline(threshold, color="#667581", ls=":", lw=1.2)
    ax.scatter(threshold, crossing, color="#1B2837", zorder=3)
    ax.text(threshold + 0.015, 3.55, f"Break-even: {threshold:.1%}", color="#1B2837")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    fig.savefig(path, dpi=180, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Write the population variance chart")
    args = parser.parse_args()
    x, y = generate_data()
    result = compare_models(x, y)

    print("Alpha   Validation MSE   Three-fold MSE")
    for a in ALPHAS:
        print(f"{a:5g}   {result.validation_mse[a]:14.6f}   {result.cv_mse[a]:14.6f}")
    print("Selected alpha:", result.alpha)
    print("Three-fold choice:", min(result.cv_mse, key=result.cv_mse.get))
    for name, mse in result.test_mse.items():
        print(f"{name} test MSE: {mse:.4f}")

    h = result.ratios
    print("Hedge ratios:", ", ".join(f"{ratio:.6f}" for ratio in h))
    print("Test sample: unhedged variance, hedged variance, change")
    for s in (1.0, 0.0):
        before, after = sample_variances(x[120:], y[120:], h, s)
        print(f"s = {s:g}: {before:.4f}, {after:.4f}, {after / before - 1:+.1%}")
    print(f"Population break-even: {break_even(h):.6f}")
    if args.plot:
        plot_variance(h, args.plot)


if __name__ == "__main__":
    main()
