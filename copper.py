"""Black-76 illustration with synthetic copper prices in dollars per pound."""

from math import erfc, exp, isfinite, log, log1p, pi, sqrt
from typing import NamedTuple

SQRT_TWO = sqrt(2)
SQRT_TWO_PI = sqrt(2 * pi)


class Values(NamedTuple):
    digital_pv: float
    spread_pv: float
    partial_probability: float

    @property
    def gap_pv(self) -> float:
        return self.digital_pv - self.spread_pv


def check_terms(strike: float, width: float, cash: float) -> None:
    if not all(isfinite(x) and x > 0 for x in (strike, width, cash)):
        raise ValueError("Strike, width and cash must be positive and finite")
    if not strike < strike + width < float("inf"):
        raise ValueError("The upper strike must be finite and distinct")


def payoffs(terminal: float, strike: float, width: float, cash: float) -> tuple[float, float]:
    """Cash at expiry: strict digital first, then the scaled call spread."""
    check_terms(strike, width, cash)
    if not isfinite(terminal) or terminal < 0:
        raise ValueError("Terminal price must be finite and non-negative")
    if terminal <= strike:
        return 0.0, 0.0
    if terminal >= strike + width:
        return cash, cash
    return cash, cash * ((terminal - strike) / width)


def black76(
    futures: float,
    strike: float,
    width: float,
    cash: float,
    years: float,
    volatility: float,
    rate: float,
) -> Values:
    """Present values in dollars and the risk-neutral probability of a partial payout."""
    check_terms(strike, width, cash)
    if not all(isfinite(x) and x > 0 for x in (futures, years, volatility)):
        raise ValueError("Futures price, years and volatility must be positive and finite")
    if not isfinite(rate):
        raise ValueError("Rate must be finite")

    v = volatility * sqrt(years)
    discount = exp(-rate * years)
    d2 = log(futures / strike) / v - v / 2
    relative_width = width / strike
    interval = log1p(relative_width) / v
    upper_d2 = d2 - interval
    lower_tail, upper_tail = cdf(d2), cdf(upper_d2)

    if relative_width < 1e-3 and interval < 1e-3:
        # A call spread is an average of digitals over its strikes. Simpson's
        # rule avoids subtracting nearly equal call prices for tiny widths.
        mid_d2 = d2 - log1p(relative_width / 2) / v
        spread = lower_tail - (4 * (lower_tail - cdf(mid_d2)) + (lower_tail - upper_tail)) / 6
        mid = d2 - interval / 2
        partial = interval * (
            exp(-d2**2 / 2) + 4 * exp(-mid**2 / 2) + exp(-upper_d2**2 / 2)
        ) / (6 * SQRT_TWO_PI)
    else:
        # Full payout above the upper strike, linear payout between strikes.
        partial = probability_between(upper_d2, d2)
        first_moment = futures * probability_between(upper_d2 + v, d2 + v)
        spread = upper_tail + (first_moment - strike * partial) / width

    return Values(discount * cash * lower_tail, discount * cash * spread, partial)


def cdf(z: float) -> float:
    return 0.5 * erfc(-z / SQRT_TWO)


def probability_between(low: float, high: float) -> float:
    # In the right tail both CDFs can round to one.
    if low > 0:
        return cdf(-low) - cdf(-high)
    return cdf(high) - cdf(low)


if __name__ == "__main__":
    strike, cash = 4.00, 1000
    print("Synthetic copper prices. Expiry cash flows in dollars, width 0.10")
    print("  $/lb     Digital      Spread         Gap")
    for price in (3.90, 4.00, 4.05, 4.10, 4.20):
        digital, spread = payoffs(price, strike, 0.10, cash)
        print(f"{price:6.2f}  {digital:10,.2f}  {spread:10,.2f}  {digital - spread:10,.2f}")

    print("\nBlack-76 present values in dollars. Partial payment under the pricing measure")
    print(" Width   lb per leg    Digital PV    Spread PV      Gap PV    P(partial)")
    for width in (0.10, 0.01):
        values = black76(4.00, strike, width, cash, 0.5, 0.25, 0.04)
        print(
            f"{width:6.2f}  {cash / width:11,.0f}  {values.digital_pv:12.6f}"
            f"  {values.spread_pv:11.6f}  {values.gap_pv:10.6f}  {values.partial_probability:12.8%}"
        )
