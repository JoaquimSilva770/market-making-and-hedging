"""Black-76 illustration with synthetic copper prices in dollars per pound."""

from math import exp, isfinite, log, sqrt
from statistics import NormalDist
from typing import NamedTuple

cdf = NormalDist().cdf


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
    return cash, cash * (terminal - strike) / width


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

    def call_and_tail(k: float) -> tuple[float, float]:
        d2 = log(futures / k) / v - v / 2
        tail = cdf(d2)
        call = discount * (futures * cdf(d2 + v) - k * tail)
        return call, tail

    lower_call, lower_tail = call_and_tail(strike)
    upper_call, upper_tail = call_and_tail(strike + width)
    return Values(
        discount * cash * lower_tail,
        (cash / width) * (lower_call - upper_call),
        lower_tail - upper_tail,
    )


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
