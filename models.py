"""Conditional quotes and a discrete hedge for a short call position."""

from itertools import pairwise
from math import fsum, isfinite
from typing import NamedTuple, Sequence


def fair_quotes(p_high: float, informed_share: float) -> tuple[float, float]:
    """Break-even (bid, ask) for one contract paying either 0 or 100."""
    if not (0 <= p_high <= 1 and 0 <= informed_share <= 1):
        raise ValueError("Both probabilities must be in [0, 1]")

    # Joint probabilities: payoff state and direction of the customer's order.
    noise = (1 - informed_share) / 2
    high_buy = p_high * (informed_share + noise)
    low_buy = (1 - p_high) * noise
    high_sell = p_high * noise
    low_sell = (1 - p_high) * (informed_share + noise)

    buy = high_buy + low_buy
    sell = high_sell + low_sell
    if not buy or not sell:
        raise ValueError("A two-sided quote requires both order directions to be possible")

    return 100 * (high_sell / sell), 100 * (high_buy / buy)


class HedgeStep(NamedTuple):
    start: float
    end: float
    delta_before: float
    futures_held: float
    short_calls_pnl: float
    futures_pnl: float
    delta_after: float

    @property
    def net(self) -> float:
        return self.short_calls_pnl + self.futures_pnl


def hedge_steps(
    prices: Sequence[float],
    n_short_calls: int,
    initial_delta: float,
    gamma: float,
    point_value: float,
) -> list[HedgeStep]:
    """Mark each interval using the futures held at its start."""
    if len(prices) == 0 or not all(isfinite(price) for price in prices):
        raise ValueError("Supply at least one price, with all prices finite")
    if type(n_short_calls) is not int or n_short_calls <= 0:
        raise ValueError("The number of short calls must be a positive integer")
    if not 0 <= initial_delta <= 1:
        raise ValueError("Initial call delta must be in [0, 1]")
    if not isfinite(gamma) or gamma < 0 or not isfinite(point_value) or point_value <= 0:
        raise ValueError("Use finite, non-negative gamma and a finite, positive point value")

    steps = []
    delta = initial_delta
    for start, end in pairwise(prices):
        futures_held = n_short_calls * delta
        move = end - start
        call_change = delta * move + 0.5 * gamma * move * move
        short_calls_pnl = -n_short_calls * point_value * call_change
        futures_pnl = futures_held * point_value * move
        next_delta = delta + gamma * move
        steps.append(
            HedgeStep(start, end, delta, futures_held, short_calls_pnl, futures_pnl, next_delta)
        )
        delta = next_delta

    return steps


def delta_hedged_pnl(
    prices: Sequence[float],
    n_short_calls: int,
    initial_delta: float,
    gamma: float,
    point_value: float,
) -> float:
    steps = hedge_steps(prices, n_short_calls, initial_delta, gamma, point_value)
    return fsum(step.net for step in steps)
