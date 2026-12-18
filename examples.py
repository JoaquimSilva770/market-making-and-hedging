"""Run from the repository root with python3 examples.py."""

from itertools import pairwise
from math import fsum

from models import fair_quotes, hedge_steps


def show_quotes() -> None:
    print("Payoff: 0 or 100")
    print(" Prior  Informed     Bid     Ask")
    for prior in (0.50, 0.60):
        for share in (0.00, 0.20, 0.40, 0.80, 1.00):
            bid, ask = fair_quotes(prior, share)
            print(f"{prior:6.0%}  {share:8.0%}  {bid:6.2f}  {ask:6.2f}")


def show_hedge() -> None:
    n, delta, gamma, point_value = 30, 0.40, 0.20, 2500
    prices = [96.20, 96.70, 96.20]
    steps = hedge_steps(prices, n, delta, gamma, point_value)
    print(f"\nShort {n} calls, gamma {gamma:.2f}, {point_value:,} per point")
    print("Interval         Delta in  Held   Short calls     Futures         Net  Delta out")
    for step in steps:
        print(
            f"{step.start:.2f} -> {step.end:.2f}   {step.delta_before:8.2f}"
            f"  {step.futures_held:4g}  {step.short_calls_pnl:12,.2f}"
            f"  {step.futures_pnl:10,.2f}  {step.net:10,.2f}  {step.delta_after:9.2f}"
        )
    print(
        f"{'Round trip':<33}{fsum(s.short_calls_pnl for s in steps):12,.2f}"
        f"  {fsum(s.futures_pnl for s in steps):10,.2f}  {fsum(s.net for s in steps):10,.2f}"
    )
    sum_squares = fsum((end - start) ** 2 for start, end in pairwise(prices))
    check = -0.5 * n * point_value * gamma * sum_squares
    print(f"Sum of squared moves: {sum_squares:.2f} points squared. Implied P&L: {check:,.2f}")


if __name__ == "__main__":
    show_quotes()
    show_hedge()
