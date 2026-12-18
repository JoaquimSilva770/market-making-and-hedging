# Market making and options hedging

**What can I infer from a buy order?** A contract pays 100 with probability 60% and zero otherwise. Before I see the order, I'd value it at 60. If one in five customers knows the outcome, a buy raises my estimate to **69.23**. A sell brings it down to **50**.

**Why did my simulated hedge lose 3,750 on a round trip?** The futures price went from 96.20 to 96.70 and straight back. I held **12 futures on the way up and 15 on the way down**. The short calls broke even, but the three extra futures cost me 3,750 cash units.

**[When does a hedge start adding risk?](statistical_hedging/)** I estimated hedge ratios for three instruments using ridge regression. On 30 held-out synthetic observations the hedge reduced variance by **41.2%**. When I removed the relationship but kept the same hedge, it increased variance by **134.2%**. In the population model the hedge breaks even at **44.5%** of the original exposure.

The first two examples run in Python and C++17. Run `python3 examples.py` for the quotes and the hedge ledger. My [copper call spread example](copper.md) uses illustrative prices to look at a different source of hedging error.

## What I'd quote

I take one order for one unit. The contract pays 100 with probability *p* and zero otherwise. A fraction *a* of customers know the outcome, independently of which state occurs. They buy if the payoff is 100 and sell if it's zero. Everyone else is equally likely to buy or sell.

With *p* = 0.60 and *a* = 0.20, a customer buys 60% of the time in the high state and 40% in the low state. Multiplying by the state probabilities gives the **joint** probabilities:

| Payoff | Customer buys at my ask | Customer sells at my bid |
|---|---:|---:|
| 100 | 0.36 | 0.24 |
| 0 | 0.16 | 0.24 |
| Total | 0.52 | 0.48 |

I use Bayes' rule down each column. My ask is 100 × 0.36 / 0.52 = **69.23** and my bid is 100 × 0.24 / 0.48 = **50**. If I offered the contract at 60, I'd lose 9.23 in expectation **conditional on a customer buying**. Quoting 50 / 69.23 breaks even on each side before fees. I haven't included discounting or an inventory penalty.

Holding the prior at 60%, I get:

| Informed customers | Bid | Ask |
|---:|---:|---:|
| 0% | 60.00 | 60.00 |
| 20% | 50.00 | 69.23 |
| 40% | 39.13 | 77.78 |
| 80% | 14.29 | 93.10 |
| 100% | 0.00 | 100.00 |

Both inputs must be finite probabilities. If everyone is informed and the payoff is certain, one order direction is impossible. I leave the two-sided quote undefined and raise an error.

`fair_quotes` returns the bid first: [Python](models.py#L8) · [C++](models.hpp#L12) · [Python checks](tests/test_models.py#L18) · [C++ checks](tests/test_models.cpp#L35)

## Where the hedge lost money

In this example I sell 30 calls. Each long call has an initial delta of 0.40 and constant gamma of 0.20 per point. A move of 1.00 is one point, worth 2,500 cash units per contract for both the calls and the futures.

| Futures price | Starting delta | Futures held | Short calls | Futures P&L | Net P&L | Ending delta |
|---|---:|---:|---:|---:|---:|---:|
| 96.20 → 96.70 | 0.40 | 12 | −16,875 | +15,000 | −1,875 | 0.50 |
| 96.70 → 96.20 | 0.50 | 15 | +16,875 | −18,750 | −1,875 | 0.40 |
| **Round trip** | | | **0** | **−3,750** | **−3,750** | |

I buy the extra three futures **after** the rise. They earn nothing on the way up and each loses 0.50 × 2,500 on the way down. I don't charge the futures notional as a second loss when I rebalance.

For a move *h* and starting delta *d*, I approximate the change in one long call by *d h* + ½ *γ h²*. The futures offset the linear term. With *N* short calls and a point value of *m*, that leaves:

$$
\mathrm{P\&L} = -\tfrac{1}{2} N m \gamma \sum_i h_i^2.
$$

I use this identity to check the ledger. A single rise of 0.50 loses 1,875. Two rises of 0.25 lose 937.50 because their squared moves sum to 0.125 instead of 0.25. Halving the loss here depends on the path, not just how often I hedge.

The model takes a non-empty sequence of finite prices, a positive integer call count, an initial delta in [0, 1], non-negative gamma and a positive point value. I allow fractional futures and update delta without clipping it. This local approximation leaves out time decay, volatility changes, fees, slippage and financing.

`hedge_steps` records each interval: [Python](models.py#L42) · [C++](models.hpp#L43) · [Python checks](tests/test_models.py#L63) · [C++ checks](tests/test_models.cpp#L65)

`delta_hedged_pnl` totals the ledger: [Python](models.py#L76) · [C++](models.hpp#L80) · [Squared-move check](tests/test_models.py#L94)

## Run locally

Run these commands from the repository root with Python 3.10 or later. The quotes, hedge ledger and copper example use only the standard library. The tests also need a C++17 compiler named `c++`. The [statistical hedge study](statistical_hedging/#run-the-study) has its own optional Python dependencies.

```sh
python3 examples.py
python3 copper.py
python3 -m unittest discover -s tests -v
```

The [comparison test](tests/test_models.py#L115) builds the C++ driver in a temporary directory. It compares 13 sets of quotes and 11 hedge cases before rounding. To run the C++ checks on their own:

```sh
c++ -std=c++17 -Wall -Wextra -Wpedantic tests/test_models.cpp -o test_models
./test_models
```
