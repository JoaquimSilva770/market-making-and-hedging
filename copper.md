# Approximating a digital with a copper call spread: illustrative inputs

I use illustrative copper prices to isolate the replication error. This is a standalone Black–76 example. My university study used different inputs and a bootstrap of historical returns. I haven't reproduced that study or its results here.

At **&#36;4.05 per pound**, the digital pays **&#36;1,000** and the spread pays **&#36;500**. How much closer can I get by moving the strikes together, and how large do the two positions have to be?

## Cash at expiry

I want &#36;1,000 if the futures price finishes strictly above &#36;4.00 per pound and zero otherwise. I buy a call struck at &#36;4.00 and sell one struck at &#36;4.10, both with the same expiry. Each pound of the spread pays at most 10 cents. To cap the payout at &#36;1,000 I need 10,000 pounds of exposure on **each** leg.

| Final price ($/lb) | Digital ($) | Spread ($) | Shortfall ($) |
|---:|---:|---:|---:|
| 3.90 | 0 | 0 | 0 |
| 4.00 | 0 | 0 | 0 |
| 4.05 | 1,000 | 500 | 500 |
| 4.10 | 1,000 | 1,000 | 0 |
| 4.20 | 1,000 | 1,000 | 0 |

For a lower strike *K*, width *w* and cash ceiling *Q*, the spread pays

$$
\frac{Q}{w}\left[\max(x-K,0)-\max(x-K-w,0)\right]
$$

at a final price *x*. It underpays only **strictly between** the strikes. At the lower strike both pay zero. At the upper strike both pay the full amount.

## Value today

I use a futures price of &#36;4.00/lb, six months to expiry, 25% annual volatility and a 4% continuously compounded annual rate. I keep the &#36;1,000 ceiling fixed.

| Width ($/lb) | Pounds per leg | Digital PV ($) | Spread PV ($) | PV of shortfall ($) | Risk-neutral probability of partial payment |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 10,000 | 455.580671 | 428.420725 | 27.159946 | 5.49884337% |
| 0.01 | 100,000 | 455.580671 | 452.829845 | 2.750826 | 0.56091983% |

With a one-cent width the spread already pays in full at &#36;4.05. The price gap falls to **about &#36;2.75**, but I need **ten times the exposure** on each leg. I allow fractional contract equivalents here. The probabilities come from the pricing model, not a forecast of copper returns.

## Pricing the gap

For futures price *F*, strike *k*, time *T*, volatility *σ* and rate *r*, let $v=\sigma\sqrt T$ and $D=e^{-rT}$. I use the standard normal cumulative distribution function $\Phi$.

$$
d_2(k)=\frac{\ln(F/k)}{v}-\frac{v}{2},\qquad d_1(k)=d_2(k)+v
$$

$$
C(k)=D\left[F\Phi(d_1(k))-k\Phi(d_2(k))\right].
$$

I price the digital at $D Q \Phi(d_2(K))$ and the spread at $\frac{Q}{w}[C(K)-C(K+w)]$. Subtracting the second value from the first gives the present value of the shortfall. As the width shrinks, the spread's value approaches the digital's from below.

The chance of a partial payment is the difference between the two risk-neutral tail probabilities, $\Phi(d_2(K))-\Phi(d_2(K+w))$. It measures how often there's a gap, not its size.

Run `python3 copper.py` from the repository root. [Expiry payoffs](copper.py#L27) · [Black–76 prices](copper.py#L39) · [Tests](tests/test_copper.py#L8) · [Main examples](README.md)
