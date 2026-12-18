# When does a hedge start adding risk?

I started with a regression question: would shrinking the coefficients improve predictions when two of the three inputs moved together? On this synthetic sample, ridge and ordinary least squares gave almost identical test errors.

I extended the experiment by treating the fitted slopes as hedge ratios. I kept the hedge fixed and changed how much of the exposure the three instruments could explain. **The hedge started adding risk well before the relationship disappeared.**

![Population variance with and without a fixed hedge. Below 44.5% of the original exposure the fixed hedge has higher variance.](variance.png)

The chart uses the known population covariance. The next table uses just the 30 held-out observations. I compare the hedge with doing nothing **within each row**.

| Exposure on the same 30 draws | Unhedged variance | Hedged variance | Change |
|---|---:|---:|---:|
| Original relationship | 3.2249 | 1.8971 | −41.2% |
| Relationship removed | 1.9112 | 4.4766 | +134.2% |

In the second row I kept the same noise and instrument moves. The exposure is now just a constant plus noise, but I still have the three hedge positions. They contribute risk of their own. The percentages depend on this sample; they are not trading returns.

## Fitting the hedge

I generated 150 independent observations with NumPy's `default_rng(17)`. For independent standard normal shocks $Z_1,Z_2,Z_3,Z_4$, the [data generator](study.py#L25) is

$$
X_1 = Z_1,\qquad X_2=15(0.75Z_1+0.65Z_2),\qquad X_3=50+8Z_3,
$$

$$
Y=6+1.8X_1-0.05X_2+0.08X_3+1.5Z_4.
$$

I fitted the models on the first 90 observations, chose the ridge penalty on the next 30, and evaluated the chosen fit on the final 30. I estimated each feature's mean and standard deviation on the training set and kept them fixed. I didn't refit on the validation rows.

| Ridge penalty | Validation MSE | Three-fold MSE on training data |
|---:|---:|---:|
| 0.05 | **1.588041** | 1.949364 |
| 0.5 | 1.588353 | **1.947569** |
| 5 | 1.603827 | 1.990355 |
| 50 | 1.784305 | 2.513299 |

The two smallest penalties are close. I used **0.05** for the hedge. The three-fold check chose **0.5** independently, fitting the scaler on each fold's 60 training rows. Ordinary folds work here because the draws are independent. For a market forecast I'd train only on observations available before each prediction.

| Predictor | Test mean squared error |
|---|---:|
| Training mean | 3.2071 |
| Ordinary least squares | **1.8358** |
| Ridge, penalty 0.05 | 1.8359 |

Most of the gain came from using the instruments at all. The second feature shares a shock with the first, but also has a sizeable independent component. With only three slopes and 90 training rows, the small penalty barely changed the estimates. The first slope moved from 1.5753 to 1.5723.

## From slopes to positions

I now interpret each input as a hypothetical instrument move and $Y$ as the change in the value of an exposure. Dividing each standardised ridge coefficient by the corresponding training standard deviation gives the slopes in the original units:

$$
h=(1.572334,\;-0.036805,\;0.061324)^\top.
$$

To offset the exposure I take positions $-h$: short the first and third instruments, long the second. The [hedged change](study.py#L76) is $Y-h^\top X$. I don't trade the regression intercept. The table reports sample variances with denominator 29, whereas prediction MSE averages squared errors around zero and includes the fitted intercept in each prediction.

## How much can the relationship weaken?

I multiply all three true slopes by the same fraction $s$ between zero and one. I hold the estimated hedge, instrument covariance and noise variance fixed. The original coefficients are $\beta=(1.8,-0.05,0.08)^\top$. Each shock has unit variance, so the shared shock gives $\mathrm{Cov}(X_1,X_2)=15(0.75)=11.25$ and the second instrument's variance is $15^2(0.75^2+0.65^2)=221.625$.

$$
\Sigma =
\begin{pmatrix}
1 & 11.25 & 0 \\
11.25 & 221.625 & 0 \\
0 & 0 & 64
\end{pmatrix}.
$$

For a fresh draw, the [population variances](study.py#L85) before and after hedging are

$$
V_0(s)=2.25+s^2\beta^\top\Sigma\beta,\qquad
V_h(s)=2.25+(s\beta-h)^\top\Sigma(s\beta-h).
$$

Subtracting cancels both the noise variance and the quadratic term. The hedge's own variance stays fixed, while its covariance benefit falls in proportion to $s$:

$$
V_h(s)-V_0(s)=h^\top\Sigma h-2s\,h^\top\Sigma\beta.
$$

Setting that difference to zero gives the [break-even point](study.py#L93):

$$
s^*=\frac{h^\top\Sigma h}{2h^\top\Sigma\beta}
=\frac{1.711067}{2(1.922290)}\approx 0.4451.
$$

Below **44.5%** of the original exposure the fixed hedge increases population variance. That's a threshold for these fitted positions under proportional weakening, not a correlation cutoff. If the instrument covariance changed too, I'd have to recalculate it.

## Run the study

From the repository root, in a Python environment with the optional dependencies:

```sh
python3 -m pip install -r statistical_hedging/requirements.txt
python3 statistical_hedging/study.py
python3 -m unittest -v statistical_hedging.test_study
```

To regenerate the figure, run `python3 statistical_hedging/study.py --plot statistical_hedging/variance.png`. Only the plot needs Matplotlib.

[Model comparison](study.py#L45) · [Tests](test_study.py) · [Main examples](../README.md)
