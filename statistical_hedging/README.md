# When does a hedge start adding risk?

Would shrinking the coefficients improve predictions when two of the three inputs moved together? On this synthetic sample, ridge and ordinary least squares gave almost identical test errors.

I extended the regression exercise by treating the fitted slopes as hedge ratios. I kept the positions fixed and gradually weakened the exposure's sensitivity to all three instruments. **Once the true slopes fell below 44.5% of their original values, the hedge increased variance.**

![Population variance with and without a fixed hedge. Below 44.5% of the original exposure the fixed hedge has higher variance.](variance.png)

The chart uses the known population covariance. For comparison, I ran the two endpoint scenarios on the same 30 held-out observations. Each percentage compares the hedged variance with the unhedged variance in that row.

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

I fitted the models on the first 90 observations, chose the ridge penalty by minimising mean squared error (MSE) on the next 30, then evaluated the original fit on the final 30. For ridge I standardised each feature using only the training mean and standard deviation. I fitted ordinary least squares directly on the original inputs. Both regressions include an intercept.

| Ridge penalty | Validation MSE | Three-fold MSE on training data |
|---:|---:|---:|
| 0.05 | **1.588041** | 1.949364 |
| 0.5 | 1.588353 | **1.947569** |
| 5 | 1.603827 | 1.990355 |
| 50 | 1.784305 | 2.513299 |

The two smallest penalties differed by just 0.00031 in validation MSE. I kept **0.05** for the hedge. A separate three-fold check on the first 90 observations favoured **0.5**. Each fold used its own 60 training rows to estimate the scaling. Ordinary folds work here because the draws are independent. For a market forecast I'd train only on observations available before each prediction.

| Predictor | Test mean squared error |
|---|---:|
| Training mean | 3.2071 |
| Ordinary least squares | **1.8358** |
| Ridge, penalty 0.05 | 1.8359 |

Most of the gain came from using the instruments at all. The second feature shares a shock with the first, but also has a sizeable independent component. With only three slopes and 90 training rows, the small penalty barely changed the estimates. The first slope moved from 1.5753 to 1.5723.

## From slopes to positions

I now interpret each input as a hypothetical instrument move and $Y$ as the change in the value of an exposure. Dividing each standardised ridge coefficient by the corresponding training standard deviation gives the slopes in the original units:

$$
h=(1.572334,-0.036805,0.061324)^\top.
$$

I take positions $-h$: short the first and third instruments, long the second. The [hedged change](study.py#L78) is $Y-h^\top X$. The intercept belongs in the prediction, but it isn't a position I can trade.

Why is the original hedged variance **1.8971** when ridge MSE is **1.8359**? Sample variance subtracts the sample mean and divides by 29. MSE uses the fitted intercept, squares the prediction errors and divides by 30. Subtracting a constant doesn't change variance.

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

The noise contributes a variance of $1.5^2=2.25$ in both cases. For a fresh draw, the [population variances](study.py#L91) before and after hedging are

$$
V_0(s)=2.25+s^2\beta^\top\Sigma\beta,\qquad
V_h(s)=2.25+(s\beta-h)^\top\Sigma(s\beta-h).
$$

Subtracting cancels both the noise variance and the quadratic term. The hedge's own variance stays fixed, while its covariance benefit falls in proportion to $s$:

$$
V_h(s)-V_0(s)=h^\top\Sigma h-2s(h^\top\Sigma\beta).
$$

Setting that difference to zero gives the [break-even point](study.py#L101):

$$
s^*=\frac{h^\top\Sigma h}{2h^\top\Sigma\beta}
\approx\frac{1.711067}{2(1.922290)}\approx 0.4451.
$$

This threshold applies to the **exposure coefficients**, not to correlation. For example, at half the original slopes the hedge still reduces population variance, from 2.79 to 2.58. At a quarter it raises variance from 2.39 to 3.14. A different covariance matrix could move the threshold.

## Run the study

From the repository root, in a Python virtual environment:

```sh
python3 -m pip install -r statistical_hedging/requirements.txt
python3 statistical_hedging/study.py
python3 -m unittest -v statistical_hedging.test_study
```

To regenerate the figure, run `python3 statistical_hedging/study.py --plot statistical_hedging/variance.png`. Only the plot needs Matplotlib.

[Model comparison](study.py#L45) · [Tests](test_study.py) · [Main examples](../README.md)
