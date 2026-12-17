# What blind decoding recovers

The sign channel stores a randomized payload and an issue index. Even a perfect payload decoder cannot reconstruct the private random sign flips made at issuance from that payload alone. This note quantifies their contribution to the discrepancy between the available template and the actual draft. It also connects the sign construction to the gain in the [content readout](theory.md).

## 1. A finite-dimensional identity

Use one of the four radial windows of the [trajectory measurement](../pilotbind/trajectory.py), containing $n$ coefficients across all four channels. Exactly half of its coordinates are in the first, randomized code block. Let $J$ be that half. Let $s^0$ be the signs reconstructed from the complete original payload and key. Write $s_j=s^0_j(1-2E_j)$ for the signs actually written. For $j\in J$, the [encoder](../pilotbind/carrier.py) draws independent Bernoulli flips with probability $\epsilon=1-2^{-1/36}$. On the other half $E_j=0$.

For pilot coordinates $P_j$, let $h_j=H(P_j)$ with $H(x)=\Phi^{-1}((1+\Phi(x))/2)$. The noiseless reference and the draft in these DCT coordinates are $K^0=s^0\odot h$ and $D=s\odot h$. Because their norms agree, their cosine satisfies

$$
A=\frac{\langle K^0,D\rangle}{\|K^0\|\|D\|}
 =1-2\sum_{j\in J}w_j E_j,\qquad
w_j=\frac{h_j^2}{\sum_\ell h_\ell^2}.
$$

This identity also holds with the actual clipped quantile and a deterministic pilot. Given the energy weights and assuming independent flips, the conditional mean and variance are

$$
E[A\mid w]=1-2\epsilon\sum_{j\in J}w_j,\qquad
\operatorname{Var}(A\mid w)=4\epsilon(1-\epsilon)\sum_{j\in J}w_j^2.
$$

For independent standard Gaussian pilots and an unclipped transform, the squared magnitudes are independent $\chi^2_1$ variables. Their normalized weights have a symmetric Dirichlet distribution with concentration $1/2$ per coordinate. Thus $E[\sum_{J}w_j]=1/2$, $\operatorname{Var}(\sum_J w_j)=1/[2(n+2)]$ and $E[\sum_J w_j^2]=3/[2(n+2)]$. Total expectation and variance give

$$
E[A]=1-\epsilon,\qquad
\operatorname{Var}(A)=\frac{6\epsilon-4\epsilon^2}{n+2}.
$$

Averaging all four channels is essential. One randomized channel alone has mean $1-2\epsilon$. Either of the two owner channels alone has cosine one under full recovery.

**Conditioning matters.** The identity uses $K^0$, defined for every release. The blind reader can construct it only on successful recovery of the complete payload and owner signs. An index match does not by itself imply that the random payload prefix is also correct. Success depends on the observed coefficients and may select a different distribution of flips. The unconditional moments above do not assert conditional coverage after decoding.

## 2. Adding content changes the template-to-release moment

The actual release uses $G=aP+\gamma Z$ and $W=sH(G)$, where $a=\sqrt{1-\gamma^2}$ and $Z$ is the normalized content projection. Treat $P,Z$ as independent standard Gaussians and the flip as independent of both, as in the fixed-vector model. If a coordinate is drawn uniformly from the window, then $E[s^0s]=\eta=1-\epsilon$. Consequently

$$
E[K^0 W]=\eta\ E[H(P)H(aP+\gamma Z)].
$$

Both second moments are one. This is the **uncentered cross moment** of a coordinate, with no division by a random vector norm. The experiment measures this quantity and the preceding finite-window cosine separately. The four windows each have a constant $\gamma$, even though they are different from the readout bands. The two windows above radius 40 provide a check at identical strength.

## 3. What gain the blind reader can estimate

Let $X=\lambda W+\sqrt{1-\lambda^2}N$ with independent standard Gaussian $N$, and form $Y=s^0 X$. Pool all four channels. With $\kappa=E[G H(G)]$ and $\mu=\sqrt{2/\pi}$,

$$
E[Y]=\lambda\eta\mu,\qquad E[Y^2]=1,\qquad
E[PY]=a\lambda\eta\kappa.
$$

The last equality uses $E[P\mid G]=aG$. Subtract the population mean, divide by the population standard deviation, then regress on the pilot and divide by $a$. This gives the effective gain

$$
c(\lambda)=\frac{\lambda\eta\kappa}{\sqrt{1-\lambda^2\eta^2\,2/\pi}}.
$$

In this model the population gain is independent of the band strength $\gamma$. The magnitudes of the observed finite-window estimates vary with sample size, random flips and the realization of content. We compare against the raw regression estimate before clamping or selecting a band. Its sample mean need not equal this ratio of population moments exactly. A real inverse trajectory can violate the independent-noise and fixed-vector assumptions.

## 4. Numerical protocol

[The experiment](../experiments/template.py) uses eight separate reproducible keys and 256 releases per key. It forms a four-descriptor release with the actual encoder, projects back from the stored floating-point latent, adds a shared noise realization at four signal coefficients and invokes the blind decoder separately each time. No reference bits enter decoding. The evaluator compares index, payload and reconstructed template only afterwards. The 8,192 readouts share 2,048 releases.

The unconditional reference calculation uses the encoder's noiseless signs on every trial. The conditional calculation reconstructs the pilot and signs from the blind result, checks equality to the noiseless template after complete payload recovery and keeps its own denominator. Numerical integration uses 64-point Gaussian quadrature for each independent coordinate and evaluates the ideal quantile via the log survival probability. The simulation uses the actual clipped implementation.

## 5. Results

The moment model predicts a mean cosine of 0.980930 across all windows. Empirical unconditional means lie between 0.980729 and 0.981069. Variances below are multiplied by $10^5$. The release statistic measures the cross moment with $W$, which includes the content projection.

| Window | Coordinates | Mean cosine | Variance, model | Variance, observed | Release moment, model | Release moment, observed |
|---|---:|---:|---:|---:|---:|---:|
| $[16,24)$ | 1,028 | 0.980729 | 10.967 | 10.869 | 0.963315 | 0.962197 |
| $[24,40)$ | 3,288 | 0.980780 | 3.434 | 3.416 | 0.940209 | 0.940019 |
| $[40,56)$ | 4,892 | 0.980828 | 2.308 | 2.448 | 0.918454 | 0.918398 |
| $[56,72)$ | 4,908 | 0.981069 | 2.301 | 2.296 | 0.918454 | 0.918933 |

The raw gain in the next table is an offline reference calculation for **all** releases using their known noiseless signs. The reported range is across four window means. Only complete recoveries contribute to the last column. With no recovery, that conditional cosine has no denominator.

| Signal $\lambda$ | Predicted gain | Reference gain, min to max | Full recovery /2,048 | Conditional cosine, min to max |
|---|---:|---:|---:|---:|
| 0.85 | 0.64814 | 0.64757 to 0.64861 | 2,048 | 0.98073 to 0.98107 |
| 0.60 | 0.38689 | 0.38668 to 0.38732 | 2,048 | 0.98073 to 0.98107 |
| 0.35 | 0.20718 | 0.20715 to 0.20757 | 93 | 0.98044 to 0.98275 |
| 0.25 | 0.14513 | 0.14513 to 0.14550 | 0 | Undefined |

All detections in this experiment recovered the full payload. The remaining cases failed to detect the sign carrier. The nonzero reference gain at $\lambda=0.25$ is not available to a blind user who has no decoded template. These measurements isolate the numerical sign channel. They provide no estimate of a real-image forgery rate.

[Key-level data](../evidence/template/blocks.json) · [Raw summary](../evidence/template/summary.json) · [Experiment source](https://github.com/HideInToilet/watermark/blob/b447e22b5830f58f98fcf54f12abe499a293d22e/experiments/template.py)
