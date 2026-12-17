# Blind templates, shared gain and trajectory evidence

A verifier knows a secret issuer key, a calibration record and the query image. A draft, a prompt, a trusted release index and a ledger lookup are absent from its inputs. This distinction matters for the content estimate and for every trajectory statistic below. Code references are relative to this repository.

## 1. Issuance in orthonormal DCT coordinates

The latent has four $64\times64$ channels. A two-dimensional orthonormal DCT is applied within each channel, giving $d=16{,}384$ coordinates. We use the row and column indices of the unshifted DCT to define radius $r=\sqrt{i^2+j^2}$.

The [sign layer](../pilotbind/carrier.py) uses a randomized binary code in the first 8,192 positions. The message contains a random prefix and a 32-bit issue index. The other 8,192 positions carry a 256-bit owner sequence repeated 32 times and masked by an index-dependent stream. After belief propagation and binary solving, the verifier checks at least 4,312 raw matches in that half. These choices follow the ideas of [PRC watermarking](https://arxiv.org/abs/2410.07369) and [Gaussian Shading++](https://arxiv.org/abs/2504.15026). The implementation and its thresholds are specific to this study.

For an index $i$, generate a Gaussian pilot $p$ and independent projection families with separate labels. With $\Phi$ the standard normal CDF set $H(x)=\Phi^{-1}((1+\Phi(x))/2)$. Multiply $H(p)$ by the written signs $s$ and invert the DCT to generate a draft. Unit descriptors $v_k$ come from this draft. A second generation uses the same prompt and signs. Its initial DCT coefficients are

$$
h=\sum_k\sqrt{\alpha_k}G_k v_k,\qquad
g_j=a_j p_j+\gamma_j h_j,\qquad
w_j=s_j H(g_j),\qquad
a_j=\sqrt{1-\gamma_j^2}.
$$

Each $G_k$ has independent ideal standard Gaussian entries in the model. The implementation uses deterministic pseudorandom arrays and finite precision. [Sketch](../pilotbind/channel.py) clips the CDF tails before applying the inverse. The frequency schedule reserves the core for the pilot.

| DCT radius | $[0,12)$ | $[12,24)$ | $[24,40)$ | $[40,\infty)$ |
|---|---:|---:|---:|---:|
| $\gamma$ | 0 | 0.30 | 0.45 | 0.55 |

[Descriptors](../pilotbind/descriptors.py) are unit-normalized. The instance allocation uses [SSCD](https://arxiv.org/abs/2202.10261) alone. The four-descriptor allocation gives weights 0.35 to SSCD, 0.25 to the compressed global [DINOv2](https://arxiv.org/abs/2304.07193) token, 0.20 to the local DINOv2 grid and 0.20 to centered luminance. The 16 local cells have independent projection matrices and equal weights within the grid. Each cell is an average of a $4\times4$ block of patch tokens before projection and normalization. A cell score is a noisy similarity measurement. Its value alone does not identify a manipulated region.

**What is Gaussian under the ideal model?** Conditional on the pilot, signs and unit draft vectors, independent fresh projection rows give $h\sim\mathcal N(0,I)$ with a conditional law constant in those inputs. This permits marginalizing over the random pilot even though the draft depends on it. With an independent standard Gaussian pilot the resulting $g$ is marginally standard Gaussian. This calculation concerns the ideal pre-transform amplitude coordinates. The actual signs are coded and the implementation uses finite seeds, numerical clipping and quantized images. This argument supplies no multi-query security proof for the system.

## 2. A template available after blind decoding

The empty-prompt inverse process retains states at steps $0,15,37,45,50$. Recover an index $\hat i$ from the last state and reconstruct the noiseless encoded signs $\hat s$. The encoder's random sign flips are unavailable. Reconstructing the signs therefore introduces uncertainty even after a correct index. The verifier derives the same pilot family from $\hat i$ and its key. Its template is

$$
K=\operatorname{reshape}_{4\times4096}\big[\hat s\odot H(p_{\hat i})\big].
$$

This template uses the content-independent part of the issuer. It can differ from the draft noise. The [template moments](template.md) derive the cosine discrepancy from the randomized sign channel and the expected readout gain with content binding. A failed sign check ends verification. A wrong index, when it occurs, is counted by the evaluator, never used to correct the verifier. [Reader](../pilotbind/blind.py) accepts only the trajectory, query descriptors and a descriptor of a purified query. Oracle angles and issue IDs enter the [audit](../experiments/sd21/run.py) separately.

## 3. Continuous readout and the uncertainty from estimating gain

Let $q=\sum_k\sqrt{\alpha_k}G_k v'_k$ be the query projection, with the same matrices as issuance. For the following local model, treat the vector pairs as fixed independently of the projection rows and pilot. The projections $h,q$ are standard Gaussian with correlation $\rho=\sum_k\alpha_k\langle v_k,v'_k\rangle$. The exact deployed identity $\hat\rho=\sum_k\alpha_k\hat\rho_k$ follows from the linear operator in the code even if the stochastic model fails.

### One band

Suppress the band index. Let $g=ap+\gamma h$ and take a population-standardized observation $u=f(g,\epsilon)$ with $E[u]=0$, $E[u^2]=1$, and $\epsilon$ independent of the Gaussian variables. Define $c=E[ug]$. The Gaussian conditional expectations $E[p\mid g]=ag$ and $E[q\mid g]=\gamma\rho g$ give the projection identities

$$
\beta=E[up]=ac,\qquad r=u-\beta p,\qquad
v=E[r^2]=1-\beta^2,\qquad E[rq]=c\gamma\rho.
$$

For the conditional-mean argument see the [Bussgang decomposition](https://arxiv.org/abs/2005.01597). In the code, $u$ is the bandwise standardized product of reconstructed signs and inverse endpoint coefficients. Write bars for coordinate averages and estimate $\hat\beta=\overline{up}/\overline{p^2}$, $\hat c=\hat\beta/a$, $\hat r=u-\hat\beta p$ and $\hat v=\overline{\hat r^2}$. Positive-gain selection and the numerical variance floor enter the actual estimator.

### First-order correction

Assume independent coordinates within a band, finite fourth moments, positive gain and an active set stable away from its selection boundaries. Put $k=\gamma\rho/a$. Substituting $\hat\beta-\beta=\overline{rp}/\overline{p^2}$ at the true cosine gives

$$
\begin{aligned}
\overline{\hat r q}-\hat c\gamma\rho
&=\overline{r q}-\beta k
  -\frac{\overline{r p}}{\overline{p^2}}(\overline{p q}+k) \\
&=\overline{r(q-kp)}-\beta k+o_p(n^{-1/2}).
\end{aligned}
$$

The last line uses $E[pq]=E[rp]=0$. Sample centering adds products of errors in zero means. A common estimated scale multiplies a moment with expectation zero at the truth. Both leave this first-order expansion unchanged under the stated conditions.

Set $w=q-kp$. Joint Gaussianity and $\operatorname{Cov}(w,g)=0$ give independence of $w$ and $(g,\epsilon)$. The conditional mean $E[p\mid g,w]=ag-kw/(1+k^2)$ then gives

$$
E[rw]=\beta k,\quad E[u^2w^2]=1+k^2,\quad
E[upw^2]=\beta(1+k^2),\quad E[p^2w^2]=1+3k^2.
$$

Expanding the square yields $\operatorname{Var}(rw)=v+k^2$. Estimating gain and reading content on shared coordinates thus adds a term that vanishes at zero cosine.

### Independent bands and individual channels

For active bands $b$ with $n_b$ entries, define $I_b=n_b(c_b\gamma_b)^2/v_b$ and $I=\sum_b I_b$. The plug-in estimator and its first-order variance at a candidate cosine $t$ are

$$
\hat\rho=\frac{1}{\hat I}\sum_b
 \frac{\hat c_b\gamma_b}{\hat v_b}\sum_{j\in b}\hat r_j q_j,\qquad
\widehat V(t)=\frac{1}{\hat I}
+\frac{1}{\hat I^2}\sum_b
\frac{\hat I_b\gamma_b^2 t^2}{(1-\gamma_b^2)\hat v_b}.
$$

For a single channel of share $\alpha$, substitute $\sqrt{\alpha}t$ for $t$ and divide the entire variance by $\alpha$. Only the first term scales as $1/\alpha$. A local cell has share $0.20/16$ in the four-descriptor allocation. The code evaluates [Reading.se](../pilotbind/channel.py) at a tested boundary during verification and at the true cosine only during interval auditing.

The observation model is an approximation. Query vectors come from the generated image, bands share a diffusion process, sign reconstruction is data-dependent and weak bands can cross the selection boundary. Evaluate interval coverage conditional on a correct index and a usable score. Report that denominator separately. The [simulation](../experiments/coverage.py) and [image measurements](../evidence/summary.json) test different assumptions.

### Calibration at the deployed boundary

The [selected-policy simulation](../evidence/selected-synthetic.json) uses eight keys disjoint from the first coverage study. Each key provides 512 releases per case and each release shares its perturbation draw across the four signal levels. In one case the component cosines give a weighted value of 0.8725. In the other, all four cosines equal the selected content threshold 0.572012. Each cell below reports how often the interval includes the true pooled cosine among correct index recoveries with a score. The columns use the same observations and differ only in the standard error.

| True cosine | Signal | Scored /4,096 | Fixed gain | Estimated gain |
|---:|---:|---:|---:|---:|
| 0.8725 | 0.85 | 4,096 | 3,703 | 3,898 |
| 0.8725 | 0.60 | 4,096 | 3,754 | 3,911 |
| 0.8725 | 0.35 | 176 | 165 | 173 |
| 0.8725 | 0.25 | 0 | Undefined | Undefined |
| 0.572012 | 0.85 | 4,096 | 3,832 | 3,910 |
| 0.572012 | 0.60 | 4,096 | 3,837 | 3,907 |
| 0.572012 | 0.35 | 194 | 183 | 184 |
| 0.572012 | 0.25 | 0 | Undefined | Undefined |

At signal 0.60 the boundary coverage changes from 93.68% to 95.39%. At 0.35, only 370 of the 8,192 trials across the two cases yield a usable score. Conditional coverage at this level says little about end-to-end verification. No threshold or projection was fitted using these numerical trials. See the [figure](../figures/coverage.pdf) and [reproduction commands](reproduction.md).

## 4. Trajectory directions, endpoint-orthogonal residuals and second moments

Within each of four radial windows $[16,24),[24,40),[40,56),[56,72)$, let $X_t\in\mathbb R^{4\times m}$ denote the DCT channels of the inverse state restricted to that band. Restrict $K$ to the same columns. The least-squares transfer from template channels to image channels is

$$
B_t=X_t K^\top(KK^\top)^{-1}, \qquad t\in\{0,15,37,50\}.
$$

Stack the four $4\times4$ matrices, divide by their joint Frobenius norm within each band and concatenate the four bands. A positive common scale per band cancels. Relative time profiles and channel mixing remain. The deployed check uses Euclidean distance from the normalized benign centroid. For each calibration key the center used to measure that key excludes all its sources. The largest such distance sets the limit. Evaluation uses the centroid of all pilot-passing calibration directions.

Write $E=X_{50}$ and $M=I-E^\top(EE^\top)^{-1}E$. The dual residual for each earlier state $t\in\{0,15,37\}$ is

$$
R_t=(X_t M)(K M)^\top\big[(K M)(K M)^\top\big]^{-1}.
$$

Since $EM=0$, replacing $X_t$ by $X_t+A_t E$ leaves $R_t$ unchanged for any channel mixing $A_t$. This removes first-order evidence already expressible through the endpoint channels. The [implementation](../pilotbind/trajectory.py) uses small linear solves and rejects ill-conditioned systems. The separate step-45 partial cosine is retained for analysis.

Flatten each transfer to a length-16 row and stack by time into $T$. The time Gram matrix $TT^\top$ is a second moment of these fitted transfers. It discards common orthogonal changes of channel-pair coordinates and preserves pairwise energy and temporal similarity. It characterizes a specific family of quadratic summaries. No full latent covariance is stored. The same construction on residuals gives a $3\times3$ matrix.

The [matched controls](../experiments/sd21/controls.py) use 512 deterministic Haar bases of time, including one- and three-axis projections matching the endpoint and residual dimensions. Each projection has its own leave-key-out limit from the same benign calibration observations. The early-only control excludes the endpoint coordinate. All report withdrawn acceptances and exposed candidates. If there are no accepted forgeries entering a gate, its incremental detection rate is undefined.

### Randomized and quadratic controls

Let $T_b$ stack the four flattened time steps for band $b$. For each random draw, apply the same projection to all bands and images before normalizing the result within each band. One and three rows of a Haar orthogonal matrix give controls with respectively 16 and 48 entries per band. The early-only draw renormalizes its first row after removing the endpoint coefficient. The [additional checks](../experiments/confirm/diagnostics.py) use two further controls with 64 entries per band.

- Left multiplication by an independent dense Gaussian $4\times4$ matrix randomly reweights the time coordinates. A full orthogonal change of time basis shared by all observations would preserve every Euclidean distance and cannot test this sensitivity.
- Right multiplication of each $B_t$ by the same Haar $4\times4$ matrix for all views of a decoded index within an issuer key preserves norms and within-image time Gram matrices. Using independent matrices across decoded templates breaks the alignment of their channel axes with the calibration center. Each draw recomputes that center and the limits without using any evaluation image.

These are changes of the test statistic on archived measurements. The images and the issuer do not change. The draws within a control are repeated projections of the same dataset. Their distribution describes sensitivity to the projection and cannot serve as the sampling distribution over new issuers or new images.

### What a monotone veto can separate

For a query that the packaged method accepts, form the vector of five calibrated distances for the endpoint, four-time transfer, endpoint-orthogonal residual and both time Gram statistics. Suppose a supplementary veto is nondecreasing in each distance. If it rejects a missed Reprompt with vector $y$, it must also withdraw any currently valid acceptance $x$ with $x_j\ge y_j$ for every $j$. To reject every observed miss $Y$, it therefore sacrifices at least

$$
\left|\left\{x\in X:\ \exists y\in Y,\ x_j\ge y_j\ \text{for all }j\right\}\right|
$$

benign queries, with $X$ including accepted clean, edited and regenerated observations. Count observations with multiplicity, even when vectors coincide. The union of the upper orthants of the missed points is itself a monotone veto, so the bound is sharp on this finite labeled sample. It uses the answers to define that set and is never deployed or used to fit a threshold. A zero bound is consistent with severe overfitting. With no misses or no retained benign examples, the diagnostic is left undefined.

## 5. Decisions and scope

[The decision rule](../pilotbind/decision.py) reports four states. A sign failure returns **Unwatermarked**. Gross pilot inconsistency or a sufficiently large content deficit returns **Forged**. A marginal mismatch, missing evidence or failed consistency check returns **Unverified**. Only **Watermarked** is a positive verification.

For content thresholds $\tau_j$ form standardized deficits $z_j=(\tau_j-\hat\rho_j)/\widehat{\mathrm{se}}_j(\tau_j)$. Content escalation requires a deficit strictly beyond both the nominal one-sided Bonferroni cutoff and the empirical maximum of these deficits on pilot-passing benign calibration observations. The empirical envelope reuses fitted data. No coverage guarantee follows from it. It changes how content failures are reported while preserving every acceptance. The pilot veto is separate. A strong mismatch is evidence of inconsistency under this issuer and model, with no inference of intent or legal ownership.

The purification gate compares SSCD before and after a fixed reconstruction using cosine drift and bit flips in a 128-dimensional public orthogonal projection. It and the trajectory gate can withhold an acceptance. Neither gate can rescue a missing index. The operational question is how many *additional* incorrect acceptances each can prevent, at what cost on unmodified images and routine edits.
