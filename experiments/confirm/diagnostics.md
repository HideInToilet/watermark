# Supplementary checks on trajectory evidence

The primary comparison uses the fixed criteria in [protocol.md](protocol.md). The checks below are supplementary. They do not change the decision, issuer selection or holdout policy.

## What any monotone distance veto could separate

Consider only images that are currently accepted. Let $B$ be the accepted clean, edited and regenerated images, and $A$ the accepted Reprompt queries. For each image take its nonnegative distances from the calibration centroids for the endpoint, full trajectory, dual orthogonal residual, time Gram matrix and residual time Gram matrix. Larger distances are more suspicious. All five calibration centroids come from pilot-passing benign calibration data.

For a requested set $A'$ of additional rejections define

$$
D(A')=\{b\in B:\exists a\in A',\ d_j(b)\ge d_j(a)\ \text{for all }j\}.
$$

Any coordinatewise nondecreasing rejection rule which vetoes all of $A'$ must reject every member of $D(A')$. Conversely, the union of the closed upper orthants anchored at $A'$ has exactly this cost on the observed benign set. Thus $|D(A')|$ is a sharp **within-sample** lower bound in the unrestricted monotone family. The largest number of misses separable at zero observed benign loss is the number of elements of $A$ with no dominating benign query. The one-dimensional analogue counts misses strictly above the maximum benign distance. Equality counts as a tie and prevents separation.

This is a retrospective bound that uses the labels. It is never implemented as a deployed rule or used to fit thresholds. It says nothing about rules that change the content scores, exploit nonmonotonicity, use a different feature space or generalize beyond the observed sample. When no forgery is exposed, report an absent bound. Each repeated edit or prompt is a query. The procedure records affected source counts alongside query counts.

## Full-dimensional random controls

Repeat each check with 512 draws from the same fixed seeds on both arms. A shared dense $4\times4$ Gaussian matrix mixes the four time coordinates. A separate control draws an orthogonal $4\times4$ channel rotation **per decoded template**, shared by its queries across frequency bands and time. Its seed is derived solely from the trial key identifier and decoded index. The rotation disrupts correspondence between templates while retaining the Frobenius norm and within-band time Gram matrix for each query. A common orthogonal change across all templates would leave all Euclidean direction distances unchanged and would therefore be an uninformative control.

Fit the leave-key-out calibration distance and full benign centroid separately for each draw. Measure withdrawals from the content-plus-purification stage in the four groups clean, benign edits, regeneration and Reprompt. Save every draw. The original matched one- and three-axis time controls remain in the primary report. These are mechanism diagnostics rather than independent samples.
