# Additional decision and control analyses

This plan uses only the 192 calibration observations, including both arms. Test acquisition has started on the GPU. No test or diagnostic scores or decisions have been opened when specifying this analysis. The [original protocol](protocol.md) and the original arm-specific policies remain available for replay. The analysis below is a calibration-driven amendment. Any later confirmation must use new sources and keys.

## Escalation of content failures

For decoded, scoreable, pilot-passing calibration observations, compute the largest signed shortfall across the applicable content thresholds, in units of the analytic standard error evaluated at each threshold. Use the maximum over all calibration queries and the nominal normal critical value, whichever is larger. The respective empirical maxima are 4.901729872693855 (four descriptors) and 1.903917300040750 (instance only). Use a strict comparison with a 1e-12 numerical tolerance. Pilot vetoes retain their original action.

Use this more conservative standard for declaring a content mismatch **Forged** in the integrated method. A failing score within the envelope gives **Unverified**. It is structurally impossible for this change to add or remove a **Watermarked** decision. Apply the same algorithm to each arm. Publish the initial nominal verdicts alongside this result. Evaluate changes in benign accusations as well as explicit forgery calls, separated from acceptance. Calibration reuses sources for thresholds and escalation. The envelope has no distribution-free coverage guarantee.

## Time and channel controls

Fit each control on the same pilot-passing calibration observations, holding out entire keys when determining its maximum distance and using the pooled benign centroid at evaluation. Normalize each frequency band by its own Frobenius norm. Every control replaces only the trajectory gate after the same content and purification checks. Count lost benign acceptances and withdrawn Reprompt acceptances separately by group, condition and arm. Preserve the number exposed to each gate. Also count withdrawal in the absence of purification.

For each band the primary coefficient tensor has four times, four output channels and four input channels. Compare the full tensor with the endpoint, the three earlier transfers orthogonalized against the endpoint in frequency space, and second-order time Gram matrices formed from the 16 channel-pair entries per time. Apply the Gram calculation to both the full transfer and the orthogonal residual. This is a test of second moments of the fitted channel transfers. The acquisition does not store the full frequency-resolved covariance of the latent.

Use 512 independent random orthogonal bases of the four-dimensional time axis. Use NumPy default_rng with seed 20261216, positive-diagonal QR of Gaussian matrices and the same draws in both arms. Run the first axis (endpoint dimension) and first three axes (residual dimension) as controls. Include random time contrasts orthogonal to the endpoint coordinate on the first three times as a diagnostic. Save every count. Do not select the best projection. The projection distributions measure sensitivity, not p-values. If the pre-trajectory rule already rejects every forgery, the experiment cannot establish incremental detection.

## Paired uncertainty

The test comparison uses all 256 ordered four-key resamples with replacement and reports the 2.5% and 97.5% empirical quantiles of paired acceptance and false-accusation differences. This is a sensitivity analysis for four observed blocks. Show source wins, ties and losses as well as counts. Report the diagnostic sources separately.

Measure nominal two-sided 95% pointwise interval coverage conditional on correct index and finite scores, both with the shared gain term and without. Include every signed release in the denominator for the index and score eligibility table. Report observed estimates without clipping. Scores outside the cosine support remain informative about the estimator. True feature cosines are evaluation labels only.
