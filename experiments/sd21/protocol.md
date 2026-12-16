# SD 2.1 paired pilot protocol

Frozen prospectively for the main method. Main uses the four-channel continuous issuer, pilot readout, a purification check and the multi-step channel-direction check. The single-SSCD carrier measures the effect of reducing the content allocation to one descriptor. The main arm was chosen for complementary evidence about instance identity, semantics, local structure and luminance, before the runs below.

## Units and split

Use the next 40 COCO train2017 captions after a 444-source development stream. The selection follows a SHA-256 order on image IDs, with prior IDs, validation captions and near-duplicate captions excluded. Keep the first 24 for calibration in three 8-source keys. Use the next 16 in four 4-source keys for the primary descriptive comparison. Use 22 further prompts for the published [Reprompt protocol](https://arxiv.org/abs/2412.03283) with two surrogate models per source. Only this published forgery baseline is executed.

Six previously identified challenging prompts are reissued under two separate keys. Their new releases and alternate prompts provide a source-level diagnostic only. The original seven missed queries came from a different carrier. Report these six sources separately, including both surrogate models on each.

Source identities and caption hashes are in [sources.json](sources.json). A further 100 natural photos are the second block of 100 sorted filenames from an existing 2,000-image disjoint pool. The first block was used for development. See [null.json](null.json). No source photos, secret deployment keys, raw latent arrays, or model weights belong in the tracked evidence.

## Acquisition and decisions

- SD 2.1 base, 512 pixels, 50 first-order DPM steps, guidance 7.5. Pair the draft prompt, initial signs and pilot across the two controlled arms within a block. Experimental streams are public and must never be used for private issuance.
- Empty-prompt DDIM inversion with steps 0, 15, 37, 45 and 50 retained. Use the endpoint to recover the PRC index and owner signs before reading any keyed amplitudes. The verifier does not receive expected indices, stored drafts or calibration labels.
- For each calibration source use clean, JPEG 25, Gaussian blur radius 3 and 25% square erasure. Hold fixed the independent development SSCD and luminance floors of 0.21523417890841479 and 0.3159766002348402 on the main arm. The one-channel ablation uses a single score. Use the largest pooled threshold keeping at least 95% of eligible clean examples and at least 90% of eligible edited examples. Eligibility requires recovered signs, a usable readout, passing pilots and applicable channel floors. These are conditional calibration targets. Report unconditional test rates and any failure of eligibility.
- Use the maximum SSCD cosine drift and projected bit drift on pilot-passing calibration queries. Use a common purification seed independent of source identity, strength 0.05 and 200 nominal steps. For each calibration block, measure normalized four-channel regression distances from the centroid of the other two blocks. Freeze the maximum calibration distance and use the normalized full calibration centroid for evaluation. Both checks can only withdraw acceptance to Unverified.
- Use the analytic gain correction at each tested cosine with a 0.025 one-sided tail split across content thresholds. Report four states. Pilot vetoes can mark Forged directly. A missing sign yields Unwatermarked. These settings are hypotheses about calibration, with no guarantee of simultaneous real-image coverage.
- Each arm sees identical benign transforms. The nine edits are JPEG 70/25, Gaussian blur 3, additive Gaussian noise with standard deviation 0.01/0.05, median filter 7, half-size round trip, double brightness and 25% erasure. Treat same-image regeneration at strength 0.06 separately. Use SD 2.1 and SD 1.5 for published Reprompt. Never tune thresholds on test outcomes.

## Analysis

Report all four states, acceptance and false accusations on clean and edits, adverse acceptance, regeneration utility, and wrong-key and natural-image controls. Keep the four-key block structure in paired resampling. Give all denominators. Do not pool repeated edits as independent samples. Ablate the two consistency checks on identical readouts. Compare the path statistic with endpoint-only, endpoint-orthogonal residual and fixed random projections of the channel measurements calibrated by the same leave-key-out rule. Zero underlying misses cannot support a claim of added detection. Retain every test source, including failed clean queries.

The pilot measures implementation and mechanism. It cannot establish a rare-event guarantee, a white-box certificate or a hundredfold reduction. No adaptive attack code or test-time search belongs to this protocol.
