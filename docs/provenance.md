# Research provenance and limits

PilotBind is an independent research implementation. This repository contains the [v2 issuer and reader](../pilotbind/recovery), the original v1 implementation, the calibration logic and the numeric evidence needed for offline replay.

## Implementation lineage

| Component | Origin and adaptation |
|---|---|
| Blind sign carrier and continuous magnitude channel | The [PilotBind research snapshot](https://github.com/HideInToilet/watermark3/tree/f14a66180b2bfa603dfff60194e03fa01598a51a/pilotbind) supplies the randomized coding, owner check, pilot, band schedule and descriptor allocation design. This repository uses explicit binary parity, domain-separated per-index keys and typed numeric records. |
| Query-only verification | The [blind residual study](https://github.com/HideInToilet/watermark2/tree/226e3bb116e8d8af73f8b73d0843fcc07ae7e98f/experiments/gateI_blind_20261214) and the channel-direction experiments in the same research program motivate endpoint projection, multiple inversion times, channel controls and a purification consistency check. The new template comes from the decoded signs and the pilot. The verification center and limits come from benign releases of this carrier. |
| Gain uncertainty and calibration | The [derivation](theory.md) accounts for the normalizing gain estimated on the same coordinates. The empirical escalation rule addresses the additional variability in real images. The [test protocol](../experiments/confirm/protocol.md) fixes how thresholds and descriptor allocations are compared. |
| Reproducible issuance and auditing | The package uses a private SQLite issuer store and a query-only reader. Experiment code keeps labels outside the verification call, binds inputs and measurements to hashes and records failed queries in the denominator. A separate numerical replay is independent of GPU inference. |

The [Lite frequency study](../experiments/budget/allocation.py) draws on the protected low-frequency region in [ClaimBind v4](https://github.com/HideInToilet/watermark2/blob/83935ded5b13f5b67e43c87774a7bcf4d20b27a9/experiments/run_claimbind_v4.py) and the subband power allocation in [GeoPilotBind](https://github.com/HideInToilet/watermark3/blob/373dc690a35a7904bb199847446df711cb171693/pilotbind/v3_geopilot.py). It fits four DCT-band statistics using the earlier PilotBind observations. The [conditional preview study](../experiments/budget/conditional.py) tests the ClaimBind concept of repeating a content update after disagreement using cosine similarity between short previews. Each method has a distinct carrier, task definition and evaluation protocol.

The snapshot links identify research inputs. Access may require permission on the original repositories. Neither repository is imported, installed, cloned or invoked by PilotBind. A model path can point to an existing shared asset store.

## External work and claims

- [An Undetectable Watermark for Generative Image Models](https://arxiv.org/abs/2410.07369) and [Gaussian Shading++](https://arxiv.org/abs/2504.15026) motivate the indexed sign carrier. The original schemes have their own assumptions. PilotBind's empirical sign checks do not establish cryptographic indistinguishability or adaptive security.
- [Reject and Report](https://arxiv.org/abs/2611.25226) motivates treating forgery evidence as separate from positive authentication. PilotBind has four outputs and uses its own scoring and abstention rules.
- [SSCD](https://arxiv.org/abs/2202.10261) provides the instance descriptor. [DINOv2](https://arxiv.org/abs/2304.07193) supplies the four-descriptor study's global and local visual representations.
- The population projection identity follows the conditional-mean calculation in [Bussgang decomposition](https://arxiv.org/abs/2005.01597). The candidate-dependent variance here additionally accounts for sharing a pilot estimate across coordinates.
- The forgery experiment follows basic Reprompt in [Müller et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Muller_Black-Box_Forgery_Attacks_on_Semantic_Watermarks_for_Diffusion_Models_CVPR_2025_paper.pdf#page=6). It uses benign replacement captions, SD 2.1 and SD 1.5. The operating-point comparison tests three prescribed captions per source and each surrogate. All queries are scored, including cases that lose the sign carrier. Image substitution under this setting is one specific threat model.
- [LPIPS](https://arxiv.org/abs/1801.03924) measures paired perceptual differences. Results are interpreted alongside RGB error and the separation between draft and release latents.

The [BibTeX file](references.bib) also includes the [latent diffusion architecture](https://arxiv.org/abs/2112.10752), [DDIM](https://arxiv.org/abs/2010.02502), [DPM-Solver++](https://arxiv.org/abs/2211.01095) and [MS COCO](https://arxiv.org/abs/1405.0312). Preprints are cited by their arXiv identifiers.

## Data and distribution

COCO manifests contain IDs and hashes, with separate [archival prompts](../experiments/sd21/historical.json) for two diagnostic examples. Obtain original annotations and photos from the [COCO project](https://cocodataset.org/#download). Check provider access terms for datasets, pretrained models and third-party code before any redistribution. The repository contains measurement records and research source code. It does not convey rights to external model weights, datasets or upstream repositories.
