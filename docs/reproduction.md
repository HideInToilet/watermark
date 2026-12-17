# Reproduction guide

Use a checkout of this repository for the evidence audits. The installable package contains the method and its calibrated policy. All inference uses models staged on an authorized remote Linux GPU. The numerical checks need no GPU, reference images, model weights, sibling repository, generation prompt or private issuer database.

## Local numerical replay

The reference CPU environment used Python 3.10.11 and [these direct dependencies](../requirements/cpu.txt). An LDPC 2.x environment may print a compatibility warning for the 1.x decoder interface used in the image acquisition environment.

~~~sh
python -m venv .venv
# Activate this environment in your shell.
python -m pip install -r requirements/cpu.txt
python -m pip install --no-deps .
python -m pilotbind info
python -m unittest discover -s tests
python -m experiments.audit
~~~

Run these commands from the checkout root. For PowerShell, `.venv\Scripts\Activate.ps1` activates the environment. In a POSIX shell use `. .venv/bin/activate`. If the scientific libraries use multithreaded BLAS, a single thread is sufficient. The image studies used `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

A replay reads compressed measurement blocks, recomputes SHA-256 source and data digests, checks paired draft hashes, order, grouping, band dimensions, pooled and local identities, and calibrates from the designated 24 benign sources. It then runs the decision rule on each recorded observation. Reference cosines and expected indices are appended only after classification. Relative comparisons keep whole issuer keys together. The replay includes all 512 random projections, not a selected subset.

The [full audit](../experiments/audit.py) also replays all four paired profiles, recomputes their ranking, checks the packaged policy against the original benign calibration data and verifies all held-out, control and fidelity summaries, source tables and the fresh-key CLI receipt. It checks the simulation archive and its denominators. Repeating the actual simulation is a separate, longer numerical test. No image backend is invoked by the audit.

For individual archived panels, the following commands compare their outputs with the reviewed records. Omit `--check` and specify a separate `--out` folder to write a new copy.

~~~sh
python -m experiments.sd21.replay --check
python -m experiments.confirm.replay --check
python -m experiments.confirm.final --check
python -m experiments.confirm.diagnostics --panel selection --check
python -m experiments.confirm.diagnostics --panel holdout --check
python -m experiments.confirm.fidelity --check
python -m experiments.decision_tables --check
python -m experiments.trajectory_tables --check
python -m experiments.mechanism --check
~~~

Output checks first compare the bytes with LF line endings. A `numeric` match allows absolute differences up to $10^{-12}$ in floating-point summaries, or selected recomputed CSV measurements such as distances and standard errors. Identifiers, verdicts, counts, hashes, recorded scores and raw block digests are exact. Full-precision values remain in the evidence files. See the [comparator](../experiments/serialization.py).

To regenerate the simulation in a fresh output directory, use the following command. Its checkpoints are bound to the simulation source, Python package code, calibration record, numerical library versions, seed, key and trial count. The four signal levels within a trial share the release and noise draw. The pilot uses keys 0 to 7 with the original four-descriptor calibration in [pilot-policy.json](../evidence/pilot-policy.json). The selected run uses keys 8 to 15 with the [packaged calibration](../pilotbind/policy.json). Each simulation has 32,768 numerical trials. They count blind readouts, not independent images.

~~~sh
python -m experiments.coverage --workers 4 --work runs/coverage --out runs/synthetic.json
python -m experiments.coverage --selected --workers 4 --work runs/selected --out runs/selected-synthetic.json
python -m experiments.template --workers 4 --out runs/template
~~~

The [mathematical argument](theory.md) applies to both simulations. The [initial archive](../evidence/synthetic.json) and [selected-policy archive](../evidence/selected-synthetic.json) retain outcomes and conditional coverage for every key and signal level. Each archive includes both a high-similarity case and a case at its own decision boundary.

The [template study](template.md) has its own key stream. Its [per-key blocks](../evidence/template/blocks.json) distinguish a complete payload recovery from an index match. The [summary](../evidence/template/summary.json) is recomputed from these blocks and independent Gaussian quadrature. Each of 2,048 releases contributes four linked readouts. The study measures sign reconstruction, amplitude moments and gain. It does not exercise the deployment decision gates.

### Figures and tables

The [decision figure](../figures/decisions.pdf) uses the source counts in [decisions.json](../figures/decisions.json). The [mechanism figure](../figures/mechanism.pdf) uses the selected method's three accepted Reprompts from the paired comparison, including every randomized control in the source counts. The data are in [mechanism.json](../figures/mechanism.json). The [coverage figure](../figures/coverage.pdf) uses the selected calibration. The [pilot figure](../figures/pilot-coverage.pdf) uses the initial calibration.

Include [panels.tex](../figures/panels.tex), [decisions.tex](../figures/decisions.tex) and [trajectory.tex](../figures/trajectory.tex) using `\input` in a full-width LaTeX layout. Load `graphicx` and compile from the checkout root. The plot captions specify the sampling units and conditioning sets. The source width is 178 mm. The [paired case table](../figures/trajectory_cases.csv) retains the five fixed distances, their limits and the individual withdrawal flags for every query that passed content and purification. Flags are computed before rounding distances to eight decimal places. [trajectory.csv](../figures/trajectory.csv) records the exposure denominator and number of projections that withdrew one or more queries. For random controls it pools counts across surrogates within each draw before summarizing. The [projection cost table](../figures/projection_cost.csv) summarizes joint detection and benign withdrawals from paired draws. [Accepted Reprompt cases](../figures/accepted_reprompts.csv) compare blind scores with post-decision reference values. They are never used to calibrate the method.

Regenerate the plots with `python -m pip install ".[figures]"` followed by `python -m experiments.figures --out runs/figures`.

## Image-level issuance and verification on the server

The original environment used Python 3.10.20, a GeForce RTX 3090, CUDA 12.1 PyTorch wheels and the [listed packages](../requirements/gpu.txt). It used the model files and configuration hashes in [assets.json](../evidence/assets.json). Model weights, dataset images and private keys are outside version control. Follow each asset provider's access terms. The research image path decodes pixels directly without a content filter. Use trusted assets and controlled inputs.

Set the following variables in the remote shell. Replace all example paths and the GPU placeholder. Use the model directories in Diffusers or Transformers layout, and the SSCD TorchScript file. Model loading is offline.

~~~sh
export PILOTBIND_REMOTE=1
export CUDA_VISIBLE_DEVICES=GPU-REPLACE-WITH-AUTHORIZED-IDLE-UUID
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PILOTBIND_SD21=/models/stable-diffusion-2-1-base
export PILOTBIND_SSCD=/models/sscd_disc_mixup.torchscript.pt
export PILOTBIND_DINOV2=/models/dinov2-giant
export PILOTBIND_SD15=/models/stable-diffusion-v1-5
export PILOTBIND_NULL_IMAGES=/datasets/coco/val2017
export CAPTIONS=/datasets/coco/annotations/captions_train2017.json
~~~

`python -m pilotbind info` lists the assets required for the packaged method. SD 1.5 is only a surrogate for evaluation. DINOv2 supplies the selected method's global and local features. The [asset preflight](../experiments/sd21/assets.py) uses all four model inputs.

~~~sh
python -m experiments.sd21.assets --check evidence/assets.json
python -m pilotbind keygen --key private/issuer.sqlite
python -m pilotbind issue --key private/issuer.sqlite \
  --prompt "A blue ceramic bowl on a wooden table beside a window." --out runs/release.png
python -m pilotbind verify --key private/issuer.sqlite --image runs/release.png
~~~

The output is a single JSON object. The verdict field controls acceptance. An index or a local similarity by itself does not authenticate the image. The verifier takes the query and issuer key only. The issuer reserves an index and retrieves its seed in one SQLite transaction before generation, so a failed generation consumes the index. Use one authoritative database. Do not clone it into divergent live issuers or roll it back after issuing images. Rotate the key before exhausting the 32-bit index space. A verifier with this store has secret material. The study keys, derived from public labels, are strictly for reproducibility.

The [CLI smoke test](../experiments/sd21/smoke.py) executes key generation, issuance, PNG reopening, true-key verification and unrelated-key verification in separate processes. It uses temporary stores, destroys its temporary image on exit and records a hash and the two decisions. A new run uses fresh entropy. Timings include model loading.

~~~sh
python -m experiments.sd21.smoke --receipt runs/smoke.json
~~~

## Reacquiring the panels

The [COCO 2017 annotations and validation images](https://cocodataset.org/#download) must already be present on the research server. Dataset reconstruction reads 66 identified training captions and two archived research prompts for the pilot and verifies every hash. Subsequent panels use the locked caption IDs. The data files include no raw images, private deployment keys or latent arrays. Each run requires an empty output directory or a compatible set of intact checkpoints. Existing blocks are checked before reuse. Changed acquisition code produces a different code fingerprint.

~~~sh
python -m experiments.sd21.prepare --captions "$CAPTIONS" --photos "$PILOTBIND_NULL_IMAGES" \
  --out runs/panel.json
python -m experiments.sd21.run --panel runs/panel.json --out runs/pilot --phase all
python -m experiments.confirm.run --captions "$CAPTIONS" --out runs/selection --check-inputs
python -m experiments.confirm.run --captions "$CAPTIONS" --out runs/selection
python -m experiments.confirm.holdout --captions "$CAPTIONS" --out runs/heldout --check-inputs
python -m experiments.confirm.holdout --captions "$CAPTIONS" --out runs/heldout
~~~

The independent check reads the packaged method. The original [held-out caption IDs](../experiments/confirm/holdout.json) and [900 validation photo hashes](../experiments/confirm/natural900.json) are fixed. Keep all research and deployment keys separate. Verify the printed policy name and acquisition fingerprint before interpreting a new run.

To analyze **fresh** records use the pin emitted by the corresponding acquisition and a new destination. The pilot's acquisition fingerprint can also be printed with `python -c "from experiments.sd21.run import code_digest; print(code_digest())"`. The comparison prints its own pin before the first image.

~~~sh
python -m experiments.sd21.replay --input runs/pilot --code-pin "$PILOT_PIN" --out runs/pilot-analysis
python -m experiments.confirm.replay --input runs/selection --code-pin "$SELECTION_PIN" --out runs/selection-analysis
python -m experiments.confirm.final --input runs/heldout --code-pin "$HOLDOUT_PIN" --out runs/heldout-analysis
~~~

The comparison uses the original archived calibration observations so that the four operating points are fixed across runs. The final evaluation uses the packaged selected policy and verifies it against the selection report and a fresh fit of the archived calibration records. No command replaces the packaged policy implicitly. The original acquisition code for the pilot is [b620927](https://github.com/HideInToilet/watermark/tree/b6209275f93acc2ec89cfac41080d62bf596177f). The paired comparison is [f83f08e](https://github.com/HideInToilet/watermark/tree/f83f08e60f2cec031096d946fb91524224d9d911). The [selected operating point](https://github.com/HideInToilet/watermark/tree/29f65129ebbb3a0e6b22e4afae56b9ef0f64d5f1) fixes the deployed thresholds before acquiring the independent check. The original pilot saved nominal policies. The [calibration amendment](../experiments/sd21/analysis-plan.md) preserves their acceptance decisions and recalibrates the distinction between uncertain and strong mismatches.

### Supplemental fidelity measurement

This measurement compares the pre-binding draft with the release for each of the 64 paired sources and each of the two allocations. It requires the staged `lpips==0.1.4` AlexNet v0.1 heads and `alexnet-owt-7be5be79.pth` in the PyTorch checkpoint cache. [The acquisition program](../experiments/confirm/quality.py) checks the weights' hashes locally on the server, disallows downloads and requires *both* regenerated RGB arrays to match their original pixel hashes. It uses the archived selection blocks by default. The mean squared error uses RGB intensities divided by 255. PSNR is computed for each pair from its own error and averaged afterwards. The paired difference resamples whole issuer keys.

~~~sh
python -m experiments.confirm.quality --captions "$CAPTIONS" --out runs/quality --check-inputs
python -m experiments.confirm.quality --captions "$CAPTIONS" --out runs/quality
python -m experiments.confirm.fidelity --input runs/quality --code-pin "$QUALITY_PIN" --out runs/quality-analysis
~~~

Use the quality pin printed by the preceding acquisition command. An exact pixel mismatch stops measurement. Keep these results separate from the contrast between a watermarked image and an independent ordinary generation, and from perceptual quality ratings by people.

A numerical replay tests the archived evidence. New GPU generation can vary with library versions, kernels and hardware. Compare the source identifiers and draft hashes within each paired run. Keep a separate record for every reacquisition.
