"""CSGuard, Algorithms 1 and 2, on the native DDIM track of the SD 2.1 study.

Only the privileged issuer and verifier use constrained DDIM. The evaluation
driver retains its ordinary, unkeyed source inversion for the common benchmark.
"""

from __future__ import annotations

import copy
import math
from collections import OrderedDict
from itertools import pairwise

import numpy as np

from pilotbind.images import Backend, offline_gpu

from . import sembind
from .sembind_signs import derive

METHODS = ("csguard",)
STEPS = 50
PROJECTION_STEP = 20
DIMENSION = 4 * 64 * 64
MEASUREMENTS = 13_107
CACHE_KEYS = 10
NATIVE = 178  # Official GS one-bit convention at nominal 1e-10.
EXACT_1E10 = 179  # First inclusive ideal-binomial cutoff at 1e-10.
EXACT_1E6 = 167


def _check(method):
    if method not in METHODS:
        raise ValueError("Unknown CSGuard method")


def native(method):
    _check(method)
    return {"minimum_matches": NATIVE}


def classify(method, row, point=None):
    _check(method)
    return sembind.classify("gs", row, native(method) if point is None else point)


def calibrate(method, rows):
    _check(method)
    return sembind.calibrate("gs", rows)


def _draw(key, n=DIMENSION, m=MEASUREMENTS):
    """A Gaussian n × (n - m) matrix whose range is a Haar random null space."""
    if not 0 < m < n:
        raise ValueError("Expected 0 < m < n")
    seed = int.from_bytes(derive(key, b"csguard/null-basis"), "big")
    return np.random.default_rng(seed).standard_normal((n, n - m), dtype=np.float32)


def _project(clean, anchor, basis):
    """Euclidean projection onto A z = A anchor using orthonormal columns spanning ker(A)."""
    return anchor + basis @ (basis.T @ (clean - anchor))


def _levels(scheduler):
    # This scheduler is a private copy. Its ascending time grid is also used
    # in reverse at issuance, so the two directions use the same noise levels.
    scheduler.set_timesteps(STEPS)
    ticks = scheduler.timesteps
    if len(ticks) != STEPS or scheduler.config.prediction_type not in ("epsilon", "v_prediction"):
        raise ValueError("Unexpected DDIM grid or denoiser")
    levels = [float(scheduler.initial_alpha_cumprod), *scheduler.alphas_cumprod[ticks].tolist()]
    if not all(0 < b <= a <= 1 for a, b in pairwise(levels)):
        raise ValueError("Invalid DDIM cumulative alphas")
    return tuple((math.sqrt(a), math.sqrt(1.0 - a)) for a in levels)


def _solve(initial, levels, predict, project, *, inverse, velocity=False):
    """Apply CSGuard to predicted clean latents, keeping the DDIM noise term."""
    if len(levels) != STEPS + 1:
        raise ValueError("Expected 50 DDIM transitions")
    z = initial
    anchor = initial if inverse else None
    times = range(STEPS) if inverse else range(STEPS, 0, -1)
    for t in times:
        # The network is evaluated at the noisier endpoint of each DDIM edge.
        pred = predict(z, t if inverse else t - 1)
        signal, noise = levels[t]
        if velocity:
            clean, epsilon = signal * z - noise * pred, signal * pred + noise * z
        else:
            epsilon = pred
            clean = (z - noise * epsilon) / signal
        if not inverse and t == PROJECTION_STEP:
            anchor = clean
        if t < PROJECTION_STEP:
            clean = project(clean, anchor)
        signal_next, noise_next = levels[t + 1 if inverse else t - 1]
        z = signal_next * clean + noise_next * epsilon
    return z


class Adapter:
    """A zero-bit issuer with one GS key and one sensing subspace per key block."""

    def __init__(self, method: str, backend: Backend):
        _check(method)
        self.backend = backend
        self._bases = OrderedDict()
        self._scheduler = None

    def _basis(self, torch, key):
        if key in self._bases:
            self._bases.move_to_end(key)
            return self._bases[key]
        if len(self._bases) >= CACHE_KEYS:
            self._bases.popitem(last=False)
        matrix = torch.as_tensor(_draw(key), dtype=torch.float32, device="cuda")
        q = torch.linalg.qr(matrix, mode="reduced").Q
        if not torch.isfinite(q).all():
            raise ValueError("Non-finite CSGuard null basis")
        self._bases[key] = q
        return q

    def _run(self, initial, keys, prompts=None):
        torch = offline_gpu()
        pipe = self.backend.pipe
        inverse = prompts is None
        if self._scheduler is None:
            self._scheduler = copy.deepcopy(self.backend.inverse)
            self._levels = _levels(self._scheduler)
            self._ticks = self._scheduler.timesteps.to("cuda")
        scheduler = self._scheduler

        with torch.inference_mode():
            bases = [self._basis(torch, key) for key in keys]
            if inverse:
                empty, _ = pipe.encode_prompt([""], "cuda", 1, False)
                text = empty.expand(len(initial), -1, -1)
            else:
                pos, neg = pipe.encode_prompt(prompts, "cuda", 1, True)
                text = torch.cat([neg, pos])

            def predict(x, slot):
                tick = self._ticks[slot]
                sample = x.to(dtype=pipe.unet.dtype)
                inputs = sample if inverse else torch.cat([sample, sample])
                output = pipe.unet(
                    scheduler.scale_model_input(inputs, tick),
                    tick,
                    encoder_hidden_states=text,
                    return_dict=False,
                )[0].float()
                if inverse:
                    return output
                neg, pos = output.chunk(2)
                return neg + 7.5 * (pos - neg)

            def project(clean, anchor):
                # Matrix-vector products keep mixed-key control batches aligned
                # without creating a batch-sized copy of a large basis.
                return torch.stack(
                    [
                        _project(x.flatten(), y.flatten(), q)
                        for x, y, q in zip(clean, anchor, bases, strict=True)
                    ]
                ).reshape_as(clean)

            z = _solve(
                torch.as_tensor(initial, dtype=torch.float32, device="cuda"),
                self._levels,
                predict,
                project,
                inverse=inverse,
                velocity=scheduler.config.prediction_type == "v_prediction",
            )
            if not torch.isfinite(z).all():
                raise ValueError("Non-finite constrained DDIM trajectory")
            if inverse:
                return z.cpu().numpy()

            from PIL import Image

            latents = (z / pipe.vae.config.scaling_factor).to(dtype=pipe.vae.dtype)
            pixels = pipe.vae.decode(latents, return_dict=False)[0].float()
            if not torch.isfinite(pixels).all():
                raise ValueError("Non-finite CSGuard image")
            rgb = (pixels / 2 + 0.5).clamp(0, 1).mul(255).round().byte()
            return [Image.fromarray(a) for a in rgb.permute(0, 2, 3, 1).cpu().numpy()]

    def issue(self, prompts, key, seeds, indices):
        if not prompts or len(prompts) != len(seeds) or len(prompts) != len(indices):
            raise ValueError("Invalid CSGuard issuance batch")
        initial = np.stack(
            [sembind._latent("gs", key, s, i) for s, i in zip(seeds, indices, strict=True)]
        )
        return self._run(initial, [key] * len(prompts), prompts)

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid CSGuard verification batch")
        # The common endpoint belongs to an unkeyed trajectory. Algorithm 2
        # needs only the VAE encoding of the query and its own private matrix.
        starts = np.stack([path[0] for path in traces])
        if starts.shape != (len(images), 4, 64, 64) or not np.isfinite(starts).all():
            raise ValueError("Invalid CSGuard VAE encodings")
        final = self._run(starts, keys)
        return [sembind._measure("gs", k, z) for k, z in zip(keys, final, strict=True)]
