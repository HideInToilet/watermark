"""PGID-F as a verification stage on shared, unmodified sign carriers.

The detection-loss alert follows Duong et al. §4.1 and Reject and Report §5.1.
See pgid.md for sources, parameters and differences in the deployment model.
"""

from __future__ import annotations

import numpy as np

from pilotbind.images import Backend, offline_gpu

from . import sembind

CARRIERS = {"pgid_gspp": "gspp", "pgid_prc": "prc", "pgid_gs": "gs"}
METHODS = tuple(CARRIERS)
STEPS = 50
SKIP = 3
GUIDANCE = 0.001


def _carrier(method):
    if method not in CARRIERS:
        raise ValueError("Unknown PGID-F variant")
    return CARRIERS[method]


def native(method):
    carrier = _carrier(method)
    if carrier == "gs":
        # Strictly more than 181 of 256 bits in the PGID pipeline.
        return {"minimum_matches": 182}
    return sembind.native(carrier)


def _raw_gate(method, raw, point):
    return sembind.classify(_carrier(method), raw, point) == "W"


def classify(method, row, point=None):
    """Use one sign threshold on both readings. No extra PGID-specific threshold."""
    _carrier(method)
    threshold = native(method) if point is None else point
    if not _raw_gate(method, row["before"], threshold):
        return "N"
    if row["after"] is None:
        raise ValueError("Missing PGID-F refinement for an eligible reading")
    if _raw_gate(method, row["after"], threshold):
        return "W"
    return "F"


def calibrate(method, rows):
    """Pass the scored null rows. The external detector inherits the raw carrier point."""
    carrier = _carrier(method)
    return sembind.calibrate(carrier, [row["before"] for row in rows])


def _refine(initial, depth, invert, denoise):
    """Progressive projection in algorithmic step coordinates, low to high noise."""
    if depth not in (4, 15):
        raise ValueError("Unexpected PGID-F stopping step")

    # Only the first depth - SKIP points enter the guidance term. The driver
    # has already supplied the full inversion's endpoint for the initial gate.
    reference = [initial]
    for i in range(depth - SKIP):
        reference.append(invert(reference[-1], i))

    z = initial
    for stop in range(1, depth + 1):
        for i in range(max(0, stop - SKIP)):
            proposal = invert(z, i)
            z = proposal + GUIDANCE * (proposal - reference[i + 1])
        for i in reversed(range(stop)):
            z = denoise(z, i)

    for i in range(STEPS):
        z = invert(z, i)
    return z


class Adapter:
    """Use the base method's exact images, keys and initial inversion."""

    def __init__(self, method: str, backend: Backend):
        self.method = method
        self.base = _carrier(method)
        self.carrier = sembind.Adapter(self.base, backend)
        self.backend = backend
        self.depth = 15 if self.base == "gs" else 4
        self.point = None
        self.schedulers = None

    def set_point(self, point):
        """Enable the same early exit for the native and calibrated decisions."""
        self.point = dict(point) if point is not None else None

    def issue(self, prompts, key, seeds, indices):
        return self.carrier.issue(prompts, key, seeds, indices)

    def _eligible(self, raw):
        if _raw_gate(self.method, raw, native(self.method)):
            return True
        if self.base == "gs" and _raw_gate(self.method, raw, {"minimum_matches": 167}):
            return True
        if self.point is not None:
            return _raw_gate(self.method, raw, self.point)
        # PRC uses a fixed codeword test. Before GS or GS++ calibration, retain
        # every reading that could pass even the least restrictive count.
        return self.base != "prc" and _raw_gate(self.method, raw, {"minimum_matches": 1})

    def _project(self, starts):
        torch = offline_gpu()
        from diffusers import DDIMInverseScheduler, DDIMScheduler

        pipe = self.backend.pipe
        if self.schedulers is None:
            config = pipe.scheduler.config
            up = DDIMInverseScheduler.from_config(config)
            down = DDIMScheduler.from_config(config)
            for scheduler in (up, down):
                scheduler.set_timesteps(STEPS, device="cuda")
            if not torch.equal(up.timesteps, down.timesteps.flip(0)):
                raise ValueError("PGID-F expects matching DDIM noise levels")
            self.schedulers = up, down
        up, down = self.schedulers
        with torch.inference_mode():
            z = torch.as_tensor(starts, dtype=pipe.unet.dtype, device="cuda")
            empty, _ = pipe.encode_prompt([""], "cuda", 1, False)
            text = empty.expand(len(z), -1, -1)

            def advance(x, scheduler, t):
                pred = pipe.unet(
                    scheduler.scale_model_input(x, t),
                    t,
                    encoder_hidden_states=text,
                    return_dict=False,
                )[0]
                return scheduler.step(pred, t, x, return_dict=False)[0]

            projected = _refine(
                z,
                self.depth,
                lambda x, i: advance(x, up, up.timesteps[i]),
                lambda x, i: advance(x, down, down.timesteps[STEPS - 1 - i]),
            )
            return projected.float().cpu().numpy()

    def score(self, images, traces, keys):
        if not images or len(images) != len(traces) or len(images) != len(keys):
            raise ValueError("Invalid PGID-F verification batch")
        starts = np.stack([trace[0] for trace in traces])
        if starts.shape != (len(images), 4, 64, 64) or not np.isfinite(starts).all():
            raise ValueError("PGID-F requires finite, aligned initial latents")
        before = self.carrier.score(images, traces, keys)
        rows = [{"before": row, "after": None, "index_hat": row["index_hat"]} for row in before]
        eligible = [i for i, raw in enumerate(before) if self._eligible(raw)]
        if eligible:
            # Keep the original U-Net batch shape on mixed batches so that
            # the compute shortcut cannot change the precision of another row.
            projected = self._project(starts)
            after = self.carrier.score(
                [images[i] for i in eligible],
                [{50: projected[i]} for i in eligible],
                [keys[i] for i in eligible],
            )
            for i, raw in zip(eligible, after, strict=True):
                rows[i]["after"] = raw
        return rows
