"""Generate a draft and then bind one or more fixed-point feature updates."""

import numpy as np

from pilotbind.channel import Sketch


def release(backend, key, prompts, numbers, rngs, *, updates=1):
    if type(updates) is not int or updates < 1:
        raise ValueError("Expected at least one feature update")
    if not prompts or not len(prompts) == len(numbers) == len(rngs):
        raise ValueError("Mismatched issuing inputs")
    signs = [key.encode_signs(n, rng)[0] for n, rng in zip(numbers, rngs, strict=True)]
    sketches = [Sketch(key.k_prng, i, cache=updates > 1) for i in numbers]
    z = np.stack([obj.draft(s) for obj, s in zip(sketches, signs, strict=True)])
    generated = backend.generate(prompts, z)
    for _ in range(updates):
        features = backend.features(generated)
        z = np.stack([obj.embed(s, f) for obj, s, f in zip(sketches, signs, features, strict=True)])
        generated = backend.generate(prompts, z)
    return generated
