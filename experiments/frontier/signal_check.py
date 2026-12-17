"""Paired synthetic control for the PRC sign interface of arXiv:2612.01318 §VI-B."""

import numpy as np

from .suppression import N, RotationCode


def paired(n=20):
    key = bytes(range(32))
    methods = {
        "suppression_sign": RotationCode(key, hard=True),
        "suppression": RotationCode(key, hard=False),
    }
    rng = np.random.default_rng(1955)
    hits = dict.fromkeys(methods, 0)
    for i in range(n):
        expected = methods["suppression"].encode(key, i)
        observation = expected + 1.3 * rng.standard_normal(N)
        for method, code in methods.items():
            if not np.array_equal(expected, code.encode(key, i)):
                raise ValueError("Different signal supplied to the paired readers")
            recovered = code.recover(observation)
            hits[method] += int(recovered is not None and np.array_equal(expected, recovered))
    return {"n": n, **hits}


if __name__ == "__main__":
    print(paired())
