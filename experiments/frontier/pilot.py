"""PilotBind paired-study adapter. Public evaluation seeds are not private keys."""

import hmac

import numpy as np

from pilotbind.recovery.verified import RATES, Verifier, decision, issue

METHODS = ("pilotbind", "pilotbind_2p")
POLICY = {"policy": "pilotbind-multitime-v2"}


def classify(method, row, point=None):
    if method not in METHODS or (point is not None and point != POLICY):
        raise ValueError("Invalid PilotBind policy")
    return decision(row)[0]


def calibrate(method, rows):
    if len(rows) != 1000 or method not in METHODS:
        raise ValueError("Expected 1,000 unmarked calibration controls")
    return dict(POLICY)


class Adapter:
    def __init__(self, method, backend):
        if method not in METHODS:
            raise ValueError("Unsupported PilotBind variant")
        self.backend = backend
        self.rates = RATES if method == "pilotbind" else (1.0,)
        self.reader = Verifier(backend)

    def issue(self, prompts, key, seeds, indices):
        rngs = [
            np.random.default_rng(
                int.from_bytes(
                    hmac.digest(key, b"pilotbind/evaluation/" + s.to_bytes(8, "big"), "sha256"), "big"
                )
            )
            for s in seeds
        ]
        return issue(self.backend, self.reader.key(key), prompts, indices, rngs, rates=self.rates)

    def score(self, images, traces, keys):
        return self.reader.score(images, traces, keys)
