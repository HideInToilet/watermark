"""Spatial sign layers for the paper comparisons in sembind.md.

These are deterministic experimental instances. They do not use the DCT
carrier, the expected message, or any query-specific state at verification.
"""

from __future__ import annotations

import hashlib
import hmac
import math
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import erf

from pilotbind.carrier import _pack_gf2_matrix, gf2_row_reduce_and_solve_packed

N = 4 * 64 * 64
HEADER = N // 2
SIGN_DENOM = math.sqrt(2 * 1.5 * (1 + 1.5))
PRC_LIMIT = math.sqrt(2 * math.log(1e6))
GS_LIMIT = 167  # P[Binomial(256, .5) >= 167] = 6.22e-7


def derive(key: bytes, domain: bytes) -> bytes:
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("Expected a 32-byte benchmark key")
    return hmac.digest(key, b"frontier/semantics/1/" + domain, "sha256")


def _bits(index):
    if type(index) is not int or not 0 <= index < 2**32:
        raise ValueError("Expected a 32-bit index")
    return np.unpackbits(np.frombuffer(index.to_bytes(4, "big"), np.uint8))


def _index(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def _signs(bits):
    return 1.0 - 2.0 * bits


def _system(n, width, secpar, rng):
    """Gunn et al. LDPC construction with row weight three and independent parents."""
    first = width + secpar
    child = np.arange(first, n, dtype=np.int32)
    # Uniform ordered pair without replacement among rows preceding each child.
    left = rng.integers(0, child)
    right = rng.integers(0, child - 1)
    right += right >= left
    g = np.empty((n, width), dtype=np.uint8)
    g[:first] = rng.integers(0, 2, size=(first, width), dtype=np.uint8)
    for c, a, b in zip(child, left, right, strict=True):
        g[c] = g[a] ^ g[b]
    order = rng.permutation(n)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(n)
    columns = inverse[np.column_stack((left, right, child))].ravel()
    parity = csr_matrix(
        (np.ones(columns.size, np.uint8), columns, np.arange(0, columns.size + 1, 3)),
        shape=(n - first, n),
    )
    parity.sort_indices()
    return g[order], parity


def _wide_solve(packed, y, width):
    """Gauss-Jordan on packed columns, with the released decoder's pivot order."""
    # Represent each column by one integer, one bit per confidence-sorted row.
    # The high-confidence rows often have low rank, so include all rows at once.
    matrix = np.unpackbits(packed, axis=1, count=width, bitorder="little")
    columns = [
        int.from_bytes(values, "little") for values in np.packbits(matrix.T, axis=1, bitorder="little")
    ]
    columns.append(int.from_bytes(np.packbits(y, bitorder="little"), "little"))
    for j in range(width):
        active = columns[j] >> j
        if not active:
            return None
        target = 1 << j
        pivot = (active & -active) << j
        swap = pivot ^ target
        # After the row swap, all other rows with a one in column j receive
        # the pivot row by XOR. Include the right hand side in both operations.
        eliminate = (columns[j] ^ swap) ^ target
        for k in range(j + 1, width + 1):
            col = columns[k]
            if pivot != target and bool(col & target) != bool(col & pivot):
                col ^= swap
            if col & target:
                col ^= eliminate
            columns[k] = col
    raw = (columns[-1] & ((1 << width) - 1)).to_bytes((width + 7) // 8, "little")
    return np.unpackbits(np.frombuffer(raw, np.uint8), count=width, bitorder="little")


class _PrcCode:
    """Key and BP/ordered-statistics decoder shared by the two sign layers."""

    def __init__(self, rng, message_bits, *, header):
        self.n = HEADER if header else N
        secpar = math.comb(self.n, 3).bit_length() - 1
        # GS++ embeds the seed directly. Full PRC also uses test and random bits.
        self.random = 0 if header else secpar
        tests = 0 if header else 20
        self.width = message_bits + self.random + tests
        entropy = message_bits if header else self.random
        self.noise = 1 - 2 ** (-secpar / entropy**2)
        self.iterations = int(math.log(self.n, 3))
        self.generator, self.parity = _system(self.n, self.width, secpar, rng)
        self.test = rng.integers(0, 2, size=tests, dtype=np.uint8)
        self.pad = np.zeros(self.n, np.uint8) if header else rng.integers(0, 2, self.n, dtype=np.uint8)
        if self.width <= 127:
            self.lo, self.hi = _pack_gf2_matrix(self.generator)
        else:
            self.packed = np.packbits(self.generator, axis=1, bitorder="little")
            # Retain the packed form alone for multi-key 512-bit control panels.
            self.generator = None

    def encode(self, payload):
        g = self.generator
        if g is None:
            g = np.unpackbits(self.packed, axis=1, count=self.width, bitorder="little")
        return _signs(((g @ payload) & 1) ^ self.pad)

    def recover(self, received, order):
        if self.width > 127:
            return _wide_solve(self.packed[order], received[order], self.width)
        # Row pivoting gives exactly the full solution once the sorted prefix
        # contains enough independent rows. Increase the prefix only on rank loss.
        size = self.width + 32
        while True:
            rows = order[:size]
            solved = gf2_row_reduce_and_solve_packed(
                self.lo[rows], self.hi[rows], received[rows], self.width
            )
            if solved is not None or size >= self.n:
                return solved
            size *= 2

    def decode(self, posterior):
        from ldpc import bp_decoder

        soft = posterior * _signs(self.pad) * (1 - 2 * self.noise)
        decoder = bp_decoder(
            self.parity,
            channel_probs=(1 - np.abs(soft)) * 0.5,
            max_iter=self.iterations,
            bp_method="product_sum",
        )
        recovered = decoder.decode((soft < 0).astype(np.uint8)).astype(np.uint8)
        with np.errstate(over="ignore"):
            p = 1 / (1 + np.exp(np.asarray(decoder.log_prob_ratios, dtype=np.float64)))
        order = np.argsort(-np.abs(p - 0.5))
        return self.recover(recovered, order), _signs(recovered ^ self.pad), soft

    def statistic(self, soft):
        # Gunn et al. Detect, written using half log-odds to avoid cancellation.
        products = soft[self.parity.indices.reshape(-1, 3)].prod(axis=1)
        weights = np.arctanh(products)
        norm = np.linalg.norm(weights)
        return float(weights.sum() / norm) if norm else 0.0


class _SignLayer:
    def __init__(self, method, key):
        if method not in ("gspp", "prc", "prc512"):
            raise ValueError("Unsupported sign layer")
        self.method = method
        self.gs = method == "gspp"
        rng = np.random.default_rng(int.from_bytes(derive(key, method.encode() + b"/code"), "big"))
        self.code = _PrcCode(rng, 512 if method == "prc512" else 32, header=self.gs)
        if self.gs:
            self.stream_key = derive(key, b"gspp/stream")
            self.owner = rng.integers(0, 2, size=(16, 16), dtype=np.uint8)

    def stream(self, seed):
        """SHA-256 of the seed and issuer key, expanded to 8192 bits by SHAKE256."""
        digest = hashlib.sha256(np.packbits(seed).tobytes() + self.stream_key).digest()
        stream = hashlib.shake_256(digest).digest(HEADER // 8)
        return _signs(np.unpackbits(np.frombuffer(stream, np.uint8)))

    def owner_pattern(self, seed):
        return self.stream(seed) * _signs(np.tile(self.owner, (2, 4, 4)).ravel())

    def encode_signs(self, index, rng):
        code = self.code
        message = rng.integers(0, 2, 512, dtype=np.uint8) if self.method == "prc512" else _bits(index)
        random = rng.integers(0, 2, code.random, dtype=np.uint8)
        payload = np.concatenate((code.test, random, message))
        clean = code.encode(payload)
        noisy = clean * _signs(rng.random(code.n) < code.noise)
        if self.gs:
            owner = self.owner_pattern(message)
            noisy, clean = np.concatenate((noisy, owner)), np.concatenate((clean, owner))
        return noisy, clean, payload

    def decode_blind(self, z_1d):
        """Decode an unknown query. Only an accepted 32-bit index yields a sign estimate."""
        z = np.asarray(z_1d, dtype=np.float64).reshape(-1)
        if z.size != N or not np.isfinite(z).all():
            raise ValueError("Expected one finite SD 2.1 endpoint")
        posterior = erf(z / SIGN_DENOM)
        code = self.code
        payload, bp_signs, soft = code.decode(posterior[: code.n])
        if self.gs:
            if payload is None:
                return {
                    "detected": False,
                    "index_hat": None,
                    "sigma_hat": None,
                    "candidate": None,
                    "gs_matches": 0,
                }
            stream = self.stream(payload)
            # Yang et al., Eq. 14. The first-order LLR is proportional to the posterior.
            votes = (posterior[HEADER:] * stream).reshape(2, 4, 16, 4, 16).sum(axis=(0, 1, 3))
            matches = int(np.count_nonzero((votes < 0) == self.owner))
            detected = matches >= GS_LIMIT
            index = _index(payload)
            estimate = None
            if detected:
                estimate = np.concatenate((code.encode(payload), self.owner_pattern(payload)))
            return {
                "detected": detected,
                "index_hat": index if detected else None,
                "sigma_hat": estimate,
                "candidate": index,
                "gs_matches": matches,
            }
        stat = code.statistic(soft)
        decoded = payload is not None and np.array_equal(payload[: len(code.test)], code.test)
        index = _index(payload[-32:]) if decoded and self.method == "prc" else None
        return {
            "detected": decoded or (self.method == "prc512" and stat >= PRC_LIMIT),
            "index_hat": index,
            "sigma_hat": bp_signs if index is not None else None,
            "decoded": decoded,
            "detect_z": stat,
            "detect": stat >= PRC_LIMIT,
        }


@lru_cache(maxsize=24)
def get_sign_layer(method: str, key: bytes):
    return _SignLayer(method, key)
