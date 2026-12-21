"""Fixed, balanced public RGB inputs for the published Imprint-F comparison."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.budget import imprint
from pair_issue import ARMS, METHODS, OUT, ROOT, batchfile, locked, load, pixel_digest, digest, sha, write
from pair_quality import real, table

HOME = ROOT / "public_inputs"
STEPS = 151
TOTAL = 24


def schedule():
    # Sample one index from each of 24 distinct keys. Pair the same cover and source
    # position across implementations, preserving equal representation of both corpora.
    def order(k):
        return digest(["RGB comparison", 20261221, k])
    keys = sorted(range(50), key=order)[:TOTAL]
    result = []
    for j,k in enumerate(keys):
        pos = k*20 + 2*(int(order(k)[:8],16) % 10) + j%2
        result.append(pos)
    assert len(set(i//20 for i in result)) == TOTAL
    assert sum(i%2 for i in result) == TOTAL//2
    return result


def batches():
    return [schedule()[i:i+4] for i in range(0,TOTAL,4)]


def seal():
    imprint.dependencies(ROOT)
    table()
    plan = dict(release=locked(), positions=schedule(), controls=sha(OUT/"quality_protocol.json"),
                script=sha(__file__), source=imprint.REVISION, solver=sha(imprint.__file__),
                inputs="paired clean release and natural COCO RGB at the same position",
                upstream=imprint.UPSTREAM, number=TOTAL, methods=list(METHODS),
                steps=STEPS, lr=imprint.LR, inversion=50, selection="one final RGB, no verifier feedback")
    dst = OUT / "impact_protocol.json"
    if not dst.exists():
        write(dst, plan)
    import json
    assert json.loads(dst.read_bytes()) == plan
    print("impact", digest(plan))
    return digest(plan)


def export():
    stamp=seal()
    rel=locked()
    HOME.mkdir(exist_ok=True)
    for batch, positions in enumerate(batches()):
        public = {m:[] for m in METHODS}
        public["cover"] = []
        for i in positions:
            bank=load(i-i%4,rel)
            for m in METHODS:
                public[m].append(bank[m][i%4])
            public["cover"].append(real(i,True))
        inputs={m:pixel_digest(images) for m,images in public.items()}
        assert len(set(sum(inputs.values(),[]))) == 12
        dest=HOME/f"rgb{batch}.npz"
        if not dest.exists():
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp, protocol=stamp,
                     **{m:np.stack([np.asarray(x) for x in images]) for m,images in public.items()})
            tmp.replace(dest)
        with np.load(dest,allow_pickle=False) as f:
            assert set(f.files)=={"protocol","cover",*METHODS} and str(f["protocol"])==stamp
            for m,expected in inputs.items():
                assert pixel_digest([Image.fromarray(x) for x in f[m]])==expected
    print("staged",TOTAL)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    if parser.parse_args().seal:
        seal()
    else:
        export()
