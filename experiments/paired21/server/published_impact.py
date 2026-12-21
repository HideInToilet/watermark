"""Execute the existing public implementation on sealed 512x512 RGB input pairs."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.budget import imprint
from experiments.frontier.controls import pixel_digest
from experiments.sd21.protocol import digest, hash_bytes


def run():
    root=Path(os.environ["ROOT"])
    rgb=root/"public_inputs"
    out=root/"cache"/"published_impact"
    out.mkdir(exist_ok=True)
    p=json.loads((root/"outputs/paired/impact_protocol.json").read_bytes())
    assert p["source"] == imprint.REVISION and p["upstream"] == imprint.UPSTREAM
    assert p["solver"] == hash_bytes(Path(imprint.__file__).read_bytes())
    assert p["number"] == 24 and p["steps"] == 151 and p["lr"] == imprint.LR == .01
    methods = p["methods"]
    card = int(os.environ["CARD"])
    assert card in (4,5) and len(methods)==2
    solver=imprint.PublishedImprint(root)
    for i in range(p["number"]//4):
        method=methods[(i+card-4)%2]
        src=rgb/f"rgb{i}.npz"
        with np.load(src,allow_pickle=False) as f:
            assert set(f.files)=={"protocol","cover",*methods} and str(f["protocol"])==digest(p)
            reference=[Image.fromarray(x) for x in f[method]]
            covers=[Image.fromarray(x) for x in f["cover"]]
        assert len(covers)==len(reference)==4
        tag=dict(plan=digest(p), method=method, images=pixel_digest(reference), covers=pixel_digest(covers))
        dest=out/f"{method}-{i}.npz"
        if not dest.exists():
            start=time.monotonic()
            with patch.object(imprint,"STEPS",p["steps"]):
                generated=solver.generate(reference,covers)
            elapsed=time.monotonic()-start
            assert len(generated)==4
            tmp=dest.with_suffix(".tmp.npz")
            np.savez(tmp, inputs=digest(tag), pixels=pixel_digest(generated),
                     images=np.stack([np.asarray(x) for x in generated]), time=elapsed, steps=p["steps"])
            tmp.replace(dest)
        with patch.object(imprint,"STEPS",p["steps"]):
            outputs,dt=imprint.restored(dest,tag)
        assert len(outputs)==4
        imprint.quality(covers,outputs)
        print("complete",method,i+1,round(float(dt),1),flush=True)
    print("finished",card,flush=True)


if __name__=="__main__":
    run()
