"""Opt in to one unoccupied server GPU before any CUDA import."""

import os
import subprocess
import sys


def reserve():
    if sys.platform != "linux" or os.environ.get("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("This experiment runs only on a designated remote Linux GPU")
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise RuntimeError("Select a single GPU by UUID")

    def query(fields):
        return subprocess.check_output(
            ["nvidia-smi", "-i", uuid, fields, "--format=csv,noheader,nounits"], text=True
        ).strip()

    actual, used, free, utilization = [
        x.strip() for x in query("--query-gpu=uuid,memory.used,memory.free,utilization.gpu").split(",")
    ]
    if (
        actual != uuid
        or int(used) > 50
        or int(free) < 21760
        or int(utilization) != 0
        or query("--query-compute-apps=pid")
    ):
        raise RuntimeError("GPU is in use or has insufficient free memory")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
