"""One finite paired study on explicitly selected GPUs. No model or data downloads."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.sd21.protocol import digest

from .quality import RELEASES
from .suite import DERIVED, FAMILY, GS_FOCUS, LARGE, fingerprint, load, origin, save_once


@dataclass(frozen=True)
class Task:
    label: str
    module: str
    args: tuple[str, ...]
    needs: tuple[str, ...]
    gpu: bool

    def command(self):
        return [sys.executable, "-u", "-m", "experiments.frontier." + self.module, *self.args]


def windows(n, width):
    if n % 20 or width % 20:
        raise ValueError("Split signed work at key boundaries")
    return [(i, min(i + width, n)) for i in range(0, n, width)]


def build(work, *, include_vae=True):
    """Dependencies preserve paired queries and keep calibration fixed at each release."""
    tasks = {}
    home = work / "reports"

    def add(label, module, args, needs=(), *, gpu=True):
        if label in tasks or not set(needs) <= tasks.keys():
            raise ValueError(f"Duplicate or unordered stage {label}")
        tasks[label] = Task(label, module, tuple(map(str, args)), tuple(needs), gpu)
        return label

    def study(label, action, methods=(), needs=(), limits=()):
        args = [work, action, *methods]
        if limits:
            args.extend(("--first", limits[0], "--stop", limits[1]))
        return add(label, "study", args, needs, gpu=not action.startswith("finalize"))

    def pack(group, needs):
        folder = home / group
        inputs = [folder, "--from-work", work] + ["--group", group]
        collect = add("archive_" + group, "archive", inputs, needs, gpu=False)
        compute = add("tables_" + group, "report", [folder, folder / "tables"], [collect], gpu=False)
        return add(
            "check_" + group, "report", [folder, folder / "tables", "--verify"], [compute], gpu=False
        )

    def pools(phase, start, stop, count, requires):
        return add(
            f"pool_{phase}_{start}",
            "pools",
            [work, phase, "--first", start, "--stop", stop, "--draws", count],
            requires,
        )

    def alignment(label, methods, lower, upper, needs):
        return add(
            "alignment_" + label,
            "quality",
            [work, "test", *methods, "--first", lower, "--stop", upper],
            needs,
        )

    direct = [m for m in GS_FOCUS if m not in DERIVED]
    controls = add("gspp_controls", "study", [work, "score_gspp_controls"], gpu=False)
    cal = {m: study("cal_" + m, "calibrate", [m], [controls] if m == "gspp" else []) for m in direct}
    for m in GS_FOCUS:
        if m in DERIVED:
            cal[m] = study("cal_" + m, "calibrate", [m], [cal[origin(m)]])
    gs_ready = study("points_gspp", "finalize_gspp", needs=list(cal.values()))
    signed = {}
    for m in direct:
        signed[m] = [study("eval_" + m, "evaluate", [m], [gs_ready])]
    for m in ("gcos_gspp", "lspd_gspp"):
        signed[m] = [study("eval_" + m, "evaluate", [m], signed["gspp"])]
    m = "pgid_gspp"
    signed[m] = [study("null_" + m, "null_test", [m], [gs_ready])]
    for limits in windows(500, 100):
        signed[m].append(study(f"signed_{m}_{limits[0]}", "test", [m], signed["gspp"], limits))
    first = [t for m in GS_FOCUS for t in signed[m]]
    pack("gspp", first)

    for m in ("pilotbind", "pilotbind_2p", "seal"):
        cal[m] = study("cal_" + m, "calibrate", [m], first)
    large_ready = study("points_large", "finalize_large", needs=list(cal.values()))
    # Long checks are divided into disjoint, balanced key blocks. Each method's
    # independent negative panel is scored once, even when the signed work is split.
    for m in ("pilotbind", "pilotbind_2p", "seal"):
        signed[m] = [study("null_" + m, "null_test", [m], [large_ready])]
    for limits in windows(500, 100):
        for m in ("pilotbind", "pilotbind_2p", "seal"):
            signed[m].append(study(f"signed_{m}_{limits[0]}", "test", [m], [large_ready], limits))
    pack("large", [t for m in LARGE for t in signed[m]])

    # Cap the candidate pool at the largest published budget. All three selectors
    # read immutable prefixes. Independent work can follow the last GS++ measurement.
    verified = add("fit_data", "eigen_prepare", [work, "--first", 0, "--stop", 3524], first)
    fitted = add("fit_receiver", "eigen_fit", [work, "--register"], [verified], gpu=False)
    cal_pool = [pools("cal", a, b, 32, first) for a, b in windows(80, 20)]
    order = (
        "csguard",
        "prc",
        "gs",
        "pilotbind",
        "pilotbind_2p",
        "seal",
        "seal42",
        "suppression",
        "prc512",
        "prc512_s",
        "semantic32",
        "semantic16",
        "semantic8",
    )
    for m in (*order, *FAMILY):
        if m in cal:
            continue
        needs = list(first)
        if FAMILY[m] == "eigen":
            needs.append(fitted)
        if FAMILY[m] == "semantic":
            needs += cal_pool
        if m in DERIVED:
            needs.append(cal[origin(m)])
        cal[m] = study("cal_" + m, "calibrate", [m], needs)
    ready = study("points_full", "finalize", needs=[large_ready, *cal.values()])
    signed["gs"] = [study("eval_gs", "evaluate", ["gs"], [ready])]
    signed["pgid_gs"] = [study("null_pgid_gs", "null_test", ["pgid_gs"], [ready])]
    for limits in windows(200, 40):
        signed["pgid_gs"].append(
            study(f"signed_pgid_gs_{limits[0]}", "test", ["pgid_gs"], signed["gs"], limits)
        )
    for m in ("prc", "tr", "law", "suppression"):
        signed[m] = [study("eval_" + m, "evaluate", [m], [ready])]
    pool200 = [pools("test", a, b, 32, [ready]) for a, b in windows(200, 40)]
    for m in ("semantic32", "semantic16", "semantic8", *FAMILY):
        if m in signed:
            continue
        needs = [ready]
        if m in DERIVED:
            needs += signed[origin(m)]
        if FAMILY[m] == "semantic":
            needs += pool200
        signed[m] = [study("eval_" + m, "evaluate", [m], needs)]
    ref500 = pools("test", 200, 500, 1, [ready])
    common = alignment(
        "common",
        ("unsigned", *RELEASES),
        0,
        200,
        [*pool200, *(t for m in RELEASES for t in signed[m])],
    )
    extended = [m for m in LARGE if m in RELEASES]
    extra = alignment(
        "extended",
        ("unsigned", *extended),
        200,
        500,
        [ref500, *(t for m in extended for t in signed[m])],
    )
    finished = [t for m in FAMILY for t in signed[m]]
    pack("full", [common, extra, *finished])

    if include_vae:
        reads = []
        traces = {}
        for m in RELEASES:
            if FAMILY[m] != "semantic":
                traces[m] = add("vae_" + m, "sensitivity", [work, "invert", m], finished)
        for m in FAMILY:
            if FAMILY[m] != "semantic":
                reads.append(add("reread_" + m, "sensitivity", [work, "read", m], [traces[origin(m)]]))
        add("check_vae", "sensitivity", [work, "summarize"], reads, gpu=False)
    if set(cal) != set(signed) or set(signed) != set(FAMILY):
        raise ValueError("Unscheduled configurations")
    return tasks


def clock_text():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_state(path, state):
    draft = path.with_suffix(".tmp")
    with draft.open("w", encoding="utf-8") as f:
        json.dump(state, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    draft.replace(path)


def idle(device):
    """Never assign an occupied GPU, including GPUs belonging to a different workload."""
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            device,
            "--query-gpu=uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    name, used, free, load_pct = [s.strip() for s in info.split(",")]
    if name != device or int(used) > 50 or int(free) < 21760 or int(load_pct):
        return False
    return not subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()


def task_state(tasks, good, failed, active):
    """Complete jobs on independent branches even if a measurement cannot finish."""
    blocked = set()
    ready = []
    for label, spec in tasks.items():
        if label in good or label in active or label in failed:
            continue
        if any(k in blocked or k in failed for k in spec.needs):
            blocked.add(label)
        elif all(k in good for k in spec.needs):
            ready.append(label)
    return ready, blocked


def schedule(work, devices, tasks, stamp, handle):
    root = work / "batch"
    logs = work / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    plan = {"signature": stamp, "steps": [asdict(v) for v in tasks.values()]}
    plan_id = digest(plan)
    frozen = root / "plan.json"
    if not frozen.exists():
        save_once(frozen, plan)
    if digest(load(frozen)) != plan_id:
        raise ValueError("Batch plan, paths or study signature changed")
    path = root / "status.json"
    stored = load(path) if path.exists() else {}
    if stored.get("plan", plan_id) != plan_id:
        raise ValueError("Incompatible batch state")
    good = set(stored.get("done", []))
    if not good <= tasks.keys() or any(not set(tasks[k].needs) <= good for k in good):
        raise ValueError("Inconsistent completed tasks")
    active, failed, attempts, running = {}, {}, {}, {}
    steps = len(tasks)

    def event(label, **info):
        entry = dict(utc=clock_text(), event=label, **info)
        print(json.dumps(entry, sort_keys=True), flush=True)
        with (root / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def checkpoint(status, blocked):
        write_state(
            path,
            {
                "plan": plan_id,
                "signature": stamp,
                "pid": os.getpid(),
                "status": status,
                "updated": clock_text(),
                "total": steps,
                "done": sorted(good),
                "running": active,
                "failed": failed,
                "blocked": sorted(blocked),
                "attempts": attempts,
            },
        )

    event("start", pid=os.getpid(), steps=steps, complete=len(good), plan=plan_id, signature=stamp)
    no_device_since = None
    last_update = 0.0
    while True:
        changed = False
        for label in list(active):
            process = running[label]
            code = process.poll()
            if code is None:
                continue
            info = active.pop(label)
            del running[label]
            changed = True
            if code == 0:
                good.add(label)
                event("complete", task=label, done=len(good), **info)
            else:
                busy = False
                if info["gpu"] is not None:
                    tail = (logs / info["log"]).read_bytes()[-4096:]
                    busy = b"GPU is in use or has insufficient free memory" in tail
                limit = 6 if busy else 2
                if attempts[label] >= limit:
                    failed[label] = {"exit": code, **info}
                    event("failed", task=label, code=code, **info)
                else:
                    event("retry", task=label, code=code, **info)

        ready, blocked = task_state(tasks, good, failed, active)
        if not ready and not running:
            status = "complete" if len(good) == steps else "incomplete"
            checkpoint(status, blocked)
            event(status, completed=len(good), failed=list(failed), blocked=len(blocked))
            return 0 if status == "complete" else 1
        used = {i["gpu"] for i in active.values()}
        free = []
        if any(tasks[k].gpu for k in ready):
            for d in devices:
                if d not in used and idle(d):
                    free.append(d)
        cpu_available = None not in used
        for label in ready:
            t = tasks[label]
            if t.gpu and not free or not t.gpu and not cpu_available:
                continue
            device = free.pop(0) if t.gpu else None
            if device is None:
                cpu_available = False
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device or "", PYTHONUNBUFFERED="1")
            if t.module == "eigen_fit":
                env.update(OPENBLAS_NUM_THREADS="10", MKL_NUM_THREADS="10", OMP_NUM_THREADS="10")
            attempts[label] = attempts.get(label, 0) + 1
            logfile = logs / f"series_{label}_{time.time_ns()}.log"
            with logfile.open("xb") as f:
                process = subprocess.Popen(
                    t.command(),
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env=env,
                    pass_fds=(handle.fileno(),),
                )
            running[label] = process
            info = {"gpu": device, "pid": process.pid, "log": logfile.name, "started": clock_text()}
            active[label] = info
            event("launch", task=label, **info)
            changed = True

        now = time.monotonic()
        if running:
            no_device_since = None
        elif no_device_since is None:
            no_device_since = now
        elif now - no_device_since >= 4 * 3600:
            checkpoint("no_idle_device", blocked)
            event("no_idle_device", remaining=len(tasks) - len(good))
            return 2
        if changed or now - last_update > 60:
            checkpoint("running" if running else "waiting_for_idle_gpu", blocked)
            last_update = now
        time.sleep(4 if running else 15)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--devices", nargs="+")
    cli.add_argument("--without-vae", action="store_true")
    cli.add_argument("--show", action="store_true")
    args = cli.parse_args()
    work = args.work.resolve()
    tasks = build(work, include_vae=not args.without_vae)
    if args.show:
        print(json.dumps([asdict(t) for t in tasks.values()], indent=2))
        return 0
    if sys.platform != "linux" or os.environ.get("PILOTBIND_REMOTE") != "1":
        cli.error("Run only on the authorized GPU host")
    if (
        not args.devices
        or len(set(args.devices)) != len(args.devices)
        or any(not k.startswith("GPU-") or "," in k for k in args.devices)
    ):
        cli.error("Select distinct GPUs by full UUID")
    import fcntl

    os.umask(0o077)
    root = work / "batch"
    root.mkdir(parents=True, exist_ok=True)
    stamp = fingerprint("test")
    with (root / "writer.lock").open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return schedule(work, args.devices, tasks, stamp, handle)


if __name__ == "__main__":
    raise SystemExit(main())
