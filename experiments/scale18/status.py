"""Read-only verification of the scale18 script archive and, optionally, a live run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "server"
EXTERNAL = (
    ("sem_native.py", "sem_invert", "SemBind 同图反演"),
    ("native_pair.py", "native_pair200", "Ours 和 Tripwire"),
    ("native_sem.py", "native_sem200", "SemBind 重跑"),
    ("native_seal.py", "native_seal200", "SEAL 重跑"),
)
METHODS = ("pilotbind_lite", "tripwire_gspp", "gspp_s", "seal")


def verify(folder: Path) -> list[str]:
    lines = (SCRIPTS / "sha256.txt").read_text(encoding="ascii").splitlines()
    expected = {}
    for line in lines:
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-z][a-z0-9_]+\.py)", line)
        if not match or match[2] in expected:
            raise ValueError("脚本摘要清单格式错误或文件重复")
        expected[match[2]] = match[1]
    if not expected:
        raise ValueError("脚本摘要清单为空")
    bad = []
    for name, checksum in expected.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            bad.append(name)
    extra = {p.name for p in folder.glob("*.py")} - expected.keys()
    print(f"{folder.name}  脚本与清单一致 {len(expected)-len(bad)}/{len(expected)}")
    if extra:
        print("清单外的脚本", ", ".join(sorted(extra)))
    if bad:
        print("缺少或内容不同", ", ".join(sorted(bad)))
    return bad


def running(root: Path) -> dict[str, list[int]] | None:
    """Only inspect this account's Python commands launched from this checkout."""
    proc = Path("/proc")
    if not sys.platform.startswith("linux") or not proc.is_dir():
        return None
    found: dict[str, list[int]] = {}
    cwd = root.parent.parent.parent
    for path in proc.iterdir():
        if not path.name.isdecimal():
            continue
        try:
            if path.stat().st_uid != os.geteuid() or (path / "cwd").resolve(strict=True) != cwd:
                continue
            cmd = (path / "cmdline").read_bytes().split(b"\0")
            if not Path(os.fsdecode(cmd[0])).name.startswith("python"):
                continue
            for raw in cmd[1:]:
                if raw.endswith(b".py"):
                    file = Path(os.fsdecode(raw))
                    if (cwd / file).resolve().parent == root:
                        found.setdefault(file.name, []).append(int(path.name))
                    break
        except (OSError, ValueError, RuntimeError):
            continue
    return found


def tail(path: Path) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, os.fstat(stream.fileno()).st_size - 4096))
        return stream.read().decode("utf-8", errors="replace")


def show_queue(path: Path, procs: dict[str, list[int]] | None, script: str) -> None:
    if not path.exists():
        print(script, "没有批次状态文件")
        return
    state = json.loads(path.read_bytes())
    pid = state.get("process", state.get("pid"))
    if procs is None:
        status = "仅文件记录"
    else:
        status = "进程存在" if pid in procs.get(script, []) else "未找到对应进程，状态可能已过期"
    print(
        f"{script}  PID {pid}  {status}  更新 {state['updated']} UTC\n"
        f"  完成 {len(state['completed'])}/{state['total']}  "
        f"记录为运行中 {len(state['active'])}  失败 {len(state['failed'])}"
    )
    for key in ("active", "failed"):
        for name, details in sorted(state[key].items()):
            log = path.parent / "jobs" / Path(details["log"]).name
            print(f"  {key}  {name}  PID {details['pid']}  {log}")


def show_live(root: Path) -> None:
    if not (root / "measure_state.json").is_file():
        raise ValueError("没有找到 measure_state.json，请指定运行目录")
    print("读取时间", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    procs = running(root)
    paper = root / "paper200"
    show_queue(root / "measure_state.json", procs, "measure.py")
    show_queue(paper / "batch.json", procs, "published_batches.py")
    print("独立进程与日志")
    for name, filename, title in EXTERNAL:
        log = root / "log" / (filename + ".log")
        text = tail(log)
        ids = None if procs is None else procs.get(name, [])
        if ids:
            last = text.strip().splitlines()[-1] if text.strip() else ""
            status = "等候空闲设备" if last.startswith("waiting for an idle device") else "进程存在"
            status += "  PID " + ", ".join(map(str, sorted(ids)))
        elif ids is None:
            status = "仅文件记录"
        elif "Traceback (most recent call last)" in text:
            status = "未见进程，日志有异常"
        else:
            status = "未见对应进程，查日志和落盘计数"
        print(f"  {title}  {status}  {log.relative_to(root)}")
    restored = root / "fair" / "sembind_author" / "endpoints"
    print("同图反演已保存", sum(1 for _ in restored.glob("*/*.npz")), "/ 400")
    print("已写入的每四张一组的评分记录折算为来源数，未逐图复核")
    for method in METHODS:
        folder = root if method == METHODS[0] else root / "fair"
        fresh = folder / "fresh" / "test" / "scores" / method
        final = paper / method / "scores"
        count = 4 * sum(1 for _ in fresh.glob("[0-9][0-9][0-9][0-9].json.gz"))
        issued = sum(1 for _ in (paper / method / "clean").glob("*.npz"))
        done = 4 * sum(1 for _ in final.glob("[0-9][0-9][0-9][0-9].json.gz"))
        print(f"  {method:16s}  扩样 {count}/500  重跑原图 {issued}/200  重跑评分 {done}/200")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Linux 服务器上的 runs/budget/scale18")
    args = parser.parse_args()
    try:
        bad = verify(SCRIPTS)
        if args.run:
            root = args.run.resolve(strict=True)
            bad += verify(root)
            show_live(root)
        return 1 if bad else 0
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print("无法核对", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
