#!/usr/bin/env python3
"""Shared Scholar worker pool: one resumable Slurm job runs work items from a directory queue on scratch.

We may run ONE Scholar job, so every agent's Scholar work goes through this pool. Stdlib only.

Queue (POOL=/scratch/scholar/manors/languagespec/pool):
  pending/<prio>-<time>-<id>.json   waiting items; a worker claims one by atomic rename to running/
  running/  done/  failed/          item states; logs/<id>.<attempt>.log holds each attempt's stdout+stderr
  item = {"id", "cmd" (bash string), "cwd", "env": {..}, "gpu": bool, "max_retries": int, "priority":
          "high"|"normal"|"low", "retries", "interrupts", "history": [...]}
  An attempt that exits non-zero (segfault included) goes back to pending with retries + 1, or to failed after
  max_retries. Items cut off by the job ending (walltime SIGTERM, node death) go back to pending without a
  retry charge. Items must be resumable: a re-run should skip the work it already finished.

From the mini PC (runs over `ssh scholar`):
  python3 scripts/v2/scholar_pool.py submit --id NAME --cwd DIR [--gpu] [--priority high] [--max-retries 3] \
      [--env K=V ...] -- CMD ...          # queue an item and start the pool job if it is not running
  python3 scripts/v2/scholar_pool.py status [--logs ID]   # counts, running items, the job; or an item's log tail
  python3 scripts/v2/scholar_pool.py wait ID [ID ...]     # block until every item is done or failed
  python3 scripts/v2/scholar_pool.py start [--sbatch-args "-N 3"]   # submit the pool job if it is not running
  python3 scripts/v2/scholar_pool.py start --second --sbatch-args="-N 8 -t 05:00:00"   # a second job on the same
      queue (ls_pool2_languagespec, --no-requeue); only while two jobs are allowed
  python3 scripts/v2/scholar_pool.py cancel ID            # drop a pending item
  touch $POOL/stop                                       # every node returns its items and exits, no requeue
On Scholar, inside the job (scripts/v2/ls_pool_languagespec.sbatch):
  python3 scholar_pool.py serve [--gpus auto] [--per-gpu 1] [--cpus 4] [--idle-exit-min 20]
    --per-gpu slots per visible GPU (MIG slices count as GPUs) plus --cpus CPU slots; on SIGTERM it stops every
    attempt, returns the items to pending, and requeues its own job (same job id, so never two of our jobs)
    when work remains. It exits after --idle-exit-min minutes with an empty queue.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

POOL = Path(os.environ.get("LS_POOL", "/scratch/scholar/manors/languagespec/pool"))
STATES = ("pending", "running", "done", "failed", "logs", "bin", "bad")  # bad/: pending files that do not parse
PRIO = {"high": 0, "normal": 5, "low": 9}
JOB_NAME = "ls_pool_languagespec"
JOB_NAME2 = "ls_pool2_languagespec"  # optional second job draining the same queue (no requeue, fixed end time)
SBATCH = "ls_pool_languagespec.sbatch"
HERE = Path(__file__).resolve().parent
DETERMINISTIC = "--xla_gpu_deterministic_ops=true"  # XLA flag every GPU item runs with


# ---- item files ----

def _write(path: Path, item: dict) -> None:
    # temp name unique per writer: two nodes rewriting one item must not share (and clobber) one temp file
    tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(item, indent=1))
    os.replace(tmp, path)


def _find(item_id: str, states=("pending", "running", "done", "failed")) -> tuple[str, Path] | None:
    for s in states:
        for p in (POOL / s).glob(f"*-{item_id}.json"):
            if p.name.split("-", 2)[2] == f"{item_id}.json":
                return s, p
    return None


def _others_active(window_s: float) -> bool:
    # an item is running on some node and its log grew within window_s: an idle node stays to take later items
    # (its allocation is held until the job ends anyway); a dead node's stale running item does not count
    now = time.time()
    return any(now - lg.stat().st_mtime < window_s for r in (POOL / "running").glob("*.json")
               for lg in (POOL / "logs").glob(f"{r.name.split('-', 2)[2][:-5]}.*.log"))


def _init() -> None:
    for s in STATES:
        (POOL / s).mkdir(parents=True, exist_ok=True)


# ---- serve (inside the Slurm job) ----

def _gpus(spec: str) -> list[str]:
    # MIG slice UUIDs when present (one CUDA device each), else the GPU indices Slurm gave us
    if spec != "auto":
        return [g for g in spec.split(",") if g]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    mig = [l.split("UUID:")[1].strip(" )") for l in out.splitlines() if "MIG" in l and "UUID:" in l]
    if mig:
        return mig
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [g for g in vis.split(",") if g] or [str(i) for i, l in enumerate(out.splitlines()) if l.startswith("GPU")]


def _epoch() -> str:
    return f"{os.environ.get('SLURM_JOB_ID', 'local')}.{os.environ.get('SLURM_RESTART_COUNT', '0')}"


class Slot:
    def __init__(self, name: str, gpu: str | None):
        self.name, self.gpu = name, gpu
        self.proc: subprocess.Popen | None = None
        self.path: Path | None = None
        self.item: dict | None = None
        self.log = None


def _claim(gpu: bool) -> tuple[Path, dict] | None:
    for p in sorted((POOL / "pending").glob("*.json")):
        try:
            item = json.loads(p.read_text())
        except OSError:
            continue
        except ValueError as e:  # never parses on retry: quarantine it, logged, instead of skipping it forever
            try:
                os.rename(p, POOL / "bad" / p.name)
                print(f"{time.strftime('%F %T')} claim: {p.name} does not parse ({e}), moved to bad/", flush=True)
            except OSError:
                pass
            continue
        if bool(item.get("gpu")) != gpu:
            continue
        dst = POOL / "running" / p.name
        try:
            os.rename(p, dst)  # atomic: exactly one worker wins
        except OSError:
            continue
        return dst, item
    return None


def _start(slot: Slot, path: Path, item: dict) -> None:
    attempt = item.get("retries", 0) + item.get("interrupts", 0)
    env = dict(os.environ)
    env["LS_POOL_ITEM"], env["LS_POOL_SLOT"] = item["id"], slot.name
    if slot.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = slot.gpu
        # deterministic GPU kernels, so a rerun of one episode reproduces it bit for bit (oracle search, the B=1
        # replay and eval; Task 20: with default kernels two identical B=1 kart runs split after 1.5 s)
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + " " + DETERMINISTIC).strip()
    else:  # CPU slot: no GPU, and JAX must not try to initialise CUDA
        env["CUDA_VISIBLE_DEVICES"], env["JAX_PLATFORMS"] = "", "cpu"
    env.update({k: str(v) for k, v in item.get("env", {}).items()})
    slot.log = open(POOL / "logs" / f"{item['id']}.{attempt}.log", "a")
    slot.log.write(f"# {time.strftime('%F %T')} slot {slot.name} gpu {slot.gpu} job {os.environ.get('SLURM_JOB_ID')}\n")
    slot.log.flush()
    item.setdefault("history", []).append({"start": time.time(), "slot": slot.name, "host": os.uname().nodename,
                                           "epoch": _epoch()})
    _write(path, item)
    slot.proc = subprocess.Popen(["bash", "-c", item["cmd"]], cwd=item.get("cwd") or None, env=env,
                                 stdout=slot.log, stderr=subprocess.STDOUT, start_new_session=True)
    slot.path, slot.item = path, item


def _finish(slot: Slot, rc: int | None, interrupted: bool) -> None:
    item, path = slot.item, slot.path
    item["history"][-1].update(end=time.time(), rc=rc)
    if interrupted:
        item["interrupts"] = item.get("interrupts", 0) + 1
        dst = POOL / "pending" / path.name
    elif rc == 0:
        dst = POOL / "done" / path.name
    else:
        item["retries"] = item.get("retries", 0) + 1
        dst = POOL / ("pending" if item["retries"] <= int(item.get("max_retries", 3)) else "failed") / path.name
    _write(path, item)
    os.replace(path, dst)
    slot.log.write(f"# {time.strftime('%F %T')} rc {rc} -> {dst.parent.name}\n")
    slot.log.close()
    slot.proc = slot.path = slot.item = slot.log = None


def _stop(slot: Slot, grace_s: float) -> None:
    try:
        os.killpg(slot.proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        slot.proc.wait(grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(slot.proc.pid, signal.SIGKILL)
        slot.proc.wait()


def _recover() -> None:
    # a running item whose job is gone, or is an earlier run of this requeued job, was cut off; items of this
    # epoch belong to this job's other nodes, and items of another live pool job (ls_pool2) are left alone
    live = _live_jobs()
    me = os.environ.get("SLURM_JOB_ID", "local")
    for p in (POOL / "running").glob("*.json"):
        try:  # a file gone or unreadable must not kill rank 0 before its marker (the others would wait it out)
            item = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            print(f"{time.strftime('%F %T')} recover: skip {p.name} ({e})", flush=True)
            continue
        ep = (item.get("history") or [{}])[-1].get("epoch") or ""
        if ep == _epoch() or (ep.split(".")[0] in live and ep.split(".")[0] != me) or ep.startswith("thru:"):
            continue  # thru: routed to Gautschi/Colab by ~/languagespec-ops/thru/broker.py, which owns its return
        item["interrupts"] = item.get("interrupts", 0) + 1
        _write(p, item)
        os.replace(p, POOL / "pending" / p.name)


def serve(args) -> int:
    _init()
    # Task 28: only rank 0 recovers, and the other ranks claim only after its marker (or a timeout). A just-claimed
    # file still shows the old epoch until _start rewrites it, so a node recovering while its siblings claim moved
    # live items back to pending and they ran twice.
    marker = POOL / "logs" / f"recovered.{_epoch()}"
    if os.environ.get("SLURM_PROCID", "0") == "0":
        _recover()
        marker.touch()
    else:
        t0 = time.time()
        while not marker.exists() and time.time() - t0 < args.recover_wait_s:
            time.sleep(1.0)
    slots = [Slot(f"gpu{i}.{k}", g) for i, g in enumerate(_gpus(args.gpus)) for k in range(args.per_gpu)] + \
        [Slot(f"cpu{i}", None) for i in range(args.cpus)]
    print(f"{time.strftime('%F %T')} serve: slots {[(s.name, s.gpu) for s in slots]}", flush=True)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *a: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *a: stop.update(flag=True))
    idle_since = time.time()
    while not stop["flag"]:
        if (POOL / "stop").exists():  # operator stop: return the items, do not requeue
            stop["no_requeue"] = True
            break
        for s in slots:
            if s.proc is not None and (rc := s.proc.poll()) is not None:
                print(f"{time.strftime('%F %T')} {s.name}: {s.item['id']} rc {rc}", flush=True)
                _finish(s, rc, interrupted=False)
            if s.proc is None and (c := _claim(s.gpu is not None)) is not None:
                print(f"{time.strftime('%F %T')} {s.name}: start {c[1]['id']}", flush=True)
                _start(s, *c)
        busy = any(s.proc is not None for s in slots)
        if busy or any((POOL / "pending").glob("*.json")) or _others_active(60 * args.idle_exit_min):
            idle_since = time.time()
        elif time.time() - idle_since > 60 * args.idle_exit_min:
            print(f"{time.strftime('%F %T')} serve: idle, exiting", flush=True)
            return 0
        time.sleep(args.poll_s)
    print(f"{time.strftime('%F %T')} serve: stopping attempts ({'stop file' if stop.get('no_requeue') else 'SIGTERM'})",
          flush=True)
    for s in slots:
        if s.proc is not None:
            _stop(s, args.grace_s)
            _finish(s, s.proc.returncode, interrupted=True)
    if not stop.get("no_requeue") and os.environ.get("SLURM_JOB_NAME") != JOB_NAME2 and \
            any(any((POOL / q).glob("*.json")) for q in ("pending", "running")) and os.environ.get("SLURM_JOB_ID") and \
            os.environ.get("SLURM_PROCID", "0") == "0":
        r = subprocess.run(["scontrol", "requeue", os.environ["SLURM_JOB_ID"]], capture_output=True, text=True)
        print(f"{time.strftime('%F %T')} serve: requeue rc {r.returncode} {r.stderr.strip()}", flush=True)
    return 0


# ---- client side (mini PC, over ssh) ----

def _remote(py: str, host: str) -> str:
    # LS_POOL set on the client selects the remote queue (Gautschi: --host gautschi, LS_POOL=<gautschi pool>)
    pre = ["env", f"LS_POOL={os.environ['LS_POOL']}"] if os.environ.get("LS_POOL") else []
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, *pre, "python3", "-"], input=py, capture_output=True,
                       text=True, timeout=300)
    if r.returncode:
        raise SystemExit(r.stderr.strip()[-2000:])
    return r.stdout


def _client(fn: str, host: str, **kw) -> str:
    # runs this file's function fn on Scholar: the file is sent along, so the remote side needs no checkout
    src = Path(__file__).read_text()
    return _remote(src.replace('if __name__ == "__main__":', 'if False:') +
                   f"\nprint(json.dumps({fn}(**{kw!r})))\n", host)


def _job_state(name: str = JOB_NAME) -> str:
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", "manors"), "-n", name, "-h", "-o", "%i %T %M %N"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def _live_jobs() -> set[str]:
    # ids of our running or pending pool jobs (both names)
    try:
        r = subprocess.run(["squeue", "-u", os.environ.get("USER", "manors"), "-n", f"{JOB_NAME},{JOB_NAME2}", "-h",
                            "-o", "%i"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):  # no Slurm here (tests), or slurmctld too slow at a requeue
        return set()
    return set(r.stdout.split())


def r_submit(item: dict, start: bool = True) -> dict:
    _init()
    if _find(item["id"], ("pending", "running")):
        return {"error": f"{item['id']} is already queued or running"}
    name = f"{PRIO.get(item.get('priority', 'normal'), 5)}-{time.strftime('%Y%m%d%H%M%S')}-{item['id']}.json"
    _write(POOL / "pending" / name, item)
    return {"queued": name, "job": r_start() if start else _job_state()}


def r_start(sbatch_args: str = "", second: bool = False) -> str:
    _init()
    st = _job_state(JOB_NAME2 if second else JOB_NAME)
    if st:
        return st
    sb = POOL / "bin" / SBATCH
    extra = shlex.split(sbatch_args)
    if second:  # same script, other name, never requeued; the caller passes the walltime (-t) and node count
        extra = ["-J", JOB_NAME2, "--no-requeue"] + extra
    r = subprocess.run(["sbatch", "--parsable", *extra, str(sb)], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def r_status(logs: str | None = None) -> dict:
    _init()
    if logs:
        ps = sorted((POOL / "logs").glob(f"{logs}.*.log"), key=lambda p: p.stat().st_mtime)
        return {"log": ps[-1].read_text()[-4000:] if ps else ""}
    out = {s: len(list((POOL / s).glob("*.json"))) for s in ("pending", "running", "done", "failed")}
    out["running_items"] = [json.loads(p.read_text())["id"] for p in (POOL / "running").glob("*.json")]
    out["job"] = _job_state()
    return out


def r_where(ids: list[str]) -> dict:
    return {i: (f[0] if (f := _find(i)) else "missing") for i in ids}


def r_cancel(item_id: str) -> dict:
    f = _find(item_id, ("pending",))
    if not f:
        return {"error": "not pending (running items finish or fail on their own)"}
    os.replace(f[1], POOL / "failed" / f[1].name)
    return {"cancelled": item_id}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="scholar")
    sub = ap.add_subparsers(dest="op", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--gpus", default="auto")
    s.add_argument("--cpus", type=int, default=0)
    s.add_argument("--per-gpu", type=int, default=1, help="GPU items run at once on each GPU (they time-share it)")
    s.add_argument("--idle-exit-min", type=float, default=20.0)
    s.add_argument("--poll-s", type=float, default=5.0)
    s.add_argument("--grace-s", type=float, default=60.0)
    s.add_argument("--recover-wait-s", type=float, default=300.0, help="ranks > 0 wait this long for rank 0's recovery")
    s = sub.add_parser("submit")
    s.add_argument("--id", required=True)
    s.add_argument("--cwd", default="")
    s.add_argument("--gpu", action="store_true")
    s.add_argument("--priority", choices=sorted(PRIO), default="normal")
    s.add_argument("--max-retries", type=int, default=3)
    s.add_argument("--env", action="append", default=[])
    s.add_argument("--no-start", action="store_true", help="queue only; do not submit the pool job")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("status")
    s.add_argument("--logs", default=None)
    s = sub.add_parser("wait")
    s.add_argument("ids", nargs="+")
    s.add_argument("--poll-s", type=float, default=60.0)
    s = sub.add_parser("start")
    s.add_argument("--sbatch-args", default="", help='e.g. "-N 3" or "-p gpu -w scholar-h002 --gres=gpu:8 -c 64"')
    s.add_argument("--second", action="store_true", help="submit ls_pool2_languagespec (no requeue) next to the first")
    s = sub.add_parser("cancel")
    s.add_argument("id")
    a = ap.parse_args()
    if a.op == "serve":
        return serve(a)
    if a.op == "submit":
        cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
        item = {"id": a.id, "cmd": " ".join(shlex.quote(c) for c in cmd) if len(cmd) > 1 else cmd[0],
                "cwd": a.cwd, "env": dict(e.split("=", 1) for e in a.env), "gpu": a.gpu,
                "max_retries": a.max_retries, "priority": a.priority, "retries": 0, "interrupts": 0,
                "submitted": time.time()}
        print(_client("r_submit", a.host, item=item, start=not a.no_start))
    elif a.op == "status":
        print(json.dumps(json.loads(_client("r_status", a.host, logs=a.logs)), indent=1))
    elif a.op == "start":
        print(_client("r_start", a.host, sbatch_args=a.sbatch_args, second=a.second))
    elif a.op == "cancel":
        print(_client("r_cancel", a.host, item_id=a.id))
    elif a.op == "wait":
        while True:
            w = json.loads(_client("r_where", a.host, ids=a.ids))
            print(time.strftime("%T"), w, flush=True)
            if all(v in ("done", "failed", "missing") for v in w.values()):
                return 0 if all(v == "done" for v in w.values()) else 1
            time.sleep(a.poll_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
