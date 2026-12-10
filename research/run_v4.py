"""Resume audited NTN V4 work, preserving per-stage logs and content hashes."""

import argparse
from datetime import datetime, timedelta, timezone
import fcntl
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from research.v4.quota import read_quota

RESEARCH = Path("research/v4")
OUT = Path("results/ntn_v4")
STATE = RESEARCH/"EXECUTION_STATE.json"
QUEUE = RESEARCH/"TASK_QUEUE.json"
LEDGER = RESEARCH/"EXPERIMENT_LEDGER.jsonl"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def snapshot(path,data):
    with NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",delete=False) as writer:
        json.dump(data,writer,ensure_ascii=False,indent=2,allow_nan=False)
        writer.write("\n")
        writer.flush()
        os.fsync(writer.fileno())
        tmp=Path(writer.name)
    tmp.replace(path)


def update(state, record):
    state["tasks"][record["id"]]=record
    state["updated_utc"]=datetime.now(timezone.utc).isoformat()
    snapshot(STATE,state)
    queue = load(QUEUE)
    task = next(task for task in queue["tasks"] if task["id"] == record["id"])
    if task.get("state") != record["status"]:
        task["state"] = record["status"]
        snapshot(QUEUE, queue)
    with LEDGER.open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def pause_if_required(state):
    window=read_quota()
    state["quota"]=window if window is not None else "unavailable"
    if window is None or window["remaining_percent"]>=5:
        snapshot(STATE,state)
        return False
    now=datetime.now(timezone.utc)
    earliest=now+timedelta(hours=5)
    if window["resets_at_epoch"] is not None:
        earliest=max(earliest,datetime.fromtimestamp(window["resets_at_epoch"],tz=timezone.utc))
    state.update(status="PAUSED_QUOTA",pause_time_utc=now.isoformat(),
                 resume_not_before_utc=earliest.isoformat(),pause_reason="5 h quota remaining <5%")
    snapshot(STATE,state)
    return True


def collect(patterns):
    inventory={}
    for pattern in patterns:
        matched=sorted(p for p in Path(".").glob(pattern) if p.is_file())
        if not matched:
            raise FileNotFoundError(pattern)
        inventory.update({str(p):digest(p) for p in matched})
    return inventory


def task_signature(task, state, sources):
    upstream = {dep: state["tasks"][dep].get("outputs", {}) for dep in task["depends_on"]}
    definition = {key: value for key, value in task.items() if key != "state"}
    payload = json.dumps([sources, upstream, definition], sort_keys=True).encode()
    return sha256(payload).hexdigest()


def verify_completed(task, state):
    task_id = task["id"]
    record = state["tasks"].get(task_id, {})
    if record.get("status") != "COMPLETE":
        print(f"{task_id}: {record.get('status', 'PENDING')}", flush=True)
        return False
    if task_id == "freeze":
        commit = record.get("commit")
        if not commit or commit != state.get("frozen_protocol"):
            print("freeze: recorded commit does not match the frozen protocol", flush=True)
            return False
        checked = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if checked.returncode != 0:
            print(f"freeze: frozen commit {commit} is unavailable", flush=True)
            return False
    else:
        try:
            sources = collect(task["source"])
            if task_signature(task, state, sources) != record["input_sha256"]:
                print(f"{task_id}: inputs differ from the completed checkpoint", flush=True)
                return False
            expected = record["outputs"]
            actual = collect(task["outputs"])
        except (KeyError, OSError) as error:
            print(f"{task_id}: checkpoint artifact unavailable ({error})", flush=True)
            return False
        if actual != expected:
            paths = sorted(set(actual) | set(expected))
            changed = next(path for path in paths if actual.get(path) != expected.get(path))
            print(f"{task_id}: artifact does not match checkpoint ({changed})", flush=True)
            return False
    print(f"{task_id}: verified cached evidence", flush=True)
    return True


def invoke(argv, log):
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    with log.open("a",encoding="utf-8") as stream:
        stream.write(f"\n{datetime.now(timezone.utc).isoformat()} {argv!r}\n")
        stream.flush()
        return subprocess.run([sys.executable,"-B",*argv],env=env,stdout=stream,stderr=subprocess.STDOUT).returncode


def run(task,state):
    task_id=task["id"]
    if state["tasks"].get(task_id, {}).get("status") == "COMPLETE":
        return verify_completed(task, state)
    if not task.get("module"):
        print(f"{task_id}: no runnable stage is registered",flush=True)
        return False
    if not all(state["tasks"].get(dep,{}).get("status")=="COMPLETE" for dep in task["depends_on"]):
        print(f"{task_id}: pending prerequisite",flush=True)
        return False
    sources=collect(task["source"])
    signature = task_signature(task, state, sources)
    outputs = task["outputs"]
    state.update(phase=task_id,next_operation=f"run {task['module']}")
    log=OUT/"run_logs"/f"{task_id}.log"
    base={"id":task_id,"input_sha256":signature,"source_sha256":sources,"log":str(log)}
    update(state,{**base,"status":"RUNNING"})
    rc=invoke(["-m",task["module"],*task.get("args",[])],log)
    if rc==0 and task.get("audit_module"):
        rc=invoke(["-m",task["audit_module"],*task.get("audit_args",[])],log)
    if rc==0:
        try:
            artifacts=collect(outputs)
        except FileNotFoundError as error:
            rc=2
            with log.open("a",encoding="utf-8") as stream:
                stream.write(f"Missing artifact: {error}\n")
    else:
        artifacts={}
    result={**base,"status":"COMPLETE" if rc==0 else "FAILED","returncode":rc,"outputs":artifacts if rc==0 else {}}
    update(state,result)
    print(f"{task_id}: {result['status']}",flush=True)
    return rc==0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--resume", action="store_true")
    action.add_argument("--verify-only", action="store_true", help="check the completed checkpoint without executing stages")
    parser.add_argument("--task",action="append",default=[])
    args=parser.parse_args()
    for required in ("RESUME.md","DECISION_LOG.md","EXPERIMENT_LEDGER.jsonl"):
        if not (RESEARCH/required).is_file():
            raise FileNotFoundError(RESEARCH/required)
    tasks = load(QUEUE)["tasks"]
    unknown = set(args.task) - {task["id"] for task in tasks}
    if unknown:
        parser.error("unknown task: " + ", ".join(sorted(unknown)))
    if args.task:
        tasks = [task for task in tasks if task["id"] in args.task]
    state = load(STATE)
    if args.verify_only or state["status"] == "COMPLETED":
        valid = all([verify_completed(task, state) for task in tasks])
        if not valid:
            print("Restore the recorded artifacts for failed checks. No experiments were run.", flush=True)
        return int(not valid)
    (OUT/"run_logs").mkdir(exist_ok=True,parents=True)
    with (OUT/"run_logs/lock").open("w") as fh:
        try:
            fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another V4 runner owns the lock")
        state=load(STATE)
        if state["status"] == "COMPLETED":
            return int(not all([verify_completed(task, state) for task in tasks]))
        if state["status"]=="PAUSED_QUOTA" and datetime.now(timezone.utc)<datetime.fromisoformat(state["resume_not_before_utc"]):
            print("PAUSED_QUOTA: minimum wait has not elapsed")
            return 75
        was_paused=state["status"]=="PAUSED_QUOTA"
        if pause_if_required(state) or (was_paused and state["quota"]=="unavailable"):
            return 75
        state.update(status="RUNNING",code_commit=subprocess.check_output(
                     ["git","rev-parse","HEAD"],text=True).strip())
        failures=[]
        for task in tasks:
            if task["id"]=="freeze":
                continue
            if pause_if_required(state):
                return 75
            if not run(task,state):
                failures.append(task["id"])
            if pause_if_required(state):
                return 75
        ready = not failures and all(state["tasks"].get(task["id"], {}).get("status") == "COMPLETE"
                                     for task in load(QUEUE)["tasks"])
        state["status"]="COMPLETED" if ready else "RUNNING"
        state["pending_or_failed"]=failures
        snapshot(STATE,state)
        return int(bool(failures))


if __name__=="__main__":
    sys.exit(main())
