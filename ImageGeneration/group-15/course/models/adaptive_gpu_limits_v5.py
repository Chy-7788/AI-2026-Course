"""Adaptive GPU0 use under the user's increased-memory authorization.

No GPU1, process termination, driver/system change, or CPU fallback. Unknown
compute-process ownership is treated as sharing. Boundary checks cannot reserve
NVML memory atomically against other jobs; every work boundary rechecks headroom.
"""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
import random
import subprocess
import time

import numpy as np
import torch

MIB = 1024 * 1024
MAX_FRACTION = 0.5
SHARED_FRACTION = 0.125
HEADROOM_MIB = 8192
SHARED_STARTUP_MIB = 5632
IDLE_MIN_STARTUP_MIB = 24576
POLL_SECONDS = 5
MAX_ATTEMPTS = 360
AUTHORIZATION_RECORDED_UTC = "2026-10-25T12:08:53Z"
_STATES = {}


def append(dest,filename,data):
    with (Path(dest)/filename).open("a",encoding="utf8") as stream:
        stream.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def parent_pid(pid):
    """Read Linux ppid without trusting UID/name as ownership evidence."""
    text = Path(f"/proc/{int(pid)}/stat").read_text()
    return int(text[text.rfind(")")+2:].split()[1])


def own_process(pid,current_pid=None,parent_lookup=parent_pid):
    """Return True only for this process or a proven current descendant."""
    current_pid = os.getpid() if current_pid is None else int(current_pid)
    pid = int(pid)
    seen = set()
    for _ in range(128):
        if pid == current_pid:
            return True
        if pid <= 1 or pid in seen:
            return False
        seen.add(pid)
        try:
            pid = int(parent_lookup(pid))
        except (OSError,ValueError,IndexError,TypeError):
            return False
    return False


def classify_processes(text,gpu_uuid,current_pid=None,parent_lookup=parent_pid):
    others,excluded,unknown = [],[],[]
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [v.strip() for v in line.split(",")]
        if len(fields)!=2:
            unknown.append(line.strip())
            continue
        raw_pid,uuid = fields
        if uuid != gpu_uuid:
            # A valid different UUID belongs to another GPU; never use it.
            if uuid.startswith("GPU-"):
                continue
            unknown.append(line.strip())
            continue
        try:
            pid = int(raw_pid)
            if pid <= 0:
                raise ValueError("invalid pid")
        except ValueError:
            unknown.append(line.strip())
            continue
        if own_process(pid,current_pid,parent_lookup):
            excluded.append(pid)
        else:
            # Unreadable /proc ancestry is deliberately included as another job.
            others.append(pid)
    return dict(other_compute_pids=sorted(set(others)),
        excluded_own_compute_pids=sorted(set(excluded)),
        unknown_compute_rows=unknown,unknown_compute_ownership=bool(unknown))


def query(command):
    return subprocess.check_output(command,text=True,timeout=10).strip()


def snapshot():
    record = dict(checked_utc=now(),physical_gpu=0,free_mib=None,total_mib=None,
        gpu_uuid=None,other_compute_pids=[],excluded_own_compute_pids=[],
        unknown_compute_rows=[],unknown_compute_ownership=False,query_errors=[])
    try:
        fields = [v.strip() for v in query(["nvidia-smi","-i","0",
            "--query-gpu=memory.free,memory.total,uuid,index",
            "--format=csv,noheader,nounits"]).split(",")]
        if len(fields)!=4 or int(fields[3])!=0:
            raise ValueError("GPU0 query returned unexpected schema/device")
        free,total = int(fields[0]),int(fields[1])
        if not 0<=free<=total or total<=0 or not fields[2].startswith("GPU-"):
            raise ValueError("GPU0 memory/UUID query invalid")
        record.update(free_mib=free,total_mib=total,gpu_uuid=fields[2])
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        record["query_errors"].append("gpu: "+str(exc))
        record["unknown_compute_ownership"]=True
    if record["gpu_uuid"] is not None:
        try:
            text = query(["nvidia-smi","--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits"])
            record.update(classify_processes(text,record["gpu_uuid"]))
        except (OSError,subprocess.SubprocessError,ValueError) as exc:
            record["query_errors"].append("compute: "+str(exc))
            record["unknown_compute_ownership"]=True
    record["mode"] = mode_for(record)
    return record


def mode_for(record):
    return "shared" if record.get("other_compute_pids") or record.get("unknown_compute_ownership") else "idle"


def startup_requirement(record):
    if mode_for(record)=="shared":
        return SHARED_STARTUP_MIB
    if record.get("total_mib") is None:
        return None
    return max(IDLE_MIN_STARTUP_MIB,math.ceil(MAX_FRACTION*record["total_mib"]+HEADROOM_MIB))


def cap_decision(record,allocated_mib,reserved_mib):
    """Conservative allocator budget at a boundary, retaining live tensors.

    Existing live allocations are never deleted. In shared mode, use 12.5%
    when they fit. A larger already-live model may retain up to the authorized
    50%, bounded by currently available memory above the 8GiB headroom.
    """
    total,free = record.get("total_mib"),record.get("free_mib")
    if total is None or free is None or free<HEADROOM_MIB:
        return dict(ready=False,reason="insufficient_or_unknown_free_headroom")
    if not 0<=allocated_mib<=reserved_mib:
        raise ValueError("Invalid own allocator accounting")
    mode = mode_for(record)
    live_exceeds_small = allocated_mib>SHARED_FRACTION*total
    desired = MAX_FRACTION if mode=="idle" or live_exceeds_small else SHARED_FRACTION
    budget_mib = min(desired*total,free+reserved_mib-HEADROOM_MIB)
    if budget_mib<=0 or budget_mib+1e-6<allocated_mib:
        return dict(ready=False,reason="available_allocator_budget_below_live_state")
    return dict(ready=True,mode=mode,fraction=min(MAX_FRACTION,budget_mib/total),
        allocator_budget_mib=budget_mib,allocated_mib=allocated_mib,reserved_mib=reserved_mib,
        retained_larger_live_model=bool(mode=="shared" and live_exceeds_small),
        reason="retain_existing_live_state_and_throttle" if mode=="shared" and live_exceeds_small
            else "shared_small_cap" if mode=="shared" else "idle_authorized_cap")


def _state(dest):
    key = str(Path(dest).resolve())
    if key not in _STATES:
        raise RuntimeError("Call initialize(dest) before a Duty work segment")
    return _STATES[key]


def initialize(dest):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0":
        raise RuntimeError("Adaptive policy requires CUDA_VISIBLE_DEVICES=0; GPU1 is forbidden")
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    random.seed(20261023);np.random.seed(20261023);torch.manual_seed(20261023)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required, no CPU fallback")
    stable=0;previous_mode=None
    for attempt in range(MAX_ATTEMPTS):
        observed=snapshot();mode=mode_for(observed);required=startup_requirement(observed)
        sufficient=required is not None and observed["free_mib"] is not None and observed["free_mib"]>=required
        stable=stable+1 if sufficient and mode==previous_mode else 1 if sufficient else 0
        previous_mode=mode
        append(dest,"resource_gate.jsonl",dict(boundary="initialize",attempt=attempt,
            required_free_mib=required,stable_checks=stable,**observed))
        if stable>=3:
            break
        time.sleep(POLL_SECONDS)
    else:
        raise RuntimeError("GPU0 adaptive startup resource gate expired")
    fraction=MAX_FRACTION if mode=="idle" else SHARED_FRACTION
    torch.cuda.set_per_process_memory_fraction(fraction,0)
    policy=dict(version=5,physical_gpu=0,cpu_threads=4,
        initialized_utc=now(),authorization_recorded_utc=AUTHORIZATION_RECORDED_UTC,
        authorization_text="你可以通过占用更大显存来提升处理速度",
        authorization_timestamp_basis="Recorded when this policy was implemented; exact chat-event timestamp unavailable",
        previous_policy_reason="v4 honored prior low-intensity GPU0 sharing with 12.5% allocator cap, 9x sleep and cache release; increased-memory authorization now permits faster use while GPU0 is idle",
        max_memory_allocator_fraction=MAX_FRACTION,initial_memory_allocator_fraction=fraction,
        initial_mode=mode,idle_duty_sleep_multiplier=0,shared_duty_sleep_multiplier=9,
        idle_keep_allocator_cache=True,shared_release_own_allocator_cache=True,
        between_work_free_mib=HEADROOM_MIB,idle_startup_free_mib=startup_requirement(dict(observed,other_compute_pids=[],unknown_compute_ownership=False)),
        shared_startup_free_mib=SHARED_STARTUP_MIB,
        first_and_every_work_boundary_also_requires_free_mib=HEADROOM_MIB,
        required_stable_checks=3,unknown_process_ownership_means_shared=True,
        excludes_only_own_PID_and_proven_descendants=True,
        no_other_process_modified=True,no_GPU1=True,no_system_changes=True,
        precision_settings_unchanged_from_v4=True,seed_initialization_unchanged_from_v4=20261023,
        boundary_memory_is_observed_not_an_atomic_reservation=True,
        initial_snapshot=observed)
    with (dest/"shared_resource_policy.json").open("x",encoding="utf8") as stream:
        json.dump(policy,stream,ensure_ascii=False,indent=2,allow_nan=False)
    _STATES[str(dest.resolve())]=dict(fraction=fraction,policy=policy)
    return policy


def wait_headroom(dest,label,boundary):
    state=_state(dest);wait_started=time.perf_counter()
    for attempt in range(MAX_ATTEMPTS):
        observed=snapshot();released=False
        if mode_for(observed)=="shared" or observed.get("free_mib") is None or observed["free_mib"]<HEADROOM_MIB:
            torch.cuda.empty_cache();released=True
            observed=snapshot()
        allocated=torch.cuda.memory_allocated(0)/MIB
        reserved=torch.cuda.memory_reserved(0)/MIB
        decision=cap_decision(observed,allocated,reserved)
        append(dest,"resource_gate.jsonl",dict(stage=label,boundary=boundary,attempt=attempt,
            required_free_mib=HEADROOM_MIB,released_own_cache=released,
            cap_decision=decision,**observed))
        if decision["ready"]:
            if not math.isclose(state["fraction"],decision["fraction"],rel_tol=0,abs_tol=1e-9):
                torch.cuda.set_per_process_memory_fraction(decision["fraction"],0)
                state["fraction"]=decision["fraction"]
            return dict(snapshot=observed,cap_decision=decision,released_own_cache=released,
                waited_seconds=time.perf_counter()-wait_started)
        time.sleep(POLL_SECONDS)
    raise RuntimeError("GPU0 needs at least 8192 MiB free at "+boundary+" boundary for "+label)


def segmented_sleep(seconds):
    started=time.perf_counter()
    remaining=float(seconds)
    while remaining>0:
        time.sleep(min(POLL_SECONDS,remaining))
        remaining=seconds-(time.perf_counter()-started)
    return time.perf_counter()-started


class Duty:
    def __init__(self,dest):
        # Existing callers may construct Duty before initialize.
        self.dest=Path(dest)

    @contextmanager
    def work(self,label):
        before=wait_headroom(self.dest,label,"before")
        started=time.perf_counter();work_error=None
        try:
            yield
        except BaseException as exc:
            work_error=type(exc).__name__+": "+str(exc)
            raise
        finally:
            torch.cuda.synchronize()
            active=time.perf_counter()-started
            after=wait_headroom(self.dest,label,"after")
            shared=any(mode_for(item["snapshot"])=="shared" for item in (before,after))
            requested_sleep=9*active if shared else 0.0
            # If a different job arrived during work, after-boundary released
            # cached allocations before yielding. Idle boundaries keep caches.
            actual_sleep=segmented_sleep(requested_sleep) if requested_sleep>0 else 0.0
            append(self.dest,"resource_yields.jsonl",dict(label=label,
                mode="shared" if shared else "idle",work=active,active_seconds=active,
                sleep=requested_sleep,requested_sleep_seconds=requested_sleep,
                actual_sleep_seconds=actual_sleep,before=before,after=after,
                allocator_fraction=_state(self.dest)["fraction"],work_error=work_error,
                completed_utc=now()))
