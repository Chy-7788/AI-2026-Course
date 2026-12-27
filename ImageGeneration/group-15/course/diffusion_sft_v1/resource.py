"""GPU0-only resource guard for the new diffusion experiment.

Imports read-only observation helpers from the historical policy, never modifies it.
An allocator cap is not a reservation and excludes CUDA driver/external allocations.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import time
import torch
from course.models.adaptive_gpu_limits_v5 import snapshot, mode_for

MIB = 1024 ** 2
HEADROOM_MIB = 8192
SHARED_CAP_MIB = 8192


def _shared_sleep(seconds, log):
    """Keep the original duty budget unless two successful idle checks permit exit."""
    started = time.monotonic()
    until = started + seconds
    stable_idle = 0
    checks = 0
    reason = 'requested_budget_elapsed'
    while time.monotonic() < until:
        time.sleep(min(15, max(0, until-time.monotonic())))
        if time.monotonic() >= until:
            break
        try:
            seen = snapshot()  # Read-only GPU0 ownership/memory observation.
        except Exception as exc:
            seen = dict(query_errors=[type(exc).__name__+': '+str(exc)])
        checks += 1
        # Missing/failed queries never count as idle, even if mode_for defaults idle.
        idle = (isinstance(seen, dict) and seen.get('physical_gpu') == 0
            and seen.get('query_errors') == []
            and seen.get('unknown_compute_ownership') is False
            and seen.get('unknown_compute_rows') == []
            and seen.get('other_compute_pids') == []
            and isinstance(seen.get('gpu_uuid'), str) and seen['gpu_uuid'].startswith('GPU-')
            and type(seen.get('free_mib')) is int and type(seen.get('total_mib')) is int
            and HEADROOM_MIB <= seen['free_mib'] <= seen['total_mib']
            and mode_for(seen) == 'idle')
        stable_idle = stable_idle + 1 if idle else 0
        log(dict(event='shared_wait_check', check_index=checks, confirmed_idle=idle,
                 consecutive_idle=stable_idle, observation=seen))
        if stable_idle >= 2:
            reason = 'two_successful_idle_checks'
            break
    actual = time.monotonic()-started
    return dict(requested_sleep_seconds=seconds, actual_sleep_seconds=actual,
                ended_early=actual < seconds, reason=reason, checks=checks)


class ResourceGuard:
    def __init__(self, directory):
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
            raise RuntimeError('Set CUDA_VISIBLE_DEVICES=0; GPU1 is forbidden')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; no CPU fallback')
        torch.cuda.set_device(0)
        self.last = None
        self.check('initialize')
        policy = dict(version='diffusion_sft_v1', gpu=0,
            shared_allocator_cap_mib=SHARED_CAP_MIB,
            idle_allocator_cap_fraction=0.5, free_headroom_mib=HEADROOM_MIB,
            shared_sleep_multiplier=9, idle_sleep_multiplier=0,
            shared_wait_poll_seconds=15, shared_wait_idle_confirmations=2,
            shared_wait_unknown_queries_count_as_idle=False,
            authorization='User allowed low-intensity GPU0 sharing and more memory',
            measurement='NVML device free memory plus PyTorch allocated/reserved; non-atomic',
            startup=self.last)
        with (self.directory/'resource_policy.json').open('x') as handle:
            json.dump(policy, handle, indent=2)

    def log(self, record):
        with (self.directory/'resource_log.jsonl').open('a') as handle:
            handle.write(json.dumps(record, allow_nan=False)+'\n')

    def check(self, label, timeout=600):
        started = time.monotonic()
        while True:
            seen = snapshot()
            shared = mode_for(seen) == 'shared'
            if shared:
                torch.cuda.empty_cache()
                seen = snapshot()
            free, total = seen.get('free_mib'), seen.get('total_mib')
            allocated = torch.cuda.memory_allocated()/MIB
            reserved = torch.cuda.memory_reserved()/MIB
            cap = min(SHARED_CAP_MIB, total*0.5) if shared and total else total*0.5 if total else 0
            # Entire possible allocator expansion must fit, not merely current tensors.
            ready = free is not None and free >= HEADROOM_MIB + max(0, cap-reserved) and allocated <= cap
            self.last = dict(label=label, shared=shared, cap_mib=cap,
                allocated_mib=allocated, reserved_mib=reserved, ready=ready, snapshot=seen)
            self.log(self.last)
            if ready:
                torch.cuda.set_per_process_memory_fraction(cap/total, 0)
                return self.last
            if time.monotonic()-started > timeout:
                raise RuntimeError('GPU0 resource/headroom wait expired: '+json.dumps(self.last))
            time.sleep(5)

    @contextmanager
    def work(self, label, gpu_compute=True):
        before = self.check(label+':before')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        error = None
        try:
            yield
        except BaseException as exc:
            error = type(exc).__name__+': '+str(exc)
            raise
        finally:
            torch.cuda.synchronize()
            seconds = time.perf_counter()-started
            peak = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved())
            after = snapshot()
            shared = before['shared'] or mode_for(after) == 'shared'
            if shared:
                torch.cuda.empty_cache()
            # CPU text/VAE preparation and checkpoint loading are not GPU work.
            # Failures end the job immediately; no extra idle delay hides errors.
            sleep_seconds = 9*seconds if shared and gpu_compute and error is None else 0
            self.log(dict(label=label, active_seconds=seconds, sleep_seconds=sleep_seconds,
                          gpu_compute=gpu_compute, before=before, after=after, error=error, **peak))
            print(json.dumps(dict(event='resource_yield', label=label,
                active_seconds=seconds, sleep_seconds=sleep_seconds, error=error, **peak)), flush=True)
            waited = _shared_sleep(sleep_seconds, self.log)
            self.log(dict(event='shared_wait_finished', label=label, **waited))
            print(json.dumps(dict(event='resource_wait_finished', label=label, **waited)), flush=True)
