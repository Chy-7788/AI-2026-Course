"""Read-only localhost progress API. This service never reads API credentials."""
from collections import Counter
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import statistics
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
KERNEL = ctypes.WinDLL("kernel32", use_last_error=True)
KERNEL.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
KERNEL.OpenProcess.restype = wintypes.HANDLE
KERNEL.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
KERNEL.CloseHandle.argtypes = [wintypes.HANDLE]


def open_shared(path):
    # Only fixed metadata and append-only logs are read; never open the live checkpoint.
    return path.open("r", encoding="utf-8-sig", errors="replace")


def read_json(path):
    try:
        with open_shared(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def read_lines(path):
    if path is None:
        return []
    try:
        with open_shared(path) as handle:
            rows = []
            for line in handle:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
            return rows
    except OSError:
        return []


def process_alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    handle = KERNEL.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        return bool(KERNEL.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        KERNEL.CloseHandle(handle)


def timestamp(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def snapshot():
    now = datetime.now(timezone.utc)
    execution = read_json(ROOT / "full_run/execution.json")
    pilot = read_json(ROOT / "pilot_20/checkpoint.json")
    known = {str(row["submission_id"]): {"status": row["request_status"], "input": row.get("input_tokens"), "output": row.get("output_tokens"), "seconds": row.get("inference_time")} for row in pilot.get("records", [])}
    log_path = Path(execution["stdout_log"]) if execution.get("stdout_log") else None
    if log_path is not None and not log_path.resolve().is_relative_to((ROOT / "full_run").resolve()):
        log_path = None
    log = []
    for candidate in sorted((ROOT / "full_run").glob("stdout_*.log")):
        log.extend(read_lines(candidate))
    baseline = execution.get("baseline_success", pilot.get("success_count", 0))
    initial = next((row for row in read_lines(log_path) if "reused_completed_predictions" in row), None)
    if initial:
        baseline = initial["reused_completed_predictions"]
    started = timestamp(execution.get("started_at_utc"))
    timeline, seen = [], set()
    current = pilot.get("success_count", 0)
    chart_seen = {sid for sid, row in known.items() if row["status"] == "success"}
    if started:
        timeline.append({"time": started, "completed": baseline})
    recent = []
    for row in log:
        if "submission_id" not in row or "status" not in row:
            continue
        sid = str(row["submission_id"])
        known[sid] = {"status": row["status"], "input": row.get("input_tokens"), "output": row.get("output_tokens"), "seconds": row.get("inference_seconds")}
        at = timestamp(row.get("timestamp_utc"))
        if row["status"] == "success" and sid not in chart_seen:
            chart_seen.add(sid)
            current += 1
            if at:
                timeline.append({"time": at, "completed": current})
        recent.append({"id": sid, "status": row["status"], "seconds": row.get("inference_seconds"), "time": row.get("timestamp_utc")})
    successful = sum(row["status"] == "success" for row in known.values())
    failed_questions = sum(row["status"] != "success" for row in known.values())
    total = 12576
    events = [row for row in read_lines(ROOT / "rag_cache/request_events.jsonl") if row.get("stage") == "initial"]
    input_tokens = sum((row.get("usage") or {}).get("prompt_tokens", 0) for row in events)
    output_tokens = sum((row.get("usage") or {}).get("completion_tokens", 0) for row in events)
    failures = [row for row in events if row.get("status") == "failed_attempt"]
    retries = sum((row.get("status") == "failed_attempt" and row.get("attempt", 0) > 1) or (row.get("status") == "success" and row.get("timing", {}).get("http_attempt_count", 0) > 1) for row in events)
    elapsed = max(0, now.timestamp() - started) if started else 0
    new_success = max(0, successful - baseline)
    rate = new_success / elapsed * 60 if elapsed > 0 and new_success >= 5 else None
    fallback_rate = 20 / pilot.get("cumulative_wall_seconds", 281) * 60
    eta = max(0, total - successful) / (rate or fallback_rate) * 60
    pid = execution.get("launcher_pid")
    alive = process_alive(pid)
    final_paths = [ROOT / name for name in ("submission.csv", "submission_predictions.jsonl", "submission_validation.md")]
    final_ready = successful == total and all(path.is_file() for path in final_paths)
    status = "completed" if final_ready else "running" if alive else "stopped" if execution else "waiting"
    prices = read_json(ROOT / "siliconflow_pricing.json")
    cost = None
    if prices.get("verified"):
        cost = (input_tokens * prices["input_price_per_million"] + output_tokens * prices["output_price_per_million"]) / 1000000
    latencies = [row["seconds"] for row in known.values() if row["status"] == "success" and isinstance(row.get("seconds"), (int, float))]
    if len(timeline) > 100:
        stride = math.ceil(len(timeline) / 100)
        timeline = timeline[::stride] + timeline[-1:]
    if timeline:
        timeline.append({"time": now.timestamp(), "completed": successful})
    return {"read_at": now.isoformat(), "refresh_seconds": 30, "status": status, "worker_alive": alive,
            "worker_pid": pid, "total": total, "successful": successful, "processed": len(known),
            "remaining": total - successful, "failed_questions": failed_questions, "percent": successful / total * 100,
            "reused": baseline, "new_successful": new_success, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "failed_requests": len(failures), "retried_requests": retries,
            "unknown_usage_attempts": sum(row.get("usage") is None for row in failures),
            "questions_per_minute": rate, "eta_seconds": eta, "eta_basis": "observed" if rate else "pilot",
            "elapsed_seconds": elapsed, "average_question_seconds": statistics.mean(latencies) if latencies else None,
            "estimated_reported_cost_cny": cost, "price_verified_at": prices.get("verified_at"),
            "concurrency": execution.get("concurrency", 4), "batch_size": execution.get("batch_size", 50),
            "rpm": execution.get("rpm", 30), "tpm": execution.get("tpm", 45000),
            "model": "Qwen2.5-7B-Instruct", "timeline": timeline, "recent": list(reversed(recent[-7:])),
            "final_ready": final_ready}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {f"{HOST}:{PORT}", f"localhost:{PORT}"}:
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path == "/api/progress":
            try:
                body = json.dumps(snapshot(), ensure_ascii=False).encode("utf-8")
            except Exception:
                body = json.dumps({"error": "Progress snapshot temporarily unavailable"}).encode()
                self.send_response(503)
            else:
                self.send_response(200)
            content_type = "application/json; charset=utf-8"
        elif path in {"/", "/index.html"}:
            body = (ROOT / "prediction_dashboard.html").read_bytes()
            self.send_response(200)
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"Read-only progress dashboard: http://{HOST}:{PORT}/", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
