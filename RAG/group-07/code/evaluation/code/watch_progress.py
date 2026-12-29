"""Read-only live progress display for an evaluator already running in another pane."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time


def duration(seconds):
    if seconds is None:
        return "--"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    def __init__(self, output):
        self.output = output
        self.offset = 0
        self.rows = {}
        self.selected = json.loads((output / "selected_ids.json").read_text())
        self.warn = ""

    def update(self):
        path = self.output / "results.jsonl"
        if not path.exists():
            return
        if path.stat().st_size < self.offset:
            self.offset, self.rows = 0, {}
        with path.open("rb") as handle:
            handle.seek(self.offset)
            while True:
                line = handle.readline()
                if not line or not line.endswith(b"\n"):
                    break  # A writer may still be appending this line; retry next refresh.
                self.offset = handle.tell()
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self.rows[row["question_id"]] = row
                except (ValueError, KeyError):
                    self.warn = "发现无法解析的结果行，请检查原始日志。"

    def current_stage(self):
        sid = next((sid for sid in self.selected if sid not in self.rows), None)
        if sid is None:
            return "全部题目已记录，等待最终导出。"
        token = hashlib.sha256(sid.encode()).hexdigest()
        path = self.output / "traces" / f"{token}.attempt1.jsonl"
        if not path.exists():
            return f"{sid} | 等待开始或加载模型"
        with path.open("rb") as handle:
            size = path.stat().st_size
            handle.seek(max(0, size - 65536))
            lines = handle.read().splitlines()
        stages = {"initial_answer": "读取初始回答", "critique_request": "LLaMA 批判中",
                  "critique": "批判已返回", "revision_request": "等待 Qwen 修正",
                  "revision": "修正已返回", "model_call_timing": "模型调用已返回",
                  "error": "记录异常", "interrupted": "已中断"}
        for line in reversed(lines):
            try:
                event = json.loads(line)
                stage = stages.get(event.get("stage"), event.get("stage", "处理中"))
                age = max(0, int(time.time() - path.stat().st_mtime))
                return f"{sid} | {stage} | 距轨迹更新 {age}s"
            except (ValueError, TypeError):
                continue
        return f"{sid} | 处理中"

    def render(self):
        self.update()
        rows = list(self.rows.values())
        done, planned = len(rows), len(self.selected)
        errors = sum(row["status"] != "success" for row in rows)
        correct = sum(bool(row["correct"]) for row in rows)
        runtimes = sorted(self.output.glob("runtime_*.json"), key=lambda p: p.stat().st_mtime)
        runtime = json.loads(runtimes[-1].read_text()) if runtimes else {}
        now = time.time()
        started = datetime.fromisoformat(runtime["started_at"]).timestamp() if runtime else None
        elapsed = max(0, now - started) if started is not None else None
        active_elapsed = max(0, elapsed - runtime.get("setup_seconds_including_loading_and_warmup", 0)) if elapsed is not None else None
        if runtime.get("invocation_wall_seconds") is not None:
            elapsed = runtime["invocation_wall_seconds"]
            active_elapsed = max(0, elapsed - runtime.get("setup_seconds_including_loading_and_warmup", 0))
        per_item = active_elapsed / done if done and active_elapsed is not None else None
        eta = per_item * (planned - done) if per_item is not None else None
        width = max(12, min(50, shutil.get_terminal_size((100, 20)).columns - 26))
        filled = int(width * done / planned) if planned else 0
        bar = "#" * filled + "-" * (width - filled)
        calls = sum(row["timing"]["qwen_http_attempt_count"] for row in rows)
        revisions = sum(row["revision_count"] for row in rows)
        speed = f"{per_item:.2f} 秒/题" if per_item is not None else "--"
        state = runtime.get("status", "等待运行记录")
        if done == planned:
            state = "已完成" if state == "finished" else "全部题目已记录，等待导出"
        lines = ["2691 题评测实时进度（只读面板，每 2 秒刷新）",
                 f"[{bar}] {done}/{planned}  {done / planned * 100:.2f}%" if planned else "暂无题目",
                 f"成功 {done - errors} | 错误 {errors} | 未完成 {planned - done}",
                 f"本次已用 {duration(elapsed)} | 预计剩余 {duration(eta)} | {speed}",
                 f"已完成题目：正确 {correct} | 修正 {revisions} 次 | Qwen HTTP {calls} 次",
                 f"状态：{state}", f"当前：{self.current_stage()}",
                 "ETA 按本次实际墙钟速度估算，包含等待；前 20 题波动可能较大。",
                 "请求次数只统计已结束题目；进度在一题结束后更新。",
                 "上方为原始日志；Ctrl+B 然后 D 可离开 tmux，任务继续运行。"]
        if self.warn:
            lines.append(self.warn)
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    progress = Progress(args.output.resolve())
    interactive = sys.stdout.isatty() and not args.once
    try:
        if interactive:
            print("\033[?25l", end="", flush=True)
        while True:
            content = progress.render()
            print(("\033[2J\033[H" if interactive else "") + content, flush=True)
            if args.once:
                return
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        if interactive:
            print("\033[?25h", end="", flush=True)


if __name__ == "__main__":
    main()
