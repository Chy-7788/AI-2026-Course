from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from criticlab.data import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description="Fresh supervision, QLoRA training, real demo and held-out QA evaluation")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--source", default="source")
    parser.add_argument("--train-limit", type=int, default=512)
    parser.add_argument("--val-limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--eval-limit", type=int, default=20)
    parser.add_argument("--reuse-supervision", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    os.chdir(root)
    Path("run_logs").mkdir(exist_ok=True)

    def status(stage, **extra):
        value = {"stage": stage, "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), **extra}
        write_json("run_logs/status.json", value)
        print(json.dumps(value), flush=True)

    def run(stage, argv):
        with Path(f"run_logs/{stage}.log").open("a", encoding="utf-8") as handle:
            process = subprocess.Popen([sys.executable, "-u", *argv], stdout=handle, stderr=subprocess.STDOUT)
            status(stage, pid=process.pid, log=f"run_logs/{stage}.log")
            code = process.wait()
        if code:
            raise RuntimeError(f"{stage} exited {code}; inspect run_logs/{stage}.log")

    try:
        if not args.reuse_supervision:
            run("supervision", ["prepare_supervision.py", "--source", args.source, "--base-model", args.base_model,
                "--train-limit", str(args.train_limit), "--val-limit", str(args.val_limit), "--batch-size", str(args.batch_size)])
        manifest = json.loads(Path("supervision/manifest.json").read_text())
        for split in ("train", "val"):
            if manifest["splits"][split]["sha256"] != sha256(f"supervision/{split}.jsonl"):
                raise ValueError("Supervision manifest and data hashes disagree")
        if not Path("adapter/training_complete.json").exists():
            training_command = ["train_critic.py", "--base-model", args.base_model, "--epochs", str(args.epochs)]
            checkpoints = sorted((p for p in Path("adapter").glob("checkpoint-*")
                                  if (p / "trainer_state.json").exists()),
                                 key=lambda p: int(p.name.split("-")[-1]))
            if checkpoints:
                training_command += ["--resume", str(checkpoints[-1])]
            run("training", training_command)
        training = json.loads(Path("adapter/training_complete.json").read_text())
        for split in ("train", "val"):
            if training[f"{split}_sha256"] != sha256(f"supervision/{split}.jsonl"):
                raise ValueError("Trained adapter does not match current supervision")
        if not Path("results/demo.json").exists():
            run("demo", ["run_demo.py", "--source", args.source, "--base-model", args.base_model])
        if args.eval_limit:
            run("qa_evaluation", ["evaluate_qa.py", "--source", args.source, "--base-model", args.base_model,
                                 "--limit", str(args.eval_limit)])
        status("completed", training_steps=training["steps"], demo="results/demo.json",
               qa_evaluation="results/evaluation.json" if args.eval_limit else None)
    except BaseException as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
