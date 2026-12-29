"""Process the original 6500/500 real samples; fresh full training, no invented QA."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    logs = Path("run_logs_full")
    logs.mkdir(exist_ok=True)

    def status(stage, **extra):
        value = {"stage": stage, "updated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), **extra}
        write_json(logs / "status.json", value)
        print(json.dumps(value), flush=True)

    def run(stage, arguments):
        with (logs / f"{stage}.log").open("a", encoding="utf-8") as handle:
            process = subprocess.Popen([sys.executable, "-u", *arguments], stdout=handle, stderr=subprocess.STDOUT)
            status(stage, pid=process.pid)
            if process.wait():
                raise RuntimeError(f"{stage} failed; inspect {logs / (stage + '.log')}")

    try:
        data = Path("supervision_full")
        manifest = data / "manifest.json"
        if not manifest.exists():
            run("supervision", ["prepare_supervision.py", "--source", "source", "--base-model", args.base_model,
                "--output", str(data), "--train-limit", "6500", "--val-limit", "500",
                "--seed-cache", "supervision", "--batch-size", str(args.batch_size), "--full-precision"])
        annotation = json.loads(manifest.read_text())
        for split, expected in (("train", 6500), ("val", 500)):
            s = annotation["splits"][split]
            if s["selected_rows"] != expected or s["sha256"] != sha256(data / f"{split}.jsonl"):
                raise ValueError("Full supervision must process the original fixed 6500/500 real examples")
        adapter = Path("adapter_full")
        if not (adapter / "training_complete.json").exists():
            command = ["train_critic.py", "--base-model", args.base_model, "--data", str(data),
                       "--output", str(adapter), "--epochs", "1"]
            checkpoints = sorted(adapter.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if checkpoints:
                command += ["--resume", str(checkpoints[-1])]
            run("training", command)
        training = json.loads((adapter / "training_complete.json").read_text())
        if training["train_sha256"] != sha256(data / "train.jsonl"):
            raise ValueError("Full adapter and supervision differ")
        if not Path("results_full/demo.json").exists():
            run("demo", ["run_demo.py", "--base-model", args.base_model, "--adapter", str(adapter),
                         "--output", "results_full/demo.json"])
        run("qa_evaluation", ["evaluate_qa.py", "--base-model", args.base_model, "--adapter", str(adapter),
                             "--output", "results_full/evaluation.json", "--limit", "20"])
        status("completed", training_steps=training["steps"], demo="results_full/demo.json")
    except BaseException as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
