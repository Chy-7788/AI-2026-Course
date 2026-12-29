"""Qwen answer generation, trained LLaMA critique, and answer refinement on a held-out question."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from criticlab.data import exact_match, public_example, read_rows, sha256, split_response, write_json
from criticlab.loop import refine
from criticlab.models import LlamaCritic, QwenAPI


def markdown(result):
    lines = ["# 端到端回答修正 Demo", "", f"问题：{result['question']}", "", f"样本：{result['id']}", ""]
    for event in result["events"]:
        title = {"initial_answer": "初始回答", "critique": "LLaMA 批判", "revision": "Qwen 修正"}[event["stage"]]
        text = event.get("text", event.get("response", {}).get("text", ""))
        lines.extend([f"## {title}（{event['revision']}）", "", text, ""])
    lines.extend(["## 结果", "", f"最终答案：{result['final_answer']}", "",
                  f"修正次数：{result['revision_count']}；停止原因：{result['stop_reason']}；"
                  f"批判模型接受：{result['accepted']}", "",
                  f"流程结束后计算的答案 Exact Match：{result['evaluation']['final_exact_match']}", "",
                  "Exact Match 衡量答案匹配情况，批判接受状态单独记录。", ""])
    return "\n".join(lines)


def execute(sample, critic, answerer, *, initial_record=None, max_revisions=3, event_path=None):
    safe = public_example(sample)
    initial = initial_record["initial_response"]["raw_output"] if initial_record else None
    if initial_record:
        if initial_record["question"] != safe["question"] or list(map(str, initial_record["doc_ids"])) != [d["doc_id"] for d in safe["ctxs"]]:
            raise ValueError("Cached Qwen answer and documents do not match")
    handle = Path(event_path).open("x", encoding="utf-8") if event_path else None
    try:
        def save(event):
            if event["stage"] == "initial_answer" and initial_record:
                event["original_prompt"] = initial_record["prompt"]
                event["original_inference_log"] = initial_record["inference_log"]
            if handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            print(json.dumps({"stage": event["stage"], "revision": event["revision"],
                              "verdict": event.get("verdict")}), flush=True)
        result = refine(safe, answerer, critic, initial=initial, max_revisions=max_revisions, on_event=save)
    finally:
        if handle:
            handle.close()
    initial_answer = (initial_record["initial_response"]["pred_answer"] if initial_record else
                      split_response(result["events"][0]["response"]["text"])[1])
    # This is the first access to references in execution: both models and the
    # automatic-stop state machine have already finished.
    references = sample.get("answers", [])
    result["evaluation"] = {"answers": references,
        "initial_exact_match": exact_match(initial_answer, references) if references else None,
        "final_exact_match": exact_match(result["final_answer"], references) if references else None,
        "note": "Reference labels are used for scoring after the refinement loop when available."}
    result["execution"] = "real_models"
    result["training_steps"] = critic.training["steps"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("source"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--initial-log", type=Path)
    parser.add_argument("--sample-id", default="train_96128")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", type=Path, default=Path("adapter"))
    parser.add_argument("--output", type=Path, default=Path("results/demo.json"))
    parser.add_argument("--fresh-initial", action="store_true")
    parser.add_argument("--max-revisions", type=int, choices=range(4), default=3)
    args = parser.parse_args()
    data = args.data or args.source / "processed_data/test_eval_api.jsonl"
    initial_log = args.initial_log or args.source / "logs/qwen_initial_test_eval_3000.jsonl"
    event_path = args.output.with_suffix(".events.jsonl")
    if any(p.exists() for p in [args.output, event_path, args.output.with_suffix(".md")]):
        raise ValueError("Choose unused result paths; previous traces are preserved")
    sample = next((row for row in read_rows(data) if str(row.get("sample_id", row.get("id"))) == args.sample_id), None)
    if sample is None:
        raise ValueError("Requested sample was not found")
    initial = None if args.fresh_initial else next((r for r in read_rows(initial_log) if str(r["id"]) == args.sample_id), None)
    if not args.fresh_initial and initial is None:
        raise ValueError("No cached initial answer; select --fresh-initial")
    training = json.loads((args.adapter / "training_complete.json").read_text())
    if any(args.sample_id in training["source_ids"][name] for name in ("train", "val")):
        raise ValueError("Demo question overlaps supervised training/validation data")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    critic = LlamaCritic(args.base_model, args.adapter, require_trained=True)
    answerer = QwenAPI()
    result = execute(sample, critic, answerer, initial_record=initial,
                     max_revisions=args.max_revisions, event_path=event_path)
    result["provenance"] = {"data_sha256": sha256(data), "adapter": str(args.adapter),
                            "training_manifest_sha256": sha256(args.adapter / "training_complete.json")}
    write_json(args.output, result)
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("id", "final_answer", "revision_count", "stop_reason", "accepted", "evaluation")},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
