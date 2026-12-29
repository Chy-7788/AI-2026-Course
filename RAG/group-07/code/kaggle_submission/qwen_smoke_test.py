"""One official question, one initial request, then a disk-cache resume check."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from frozen_protocol import BASE_URL, INITIAL_SETTINGS, MODEL, ROOT
from qwen_generator_client import QwenCacheError, QwenGeneratorClient, QwenRequestError
from submission_validation import load_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-id", default="0", help="Exactly one official question; no batch option")
    args = parser.parse_args()
    print(json.dumps({"python": sys.executable, "openai_version": importlib.metadata.version("openai"),
                      "key_present": bool(os.getenv("SILICONFLOW_API_KEY")), "model": MODEL,
                      "base_url": BASE_URL, "single_question_only": True}, ensure_ascii=False), flush=True)
    _, mapping = load_inputs(ROOT / "rag/sample_submission.csv", ROOT / "rag/test.json")
    if args.question_id not in mapping:
        raise ValueError("Question ID is not in the verified official test set")
    row = mapping[args.question_id]
    example = {"question_id": row["question_id"], "question": row["question"], "ctxs": row["documents"]}
    client = QwenGeneratorClient()
    try:
        result = client.generate_initial(example)
    finally:
        client.close()
    resumed_client = QwenGeneratorClient()
    try:
        resumed = resumed_client.generate_initial(example)
    finally:
        resumed_client.close()
    if not resumed["cache_hit"] or resumed["text"] != result["text"] or resumed["timing"]["http_attempt_count"] != 0:
        raise RuntimeError("Disk-cache resume check failed")
    loaded_models = any(name == "torch" or name.startswith(("torch.", "transformers", "peft")) for name in sys.modules)
    if loaded_models:
        raise RuntimeError("Unexpected local model dependency")
    print(json.dumps({"question_id": args.question_id, "stage": "initial",
                      "live_request_verified_this_run": not result["cache_hit"],
                      "answer": result["answer"], "parse_method": result["parse_method"],
                      "finish_reason": result["finish_reason"], "usage": result["usage"],
                      "request_usage": result["request_usage"], "seconds": result["seconds"],
                      "timing": result["timing"], "decoding": INITIAL_SETTINGS,
                      "cache_resume_pass": True, "resume_request_usage": resumed["request_usage"],
                      "local_model_loaded": False, "critic_invoked": False,
                      "submission_generated": False, "factual_accuracy_not_evaluated": True}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except QwenRequestError as error:
        print(json.dumps({"status": "request_failed", "error": str(error), "timing": error.call_timing}), file=sys.stderr)
        sys.exit(1)
    except (QwenCacheError, OSError, ValueError) as error:
        print(json.dumps({"status": "setup_or_cache_error", "error_type": type(error).__name__}), file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("Interrupted; completed question caches are preserved.", file=sys.stderr)
        sys.exit(130)
