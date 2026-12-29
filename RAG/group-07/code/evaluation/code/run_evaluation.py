"""Run the fixed packaged evaluation with external, hash-verified model weights."""
from __future__ import annotations

import json
import os
from pathlib import Path

import evaluate as ev

ROOT = Path(__file__).resolve().parents[1]


def model_metadata(args, rows):
    contract = json.loads((ROOT / "metadata/experiment.json").read_text())
    ids = json.loads((ROOT / "results/selected_ids_2691.json").read_text())
    if len(ids) != len(set(ids)) or len(ids) != 2691 or set(rows) != set(ids):
        raise ValueError("Use exactly the fixed 2691 packaged evaluation inputs")
    for name, wanted in contract["inference_code_sha256"].items():
        if ev.digest(Path(__file__).parent / name) != wanted:
            raise ValueError(f"Packaged evaluation code changed: {name}")
    if args.critic_project.resolve() != Path(__file__).parent.resolve():
        raise ValueError("Use the packaged critic loader and prompts")
    for path, key in ((args.data, "data"), (args.initial_log, "initial_cache")):
        if ev.digest(path) != contract["input_sha256"][key]:
            raise ValueError("Evaluation data/cache fingerprint differs from the packaged contract")
    if (args.max_revisions != 3 or args.full_precision or args.warmup_calls != 1 or args.max_tpm != 45000
            or args.answer_model != "Qwen/Qwen2.5-7B-Instruct" or args.api_base_url != "https://api.siliconflow.cn/v1"):
        raise ValueError("This entry point preserves the documented model, NF4, decoding and timing settings")
    if args.training_manifest is not None or args.retry_errors:
        raise ValueError("Use the packaged weight contract; no selective error replacement is supported")
    output = args.output.resolve()
    if any(output == ROOT / name or output.is_relative_to(ROOT / name) for name in ("results", "data", "metadata", "traces", "code")):
        raise ValueError("Use a new output directory outside packaged formal materials")
    if args.system == "baseline":
        return {"kind": "cached_initial_answer_baseline", "n_available": 2691}
    if args.base_model is None or args.adapter is None:
        raise ValueError("Specify external --base-model and --adapter; model weights are not bundled")
    key = "ppo275" if args.system == "ppo" else "sft"
    expected = contract["models"][key]
    base, adapter = args.base_model.resolve(), args.adapter.resolve()
    files = {}
    for name, wanted in {**expected["base_files_sha256"], **expected["base_weights_sha256"]}.items():
        path = base / name
        if not path.is_file() or ev.digest(path) != wanted:
            raise ValueError(f"Base fingerprint mismatch: {name}; check the required raw/merged-SFT base")
        files[name] = wanted
    for name, field in (("adapter_model.safetensors", "adapter_weights_sha256"), ("adapter_config.json", "adapter_config_sha256")):
        if not (adapter / name).is_file() or ev.digest(adapter / name) != expected[field]:
            raise ValueError(f"Adapter fingerprint mismatch: {name}")
    config = json.loads((base / "config.json").read_text())
    if tuple(config.get(k) for k in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size")) != ("llama", 4096, 32, 128256):
        raise ValueError("Unexpected LLaMA architecture")
    return {**expected, "base_directory": str(base), "adapter_directory": str(adapter),
        "precision": "nf4", "contract_sha256": ev.digest(ROOT / "metadata/experiment.json"),
        "entrypoint_sha256": ev.digest(__file__)}


def main():
    # Call Qwen directly from the execution server, independent of a desktop proxy.
    bypass = [os.environ.get("NO_PROXY", ""), os.environ.get("no_proxy", ""), "api.siliconflow.cn"]
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(v for v in bypass if v)
    ev.model_metadata = model_metadata
    return ev.main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; completed records remain available for resume.")
        raise SystemExit(130)
    except (ValueError, OSError, KeyError, ImportError) as error:
        print(f"Evaluation setup error: {error}")
        raise SystemExit(2)
