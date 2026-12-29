"""Reuse the frozen prompt builders and answer parser without importing model code."""
from __future__ import annotations

import __future__
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent.parent
FORMAL = ROOT / "261101/task3_person1_handoff_2691.zip"
PROCESSED = ROOT / "261101/2WikiMultiHopQA_Data_processed.zip"
PPO = ROOT / "261101/liuran-ppo-submission.zip"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
BASE_URL = "https://api.siliconflow.cn/v1"
INITIAL_SETTINGS = {"max_tokens": 384, "temperature": 0.0, "top_p": 1.0, "stream": False}
REVISION_SETTINGS = {"max_tokens": 512, "temperature": 0.0, "stream": False}


def _definitions(source, names, label):
    tree = ast.parse(source)
    nodes = []
    for node in tree.body:
        name = node.name if isinstance(node, ast.FunctionDef) else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            nodes.append(node)
    if len(nodes) != len(names):
        raise ValueError(f"Frozen protocol definitions missing: {label}")
    namespace = {"re": re, "__name__": "frozen_qa_protocol"}
    code = compile(ast.Module(body=nodes, type_ignores=[]), label, "exec", flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


@lru_cache(maxsize=1)
def protocol():
    with FORMAL.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != "39af0a369465b7e6ef97d58ca99e5ec08b7f6c547af080d90da76f5167af2409":
            raise ValueError("Formal handoff archive differs from the frozen source")
    with ZipFile(FORMAL, "r") as archive:
        metadata = json.loads(archive.read("task3_person1_handoff/metadata/experiment.json"))
        sources = {}
        for name in ("evaluate.py", "criticlab/prompts.py"):
            data = archive.read("task3_person1_handoff/code/" + name)
            if hashlib.sha256(data).hexdigest() != metadata["inference_code_sha256"][name]:
                raise ValueError(f"Frozen source mismatch: {name}")
            sources[name] = data.decode("utf-8")
    with ZipFile(PROCESSED, "r") as archive:
        initial = archive.read("siliconflow_initial_rag.py")
    if hashlib.sha256(initial).hexdigest() != "d57b57b9af0a01168d006c7a52e4c42d1542373e74316597964071fd1fabf988":
        raise ValueError("Initial-generation source differs from the frozen version")
    return SimpleNamespace(
        initial=_definitions(initial.decode("utf-8"), {"SYSTEM_PROMPT", "build_user_prompt"}, "initial_rag"),
        revision=_definitions(sources["criticlab/prompts.py"], {"ANSWER_SYSTEM", "evidence_text", "answer_messages"}, "revision_prompts"),
        parser=_definitions(sources["evaluate.py"], {"parse_answer"}, "formal_answer_parser"),
        metadata=metadata,
    )


def safe_example(example):
    if not isinstance(example.get("question_id"), str) or not example["question_id"]:
        raise ValueError("question_id must be a nonempty string")
    if not isinstance(example.get("question"), str) or not example["question"].strip():
        raise ValueError("Question is missing")
    docs = example.get("ctxs", [])
    if len(docs) != 10 or [doc["rank"] for doc in docs] != list(range(1, 11)):
        raise ValueError("Use exactly the fixed ten documents in their original rank order")
    selected = []
    for doc in docs:
        if not all(isinstance(doc.get(key), str) for key in ("doc_id", "title", "text")):
            raise ValueError("Document ID, title and text must be strings")
        selected.append({key: doc[key] for key in ("rank", "doc_id", "title", "text")})
    return {"question_id": example["question_id"], "question": example["question"], "ctxs": selected}


def initial_messages(example):
    clean = safe_example(example)
    frozen = protocol().initial
    return [{"role": "system", "content": frozen.SYSTEM_PROMPT},
            {"role": "user", "content": frozen.build_user_prompt(clean["question"], clean["ctxs"])}]


def revision_messages(example, previous_response, feedback):
    if not isinstance(previous_response, str) or not previous_response.strip():
        raise ValueError("Previous raw Qwen response is required")
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("Actual Critic feedback is required")
    return protocol().revision.answer_messages(safe_example(example), previous_response, feedback)


def parse_answer(text):
    return protocol().parser.parse_answer(text)


def critic_dependencies():
    metadata = protocol().metadata
    locations = {
        "sft": ("models/sft_critic/", "models/Llama-3.1-8B-Instruct/"),
        "ppo275": ("runs/5090-ppo-revision-v2-credit-001/checkpoint/checkpoint-275/", "models/critic_sft_merged/"),
    }
    output = {"critic_inference_enabled": False, "hub_revision_status": "No Hub commit is recorded; identify the exact version by the packaged file SHA256 contract.", "models": {}}
    with ZipFile(PPO, "r") as archive:
        members = set(archive.namelist())
        for system, (adapter_dir, base_dir) in locations.items():
            prefix = "liuran-ppo-submission/"
            config_data = archive.read(prefix + adapter_dir + "adapter_config.json")
            weights = archive.read(prefix + adapter_dir + "adapter_model.safetensors")
            expected = metadata["models"][system]
            if hashlib.sha256(config_data).hexdigest() != expected["adapter_config_sha256"] or hashlib.sha256(weights).hexdigest() != expected["adapter_weights_sha256"]:
                raise ValueError(f"Adapter fingerprint mismatch: {system}")
            config = json.loads(config_data)
            output["models"][system] = {
                "adapter_member": prefix + adapter_dir,
                "base_model_name_or_path": config["base_model_name_or_path"],
                "adapter_revision": config.get("revision"),
                "repository_recorded_in_handoff": expected["base_expected_repository"],
                "download_repository": expected["base_expected_repository"] if system == "sft" else None,
                "required_base_kind": expected["base_kind"],
                "base_explanation": "Original LLaMA-3.1-8B-Instruct base plus the SFT adapter in NF4." if system == "sft" else "Requires the original BF16 merged-SFT backbone before NF4 loading and the PPO adapter; a raw LLaMA download is not this backbone.",
                "precision": expected["precision"],
                "base_files_sha256": expected["base_files_sha256"],
                "base_weights_sha256": expected["base_weights_sha256"],
                "adapter_weights_sha256": expected["adapter_weights_sha256"],
                "adapter_config_sha256": expected["adapter_config_sha256"],
                "missing_packaged_base_weights": [name for name in expected["base_weights_sha256"] if prefix + base_dir + name not in members],
            }
    return output
