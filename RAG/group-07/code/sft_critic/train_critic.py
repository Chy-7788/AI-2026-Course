"""New QLoRA adapter; only the critic response contributes to training loss."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from criticlab.data import read_rows, sha256, write_json
from criticlab.audit import exclusion_reason


def encode_example(tokenizer, row, max_length):
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError(f"Chat template response boundary mismatch: {row['id']}")
    if len(full) > max_length:
        raise ValueError(f"{row['id']} has {len(full)} tokens; increase max-length; evidence is never truncated")
    return {"input_ids": full, "attention_mask": [1] * len(full),
            "labels": [-100] * len(prefix) + full[len(prefix):]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--data", type=Path, default=Path("supervision"))
    parser.add_argument("--output", type=Path, default=Path("adapter"))
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--balance-classes", action="store_true", help="Optional inverse-frequency loss weighting")
    args = parser.parse_args()
    if args.epochs <= 0 or args.gradient_accumulation < 1:
        raise ValueError("Invalid training parameters")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError("Fresh training needs an empty output directory")
    train_rows = list(read_rows(args.data / "train.jsonl"))
    val_rows = list(read_rows(args.data / "val.jsonl"))
    review_path = Path(__file__).with_name("supervision_review.json")
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    rejected = {}
    def audit(rows):
        kept = []
        for row in rows:
            reason = exclusion_reason(row, reviews)
            if reason:
                rejected[row["id"]] = {"split": row["split"], "reason": reason}
            else:
                kept.append(row)
        return kept
    train_rows, val_rows = audit(train_rows), audit(val_rows)
    train_record_ids, val_record_ids = ({r["id"] for r in rows} for rows in (train_rows, val_rows))
    train_ids, val_ids = ({r.get("source_id", r["id"]) for r in rows} for rows in (train_rows, val_rows))
    if train_ids & val_ids or len(train_record_ids) != len(train_rows) or len(val_record_ids) != len(val_rows):
        raise ValueError("Duplicate IDs or training/validation leakage")
    source_identity = json.loads((args.data / "identity.json").read_text())
    if not train_ids <= set(source_identity["ids"]["train"]) or not val_ids <= set(source_identity["ids"]["val"]):
        raise ValueError("Training records do not belong to the selected original splits")
    counts = Counter(r["label"] for r in train_rows)
    if set(counts) != {"Good", "Bad"}:
        raise ValueError("Training requires both Good and Bad examples")
    for split, rows in (("train", train_rows), ("val", val_rows)):
        for row in rows:
            assessment = row["assessment"]
            good = all(assessment[k] for k in ("answer_correct", "rationale_correct", "evidence_consistent"))
            if row["split"] != split or (row["label"] == "Good") != good:
                raise ValueError(f"Invalid joint answer/rationale target: {row['id']}")
            target = row["messages"][-1]["content"]
            if (good and target != "[Good]") or (not good and not target.startswith("[Bad] ")):
                raise ValueError("Target verdict does not match assessment")

    import torch
    import torch.nn.functional as functional
    from transformers import AutoConfig, AutoTokenizer, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from criticlab.models import load_llama
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one CUDA GPU using CUDA_VISIBLE_DEVICES")
    set_seed(args.seed)
    config = AutoConfig.from_pretrained(args.base_model)
    if (config.model_type, config.hidden_size, config.num_hidden_layers, config.vocab_size) != ("llama", 4096, 32, 128256):
        raise ValueError("The base must have the Llama-3.1-8B architecture")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    encoded = {}
    stats = {}
    for split, rows in (("train", train_rows), ("val", val_rows)):
        encoded[split] = [encode_example(tokenizer, row, args.max_length) for row in rows]
        stats[split] = {"rows": len(rows), "classes": dict(Counter(r["label"] for r in rows)),
                        "max_tokens": max(len(x["input_ids"]) for x in encoded[split])}
        for item, row in zip(encoded[split], rows):
            item["sample_weight"] = len(train_rows) / (2 * counts[row["label"]]) if split == "train" and args.balance_classes else 1.0
    identity = {"base_model": args.base_model, "train_sha256": sha256(args.data / "train.jsonl"),
                "val_sha256": sha256(args.data / "val.jsonl"), "epochs": args.epochs,
                "gradient_accumulation": args.gradient_accumulation, "learning_rate": args.learning_rate,
                "rank": args.lora_rank, "seed": args.seed, "max_length": args.max_length, "max_steps": args.max_steps,
                "manual_review_sha256": sha256(review_path) if review_path.exists() else None,
                "balance_classes": args.balance_classes,
                "used_source_ids": {"train": sorted(train_ids), "val": sorted(val_ids)}}
    if args.resume:
        if args.resume.resolve().parent != args.output.resolve():
            raise ValueError("Resume checkpoint must belong to this fresh run")
        if json.loads((args.output / "identity.json").read_text()) != identity:
            raise ValueError("Cannot resume with different data or hyperparameters")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "identity.json", identity)
    write_json(args.output / "data_stats.json", stats)
    write_json(args.output / "supervision_audit.json", rejected)
    model, _ = load_llama(args.base_model)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank,
        lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch):
        if len(batch) != 1:
            raise ValueError("The response-position loss requires per-device batch size 1")
        item = batch[0]
        return {key: torch.tensor([value], dtype=torch.float32 if key == "sample_weight" else torch.long)
                for key, value in item.items()}

    class ResponseTrainer(Trainer):
        def __init__(self, *positional, **kwargs):
            super().__init__(*positional, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            weights = inputs.pop("sample_weight")
            # Hidden state at position p predicts label at p+1. Compute the large
            # vocabulary projection only where the RESPONSE has a supervised label.
            positions = torch.where(labels[0, 1:] != -100)[0]
            outputs = model(**inputs, logits_to_keep=positions, use_cache=False)
            targets = labels[0, positions + 1]
            loss = functional.cross_entropy(outputs.logits[0].float(), targets)
            loss = loss * weights.to(loss.device).mean()
            return (loss, outputs) if return_outputs else loss

    trainer = ResponseTrainer(model=model, train_dataset=encoded["train"], eval_dataset=encoded["val"],
        data_collator=collate, args=TrainingArguments(output_dir=str(args.output),
            num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation, learning_rate=args.learning_rate,
            warmup_ratio=0.03, lr_scheduler_type="cosine", optim="paged_adamw_8bit",
            bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            max_grad_norm=0.3, logging_steps=5, save_steps=100, save_total_limit=2,
            eval_strategy="no", report_to="none", remove_unused_columns=False,
            prediction_loss_only=True, label_names=["labels"], seed=args.seed, data_seed=args.seed))
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    metrics = trainer.evaluate()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)
    trainer.save_state()
    if trainer.state.global_step < 1:
        raise RuntimeError("No training steps were completed")
    write_json(args.output / "training_complete.json", {"status": "completed", **identity,
        "steps": trainer.state.global_step, "data_stats": stats, "train_metrics": result.metrics,
        "source_ids": {"train": sorted(train_ids), "val": sorted(val_ids)},
        "excluded_supervision": rejected,
        "validation_loss": metrics, "optimizer": "paged_adamw_8bit", "quantization": "NF4 double quantization",
        "response_only_loss": True, "class_balance": args.balance_classes, "initialized_from_previous_adapter": False,
        "resume_checkpoint": str(args.resume) if args.resume else None,
        "versions": {name: __import__(name).__version__ for name in ("torch", "transformers", "peft")}})


if __name__ == "__main__":
    main()
