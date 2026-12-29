import os
import json
import random
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class ContextDoc:
    """单篇检索文档接口 (保持 1~10 顺序以对齐 rationale 中的 Document 1~10)"""
    rank: int
    doc_id: str
    title: str
    text: str
    score: float
    has_answer: bool


@dataclass
class WikiQAExample:
    """2WikiMultiHopQA 统一数据接口"""
    sample_id: Any
    question: str
    ctxs: List[ContextDoc]
    doc_ids: List[str]
    answers: List[str]
    rationale: Optional[str] = None
    split: str = "train"


def parse_raw_item(item: Dict[str, Any], default_id: Any, split: str, top_k: int = 10) -> WikiQAExample:
    sample_id = item.get("id", default_id)
    raw_ctxs = item.get("ctxs", [])[:top_k]

    ctxs = []
    doc_ids = []
    for idx, c in enumerate(raw_ctxs, start=1):
        doc_id = str(c.get("id", f"unknown_{idx}"))
        doc_ids.append(doc_id)
        ctxs.append(
            ContextDoc(
                rank=idx,
                doc_id=doc_id,
                title=c.get("title", ""),
                text=c.get("text", ""),
                score=float(c.get("score", 0.0)),
                has_answer=bool(c.get("has_answer", False))
            )
        )

    return WikiQAExample(
        sample_id=sample_id,
        question=item["question"],
        ctxs=ctxs,
        doc_ids=doc_ids,
        answers=item.get("answers", []) or [],
        rationale=item.get("rationale", None),
        split=split
    )


def load_existing_sample_ids(jsonl_path: str) -> set:
    """加载已保存的 sample_id 集合，并自动清理因意外中断产生的末尾残缺行"""
    completed_ids = set()
    if not os.path.exists(jsonl_path):
        return completed_ids

    valid_lines = []
    need_rewrite = False
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                sid = obj.get("sample_id", obj.get("id"))
                if sid is not None:
                    completed_ids.add(sid)
                    valid_lines.append(stripped)
            except json.JSONDecodeError:
                # 发现中断导致的半截坏行，标记清理
                need_rewrite = True

    if need_rewrite:
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for vl in valid_lines:
                f.write(vl + "\n")
            f.flush()
            os.fsync(f.fileno())

    return completed_ids


def save_items_incrementally(
    raw_list: List[Dict[str, Any]],
    indices: List[int],
    split_name: str,
    output_path: str,
    id_prefix: str = "train_"
):
    """逐条解析并立刻落盘保存，支持断点重跑"""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    completed_ids = load_existing_sample_ids(output_path)
    if completed_ids:
        print(f"[{split_name}] 检测到已有 {len(completed_ids)} 条记录，将从断点处继续写入...")

    new_count = 0
    with open(output_path, "a", encoding="utf-8") as f:
        for i in indices:
            raw_item = raw_list[i]
            default_id = f"{id_prefix}{i}" if id_prefix else i
            sample_id = raw_item.get("id", default_id)
            if sample_id in completed_ids:
                continue

            ex = parse_raw_item(raw_item, default_id=default_id, split=split_name)
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")
            f.flush()  # 每处理一条立即刷新缓冲区
            new_count += 1

        os.fsync(f.fileno())

    total_now = len(completed_ids) + new_count
    print(f"[Saved] {split_name}: 新增 {new_count} 条 | 当前总计 {total_now} 条 -> {output_path}")


def load_jsonl(jsonl_path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    samples = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_samples is not None and idx >= max_samples:
                break
            if line.strip():
                samples.append(json.loads(line))
    return samples


def build_api_splits(
    train_json_path: str = "./train.json",
    test_json_path: str = "./test.json",
    demos_json_path: str = "./demos.json",
    output_dir: str = "./processed_data",
    test_eval_size: int = 3000,  # 评测集改为 3,000 条
    train_size: int = 10000,     # 训练集改为 10,000 条
    val_size: int = 500,         # 验证集 500 条
    seed: int = 42
):
    """
    固定划分 3,000 条评测集、10,000 条训练集、500 条验证集。
    支持断点续传与逐条保存。
    """
    random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # 1. 整理 demos.json
    if os.path.exists(demos_json_path):
        with open(demos_json_path, "r", encoding="utf-8") as f:
            raw_demos = json.load(f)
        save_items_incrementally(
            raw_demos, list(range(len(raw_demos))),
            split_name="demo",
            output_path=os.path.join(output_dir, "demos.jsonl"),
            id_prefix="demo_"
        )

    # 2. 从 train.json 切分 3,000 评测集 + 10,000 训练集 + 500 验证集
    if os.path.exists(train_json_path):
        print(f"正在读取 {train_json_path} ...")
        with open(train_json_path, "r", encoding="utf-8") as f:
            raw_train = json.load(f)
        total_train = len(raw_train)
        print(f"原始训练集总条数: {total_train}")

        indices = list(range(total_train))
        random.shuffle(indices)

        # test_eval_idx 的前 3,000 条用于完整评测，前 100 条与 test_eval_mini 对齐。
        test_eval_idx = indices[:test_eval_size]
        train_idx = indices[test_eval_size : test_eval_size + train_size]
        val_idx = indices[test_eval_size + train_size : test_eval_size + train_size + val_size]

        split_record = {
            "seed": seed,
            "total_raw_train": total_train,
            "counts": {
                "test_eval_api": len(test_eval_idx),
                "train_api": len(train_idx),
                "val_api": len(val_idx)
            },
            "indices": {
                "test_eval_api": test_eval_idx,
                "train_api": train_idx,
                "val_api": val_idx
            }
        }
        split_meta_path = os.path.join(output_dir, "api_split_indices.json")
        with open(split_meta_path, "w", encoding="utf-8") as f:
            json.dump(split_record, f, indent=2)
            f.flush()
            os.fsync(f.fileno())

        # 逐条保存各数据集（若目標文件已存在且为了扩容，会自动跳过已存在的 ID 追加写入新样本）
        save_items_incrementally(
            raw_train, test_eval_idx,
            split_name="test_eval",
            output_path=os.path.join(output_dir, "test_eval_api.jsonl"),
            id_prefix="train_"
        )
        save_items_incrementally(
            raw_train, train_idx,
            split_name="train",
            output_path=os.path.join(output_dir, "train_api.jsonl"),
            id_prefix="train_"
        )
        save_items_incrementally(
            raw_train, val_idx,
            split_name="val",
            output_path=os.path.join(output_dir, "val_api.jsonl"),
            id_prefix="train_"
        )

        del raw_train

    # 3. 整理官方 test.json
    if os.path.exists(test_json_path):
        print(f"正在读取 {test_json_path} ...")
        with open(test_json_path, "r", encoding="utf-8") as f:
            raw_test = json.load(f)
        save_items_incrementally(
            raw_test, list(range(len(raw_test))),
            split_name="official_test",
            output_path=os.path.join(output_dir, "official_test.jsonl"),
            id_prefix=""
        )


if __name__ == "__main__":
    build_api_splits()