import os
import re
import time
import json
import string
import argparse
from collections import deque
from typing import List, Dict, Any, Optional, Tuple

import requests
import pandas as pd
from tqdm import tqdm

from data_processor_api import load_jsonl


# ==========================================
# 1. 滑动窗口 RPM & TPM 双重限流器
# ==========================================
class SiliconFlowRateLimiter:
    """
    针对 SiliconFlow Qwen/Qwen2.5-7B-Instruct 的精确限流器：
    最高 RPM = 1,000；最高 TPM = 50,000。
    默认设置安全水位：max_rpm = 800, max_tpm = 45,000。
    """
    def __init__(self, max_rpm: int = 800, max_tpm: int = 45000, window_sec: float = 60.0):
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self.window_sec = window_sec
        self.history = deque()  # 元素为 (timestamp, tokens_used)

    def _cleanup(self, now: float):
        while self.history and (now - self.history[0][0]) >= self.window_sec:
            self.history.popleft()

    def wait_before_request(self, estimated_tokens: int = 1960):
        while True:
            now = time.time()
            self._cleanup(now)
            current_requests = len(self.history)
            current_tokens = sum(t for _, t in self.history)

            if (current_requests + 1 <= self.max_rpm) and (current_tokens + estimated_tokens <= self.max_tpm):
                break

            oldest_time = self.history[0][0]
            sleep_time = max(0.3, self.window_sec - (now - oldest_time) + 0.15)
            time.sleep(sleep_time)

    def record_usage(self, actual_tokens: int):
        self.history.append((time.time(), actual_tokens))


# ==========================================
# 2. 面向多跳证据与答案生成的提示词
# ==========================================
SYSTEM_PROMPT = (
    "You are a precise multi-hop question answering assistant. "
    "Given a question and 10 retrieved documents (Document 1 to Document 10), "
    "analyze the relevant documents step by step to answer the question. "
    "Always cite the document numbers (e.g., Document 1, Document 8) in your reasoning. "
    "IMPORTANT: If the retrieved documents only provide partial information (e.g., the first hop) "
    "and do not explicitly state the final fact, you MUST combine the document clues with your own "
    "internal knowledge to deduce and provide a specific, concrete final answer (such as a person's name, "
    "place, date, 'yes', or 'no'). NEVER answer 'Not provided', 'Cannot determine', 'Unknown', or 'Insufficient information'. "
    "Keep your reasoning concise (within 150 words). "
    "At the very end of your response, output ONLY the concise final answer on a new line "
    "strictly in the format: 'Final Answer: <your concise answer>'."
)


def build_user_prompt(question: str, ctxs: List[Dict[str, Any]]) -> str:
    doc_blocks = []
    for doc in ctxs:
        rank = doc.get("rank")
        title = doc.get("title", "").strip()
        text = doc.get("text", "").strip()
        doc_blocks.append(f"Document {rank} (Title: {title}):\n{text}")
    docs_str = "\n\n".join(doc_blocks)

    return (
        f"{docs_str}\n\n"
        f"Question: {question}\n"
        f"Please provide your concise step-by-step reasoning (combining the documents above and your own knowledge if any hop is missing), "
        f"and end with 'Final Answer: <concise answer>'."
    )


def extract_final_answer(model_output: str) -> Tuple[str, str]:
    pattern = re.compile(r"Final\s*Answer\s*:\s*(.+)", re.IGNORECASE)
    matches = list(pattern.finditer(model_output))
    if matches:
        last_match = matches[-1]
        concise_ans = last_match.group(1).strip().rstrip(".")
        reasoning = model_output[:last_match.start()].strip()
        return reasoning, concise_ans

    lines = [line.strip() for line in model_output.strip().split("\n") if line.strip()]
    if not lines:
        return "", "unknown"
    return model_output.strip(), lines[-1].rstrip(".")


# ==========================================
# 3. 修复后的评测函数（消除 "cannot" 误匹配 "no" 的问题）
# ==========================================
REFUSAL_PHRASES = (
    "not provided", "cannot determine", "cannot be determined",
    "insufficient information", "no information", "indeterminate",
    "not mentioned", "unable to determine", "unknown"
)


def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(s.lower())))


def evaluate_prediction(prediction: str, ground_truths: List[str]) -> Tuple[Optional[float], Optional[float]]:
    """
    计算 Exact Match (EM) 与 Accuracy：
    1. 若预测结果为拒答话术，直接记 0.0 分；
    2. 若标准答案为 yes/no，要求预测词首或独立词匹配 yes/no，避免 'cannot' 命中 'no'。
    """
    if not ground_truths:
        return None, None

    pred_lower = prediction.lower().strip()
    if any(rp in pred_lower for rp in REFUSAL_PHRASES):
        return 0.0, 0.0

    norm_pred = normalize_answer(prediction)
    if not norm_pred:
        return 0.0, 0.0

    em = 0.0
    acc = 0.0
    pred_tokens = norm_pred.split()

    for gt in ground_truths:
        norm_gt = normalize_answer(gt)
        if not norm_gt:
            continue
        if norm_pred == norm_gt:
            em = 1.0
            acc = 1.0
            break

        # 针对 yes / no 严格按独立单词匹配，防止 'cannot' 匹配 'no'
        if norm_gt in ("yes", "no"):
            if norm_gt in pred_tokens:
                acc = 1.0
        else:
            if norm_gt in norm_pred or norm_pred in norm_gt:
                acc = 1.0

    return em, acc


# ==========================================
# 4. 断点检查与坏行自动修复工具
# ==========================================
def load_and_sanitize_checkpoint(output_log_jsonl: str) -> Tuple[set, List[Dict[str, Any]]]:
    """
    加载已完成的推理日志：
    - 若文件末尾因上次断电/Ctrl+C 存在半截未写完的 JSON 行，自动清理并修复文件；
    - 返回已完成样本的 ID 集合与历史记录列表。
    """
    completed_ids = set()
    records = []
    if not os.path.exists(output_log_jsonl):
        return completed_ids, records

    valid_lines = []
    corrupted_count = 0
    with open(output_log_jsonl, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                rec_id = rec.get("id")
                if rec_id is not None and rec_id not in completed_ids:
                    # 顺便用修复后的评测函数更新历史记录的分数
                    gt_ans = rec.get("ground_truth", {}).get("answers", [])
                    pred_ans = rec.get("initial_response", {}).get("pred_answer", "")
                    if gt_ans:
                        em, acc = evaluate_prediction(pred_ans, gt_ans)
                        rec["metrics"] = {"exact_match": em, "accuracy": acc}
                    completed_ids.add(rec_id)
                    records.append(rec)
                    valid_lines.append(json.dumps(rec, ensure_ascii=False))
            except json.JSONDecodeError:
                corrupted_count += 1
                print(f"[Checkpoint Repair] 检测到第 {line_no} 行为未写完的残缺记录，已自动剔除。")

    if corrupted_count > 0 or len(valid_lines) > 0:
        with open(output_log_jsonl, "w", encoding="utf-8") as f:
            for vl in valid_lines:
                f.write(vl + "\n")
            f.flush()
            os.fsync(f.fileno())

    return completed_ids, records


# ==========================================
# 5. SiliconFlow API 客户端（带无限断点保护）
# ==========================================
class SiliconFlowQwenClient:
    def __init__(
        self,
        api_key: str,
        model: str = "Qwen/Qwen2.5-7B-Instruct",
        base_url: str = "https://api.siliconflow.cn/v1/chat/completions",
        max_tpm: int = 45000
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.rate_limiter = SiliconFlowRateLimiter(max_rpm=800, max_tpm=max_tpm)
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        self.session = requests.Session()

    def chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 384,
        temperature: float = 0.0,
        max_retries: int = 8
    ) -> Dict[str, Any]:
        est_input_tokens = int((len(system_prompt) + len(user_prompt)) / 3.8)
        self.rate_limiter.wait_before_request(estimated_tokens=est_input_tokens + 150)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.9 if temperature > 0 else 1.0
        }

        for attempt in range(1, max_retries + 1):
            start_t = time.perf_counter()
            try:
                response = self.session.post(self.base_url, headers=self.headers, json=payload, timeout=60)
                latency = time.perf_counter() - start_t

                if response.status_code == 200:
                    data = response.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    usage = data.get("usage", {})
                    total_tokens = usage.get("total_tokens", est_input_tokens + 150)
                    self.rate_limiter.record_usage(total_tokens)

                    return {
                        "content": content,
                        "latency_sec": round(latency, 4),
                        "prompt_tokens": usage.get("prompt_tokens", est_input_tokens),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": total_tokens
                    }

                elif response.status_code == 429:
                    wait_sec = min(60, 8 * attempt)
                    print(f"\n[RateLimit 429] 触发 TPM/RPM 限制，等待 {wait_sec}s 后重试 ({attempt}/{max_retries})...")
                    time.sleep(wait_sec)
                else:
                    wait_sec = min(30, 4 * attempt)
                    print(f"\n[HTTP {response.status_code}] {response.text[:150]}，等待 {wait_sec}s 后重试 ({attempt}/{max_retries})...")
                    time.sleep(wait_sec)

            except KeyboardInterrupt:
                raise
            except Exception as e:
                wait_sec = min(30, 4 * attempt)
                print(f"\n[Network Error] {e}，等待 {wait_sec}s 后重试 ({attempt}/{max_retries})...")
                time.sleep(wait_sec)

        raise RuntimeError(f"API 连续重试 {max_retries} 次失败，当前进度已全部安全保存，可直接重新运行命令续跑。")


# ==========================================
# 6. 主流程：逐条生成 + 即时强制落盘 + 断点续传
# ==========================================
def run_api_initial_rag(
    data_jsonl: str,
    output_log_jsonl: str,
    api_key: str,
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    max_samples: Optional[int] = None,
    max_tpm: int = 45000,
    export_submission_csv: Optional[str] = None,
    sample_submission_template: str = "./sample_submission.csv"
):
    samples = load_jsonl(data_jsonl, max_samples=max_samples)
    os.makedirs(os.path.dirname(os.path.abspath(output_log_jsonl)), exist_ok=True)

    # 1. 加载断点并自动修复可能存在的残缺行
    completed_ids, records = load_and_sanitize_checkpoint(output_log_jsonl)
    if completed_ids:
        print(f"[Resume] 成功从断点恢复！已完成 {len(completed_ids)} / {len(samples)} 条，将继续处理剩余 {len(samples) - len(completed_ids)} 条。")

    pending = [s for s in samples if s["sample_id"] not in completed_ids]
    client = SiliconFlowQwenClient(api_key=api_key, model=model_name, max_tpm=max_tpm)

    # 2. 逐条请求并即时写入磁盘 (支持随时 Ctrl+C 安全退出)
    if pending:
        try:
            with open(output_log_jsonl, "a", encoding="utf-8") as log_f:
                pbar = tqdm(
                    pending,
                    initial=len(completed_ids),
                    total=len(samples),
                    desc=f"RAG Infer ({os.path.basename(data_jsonl)})"
                )
                for sample in pbar:
                    user_prompt = build_user_prompt(sample["question"], sample["ctxs"])
                    api_res = client.chat_completion(
                        system_prompt=SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        max_tokens=384,
                        temperature=0.0
                    )

                    raw_output = api_res["content"]
                    reasoning, pred_ans = extract_final_answer(raw_output)
                    gt_answers = sample.get("answers", [])
                    em, acc = evaluate_prediction(pred_ans, gt_answers)

                    doc_ids = sample.get("doc_ids") or [c["doc_id"] for c in sample["ctxs"]]
                    pos_ranks = [c["rank"] for c in sample["ctxs"] if c.get("has_answer")]

                    record = {
                        "id": sample["sample_id"],
                        "split": sample.get("split", "unknown"),
                        "question": sample["question"],
                        "doc_ids": doc_ids,
                        "doc_rank_mapping": {f"Document {c['rank']}": c["doc_id"] for c in sample["ctxs"]},
                        "prompt": {
                            "system_prompt": SYSTEM_PROMPT,
                            "user_prompt": user_prompt
                        },
                        "initial_response": {
                            "raw_output": raw_output,
                            "initial_reasoning": reasoning,
                            "pred_answer": pred_ans
                        },
                        "ground_truth": {
                            "answers": gt_answers,
                            "gold_rationale": sample.get("rationale"),
                            "positive_doc_ranks": pos_ranks
                        },
                        "metrics": {
                            "exact_match": em,
                            "accuracy": acc
                        },
                        "inference_log": {
                            "model_name": model_name,
                            "revision_count": 0,
                            "latency_sec": api_res["latency_sec"],
                            "prompt_tokens": api_res["prompt_tokens"],
                            "completion_tokens": api_res["completion_tokens"],
                            "total_tokens": api_res["total_tokens"],
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                        }
                    }

                    # 每处理完一条，立刻写入并强制刷入物理磁盘
                    log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log_f.flush()
                    os.fsync(log_f.fileno())

                    records.append(record)
                    completed_ids.add(record["id"])

                    scored_so_far = [r["metrics"]["accuracy"] for r in records if r["metrics"]["accuracy"] is not None]
                    em_so_far = [r["metrics"]["exact_match"] for r in records if r["metrics"]["exact_match"] is not None]
                    postfix = {"tok": api_res["total_tokens"], "lat": f"{api_res['latency_sec']:.1f}s"}
                    if scored_so_far:
                        postfix["EM"] = f"{sum(em_so_far)/len(em_so_far)*100:.1f}%"
                        postfix["Acc"] = f"{sum(scored_so_far)/len(scored_so_far)*100:.1f}%"
                    pbar.set_postfix(postfix)

        except KeyboardInterrupt:
            print(f"\n[Paused] 检测到手动中断 (Ctrl+C)！当前已安全保存 {len(records)} 条记录至 {output_log_jsonl}，下次运行同一命令即可继续。")

    # 3. 汇总统计输出
    total_tokens_used = sum(r["inference_log"]["total_tokens"] for r in records)
    avg_latency = sum(r["inference_log"]["latency_sec"] for r in records) / max(len(records), 1)
    scored = [r for r in records if r["metrics"]["accuracy"] is not None]

    print("\n" + "=" * 60)
    print(f"当前已保存样本数: {len(records)} / {len(samples)} | 累计消耗 Tokens: {total_tokens_used:,}")
    print(f"平均单条推理耗时: {avg_latency:.3f}s")
    if scored:
        em_avg = sum(r["metrics"]["exact_match"] for r in scored) / len(scored)
        acc_avg = sum(r["metrics"]["accuracy"] for r in scored) / len(scored)
        print(f"初始回答 Exact Match (EM): {em_avg * 100:.2f}%")
        print(f"初始回答 Accuracy:         {acc_avg * 100:.2f}%")
    print(f"日志文件位置: {output_log_jsonl}")
    print("=" * 60)

    if export_submission_csv:
        pred_map = {r["id"]: r["initial_response"]["pred_answer"] for r in records}
        if os.path.exists(sample_submission_template):
            sub_df = pd.read_csv(sample_submission_template)
            sub_df["answer"] = sub_df["id"].map(lambda x: pred_map.get(x, "unknown"))
        else:
            sub_df = pd.DataFrame([{"id": k, "answer": v} for k, v in sorted(pred_map.items())])
        sub_df.to_csv(export_submission_csv, index=False)
        print(f"[Submission] 预测文件已导出至: {export_submission_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SiliconFlow Qwen2.5-7B-Instruct Initial RAG (Per-item Save & Resume)")
    parser.add_argument("--data_jsonl", type=str, default="./processed_data/test_eval_api.jsonl")
    parser.add_argument("--output_log", type=str, default="./logs/qwen_initial_test_eval_3000.jsonl")
    parser.add_argument("--api_key", type=str, default=os.environ.get("SILICONFLOW_API_KEY", ""))
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_tpm", type=int, default=45000)
    parser.add_argument("--export_csv", type=str, default=None)
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("请通过 --api_key 参数或环境变量 export SILICONFLOW_API_KEY='sk-xxx' 提供密钥！")

    run_api_initial_rag(
        data_jsonl=args.data_jsonl,
        output_log_jsonl=args.output_log,
        api_key=args.api_key,
        model_name=args.model,
        max_samples=args.max_samples,
        max_tpm=args.max_tpm,
        export_submission_csv=args.export_csv
    )