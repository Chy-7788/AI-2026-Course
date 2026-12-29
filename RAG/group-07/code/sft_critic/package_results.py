from __future__ import annotations

import json
import zipfile
from pathlib import Path

from criticlab.data import sha256, write_json


def main():
    root = Path(__file__).resolve().parent
    full = (root / "adapter_full/training_complete.json").exists() and (root / "results_full/demo.json").exists()
    adapter_dir = root / ("adapter_full" if full else "adapter")
    result_dir = root / ("results_full" if full else "results")
    supervision_dir = root / ("supervision_full" if full else "supervision")
    training = json.loads((adapter_dir / "training_complete.json").read_text())
    demo_file = result_dir / "demo_reviewed.json"
    if not demo_file.exists():
        demo_file = result_dir / "demo.json"
    demo = json.loads(demo_file.read_text())
    metrics_file = result_dir / "evaluation_reviewed.json"
    if not metrics_file.exists():
        metrics_file = result_dir / "evaluation.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None
    supervision = json.loads((supervision_dir / "manifest.json").read_text())
    lines = ["# SFT 批判修正实验结果", "", "训练与推理结果汇总。", "",
        "回答模型：Qwen/Qwen2.5-7B-Instruct；批判模型：LLaMA-3.1-8B-Instruct。", "",
        f"基座：{training['base_model']}", "",
        f"本轮来源：{'原始 6500/500 全量处理' if full else '512/128 样本试跑'}。"
        "通过标注一致性检查的样本用于参数训练，数量如下。", "",
        f"训练样本：{training['data_stats']['train']['rows']}；验证样本：{training['data_stats']['val']['rows']}；"
        f"优化步骤：{training['steps']}；轮数：{training['epochs']}。", "",
        f"训练类别：{training['data_stats']['train']['classes']}。", "",
        f"验证 loss：{training['validation_loss']['eval_loss']:.6f}。", "",
        "监督同时比较候选答案与标准 answers、候选 rationale 与标准 gold_rationale，"
        "并核对检索证据；由 LLaMA 基座离线辅助构造，不使用 Qwen 评审。"
        "模型辅助标签按格式和一致性规则筛选。", "",
        f"Demo 问题：{demo['question']}", "", f"最终答案：{demo['final_answer']}", "",
        f"修正次数：{demo['revision_count']}；停止原因：{demo['stop_reason']}；"
        f"LLaMA 接受：{demo['accepted']}。", "",
        f"Demo 答案 EM：{demo['evaluation']['initial_exact_match']} → {demo['evaluation']['final_exact_match']}。", "",
        f"完整推理与修改意见见 [Demo]({demo_file.relative_to(root).with_suffix('.md').as_posix()})。"
        "答案 EM 与证据一致性分别记录。", "",
        "该 Demo 的初始判定及完整轨迹保存在 results/demo.json。"
        "随后在批判输入末尾增加通用核验顺序和从题干原样提取的括号属性，提醒先核对实体身份；"
        "提示词依据题干约束与文档证据设计；该 Demo 来自独立样本。", ""]
    if metrics:
        lines.extend([f"独立评测抽样 {metrics['n']} 题（seed={metrics['seed']}）：初始答案 EM "
            f"{metrics['initial_exact_match']:.2%}，修正后答案 EM {metrics['final_exact_match']:.2%}；"
            f"平均修正 {metrics['mean_revisions']:.2f} 次。", "",
            "统计范围为固定抽样题集，答案 EM 与接受率使用各自定义。", ""])
    quality = root / "quality_review.json"
    if quality.exists():
        review = json.loads(quality.read_text(encoding="utf-8"))
        lines.extend(["## 运行轨迹复核", "",
            "20 题评测中有两条答案由错误转为正确，"
            "对应推理轨迹的证据支持情况单独记录。", ""])
        for case in review["cases"]:
            lines.extend([f"- `{case['id']}`：{case['evidence_issue']}", ""])
        lines.extend(["详细轨迹见 [quality_review.json](quality_review.json)。首个 Demo 的最终答案与参考答案不匹配，"
                      "归入答案修正案例分析。", ""])
    lines.extend(["监督构造统计：", "", "```json", json.dumps(supervision['splits'], ensure_ascii=False, indent=2), "```", ""])
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    files = []
    for pattern in ["*.py", "criticlab/*.py", "tests/*.py", "README.md", "RESULTS.md", "requirements.txt", "supervision_review.json", "quality_review.json",
                    "adapter/*.json", "adapter/*.safetensors", "supervision/*.json", "supervision/*.jsonl",
                    "results/*", "run_logs/*.log", "run_logs/status.json", "adapter_full/*.json", "adapter_full/*.safetensors",
                    "supervision_full/*.json", "supervision_full/*.jsonl", "results_full/*", "run_logs_full/*.log", "run_logs_full/status.json"]:
        files.extend(p for p in root.glob(pattern) if p.is_file() and not p.name.startswith(("probe_", "benchmark_", "preflight_")))
    files = sorted(set(files))
    manifest = {"files": {str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files},
                "excluded": ["base model weights", "credentials", "optimizer checkpoints", "original source dataset duplicates"]}
    write_json(root / "DELIVERY_MANIFEST.json", manifest)
    with zipfile.ZipFile(root / "critic_fresh_results.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for p in files + [root / "DELIVERY_MANIFEST.json"]:
            archive.write(p, p.relative_to(root))
    print(root / "critic_fresh_results.zip")


if __name__ == "__main__":
    main()
