"""Draw six figures from stage-two CSVs after checking the formal saved records.

Run after analyze_results.py. Uses only Python, NumPy and Matplotlib, offline.
Exports PNG at 300 DPI and vector SVG/PDF, plus the six formal figure captions.
"""
from collections import Counter
import csv
import json
import math
import statistics
from zipfile import ZipFile

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator, PercentFormatter

from analyze_results import ARCHIVE, WORK, SYSTEMS, original

LABELS = {"baseline": "RAG", "sft": "SFT", "ppo275": "PPO"}
COLORS = {"baseline": "#7A8793", "sft": "#0072B2", "ppo275": "#D55E00"}
HATCHES = ("", "///", "xx", "...")
FIGURES = WORK / "figures"
TITLES = (
    "Three-System Accuracy and Exact Match Comparison",
    "Paired Correction and Damage Analysis",
    "Revision Count Distribution",
    "Critic Stopping Reason Distribution",
    "Inference Time Comparison",
    "Accuracy-Cost Trade-off",
)
FILENAMES = (
    "Fig1_accuracy_em_comparison", "Fig2_paired_correction_damage",
    "Fig3_revision_count_distribution", "Fig4_critic_stopping_reason_distribution",
    "Fig5_inference_time_comparison", "Fig6_accuracy_cost_tradeoff",
)


def load_data():
    tables = {}
    names = ("overall_metrics", "paired_comparison", "correction_effects", "revision_distribution",
             "stop_reason_analysis", "timing_analysis", "false_good_analysis")
    for name in names:
        with (WORK / "tables" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if name not in {"paired_comparison", "revision_distribution"}:
            assert len(rows) == len({row["system"] for row in rows})
            tables[name] = {row["system"]: row for row in rows}
        else:
            tables[name] = rows

    prefix = "task3_person1_handoff/"
    with ZipFile(ARCHIVE, "r") as archive:
        metadata = json.loads(archive.read(prefix + "metadata/experiment.json"))
        ids = json.loads(archive.read(prefix + "results/selected_ids_2691.json"))
        assert all(isinstance(sid, str) for sid in ids)
        assert len(ids) == len(set(ids)) == metadata["n"] == 2691
        assert metadata["scoring_standard"] == "relaxed_substring_yesno_v1"
        records = {}
        for system in SYSTEMS:
            with archive.open(prefix + f"results/systems/{system}/results.jsonl") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            assert all(isinstance(row["question_id"], str) for row in rows)
            assert all(type(row["correct"]) is bool and type(row["exact_match"]) is bool for row in rows)
            records[system] = {row["question_id"]: row for row in rows}
            assert len(rows) == len(records[system]) == len(ids)
            assert set(records[system]) == set(ids)
        with archive.open(prefix + "data/eval_2691.jsonl") as handle:
            input_ids = [json.loads(line)["sample_id"] for line in handle if line.strip()]
        assert all(isinstance(sid, str) for sid in input_ids)
        assert len(input_ids) == len(set(input_ids)) == len(ids) and set(input_ids) == set(ids)

    n = len(ids)
    common = [sid for sid in ids if all(records[system][sid]["status"] == "success" for system in SYSTEMS)]
    assert len(common) == 2689
    for system in SYSTEMS:
        rows = list(records[system].values())
        overall = tables["overall_metrics"][system]
        assert int(overall["test_samples"]) == n
        assert overall["scoring_standard"] == metadata["scoring_standard"]
        for metric, field, count_field in (("accuracy", "correct", "correct_count"),
                                           ("exact_match", "exact_match", "exact_match_count")):
            count = sum(row[field] for row in rows)
            assert int(overall[count_field]) == count
            assert math.isclose(float(overall[metric]), count / n)
            low, high = original.wilson(count, n)
            assert np.allclose([float(overall[metric + "_wilson95_low"]),
                                float(overall[metric + "_wilson95_high"])], [low, high])
        revision_counts = Counter(row["revision_count"] for row in rows)
        assert set(revision_counts).issubset(range(4))
        distribution = [row for row in tables["revision_distribution"] if row["system"] == system]
        assert len(distribution) == len({int(row["revisions"]) for row in distribution})
        assert sum(int(row["n"]) for row in distribution) == n
        for row in distribution:
            assert int(row["n"]) == revision_counts[int(row["revisions"])]
            assert math.isclose(float(row["fraction"]), int(row["n"]) / n)
        stops = tables["stop_reason_analysis"][system]
        counts = Counter(row["stop_reason"] for row in rows)
        assert int(stops["test_samples"]) == n and int(stops["other_stop_count"]) == 0
        for reason in ("good", "repeated_answer", "max_revisions", "invalid_critic_output"):
            assert int(stops[reason + "_count"]) == counts[reason]
        false_good = sum(row["stop_reason"] == "good" and not row["correct"] for row in rows)
        false = tables["false_good_analysis"][system]
        assert int(false["good_count"]) == counts["good"]
        assert int(false["false_good_count"]) == int(stops["false_good_count"]) == false_good
        if counts["good"]:
            assert math.isclose(float(false["false_good_rate"]), false_good / counts["good"])
        else:
            assert false["false_good_rate"] == stops["false_good_rate"] == ""
        timing = tables["timing_analysis"][system]
        assert int(timing["test_samples"]) == n and int(timing["common_successful_samples"]) == len(common)
        assert timing["timing_standard"] == metadata["timing_standard"]
        for column, field, selected in (
            ("average_postprocess_wall_seconds", "postprocess_wall_seconds", ids),
            ("common_successful_combined_wall_estimate_seconds", "estimated_combined_wall_seconds", common),
        ):
            assert math.isclose(float(timing[column]), statistics.mean(
                records[system][sid]["timing"][field] for sid in selected))
        assert math.isclose(float(timing["average_postprocess_wall_seconds"]),
                            float(overall["average_postprocess_wall_seconds"]), abs_tol=1e-12)
    assert len(tables["paired_comparison"]) == 3
    for row in tables["paired_comparison"]:
        left, right = records[row["left_system"]], records[row["right_system"]]
        wins = sum(not left[sid]["correct"] and right[sid]["correct"] for sid in ids)
        losses = sum(left[sid]["correct"] and not right[sid]["correct"] for sid in ids)
        assert int(row["test_samples"]) == n
        assert (int(row["wins"]), int(row["losses"]), int(row["net_correct_gain"])) == (wins, losses, wins-losses)
    tables["postprocess_wall_samples"] = np.array([
        [records[system][sid]["timing"]["postprocess_wall_seconds"] for system in SYSTEMS] for sid in ids])
    tables["common_combined_wall_samples"] = np.array([
        [records[system][sid]["timing"]["estimated_combined_wall_seconds"] for system in SYSTEMS] for sid in common])
    return tables, n, len(common)


def choose_font():
    for family in ("Arial", "Helvetica", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
        try:
            font_manager.findfont(family, fallback_to_default=False)
            return family
        except ValueError:
            continue
    raise RuntimeError("No usable plotting font found")


def new_figure(number, subtitle, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(10, 6), squeeze=False)
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.21, top=0.78, wspace=0.22)
    fig.text(0.12, 0.95, f"Fig. {number}", fontsize=11)
    fig.text(0.24, 0.95, subtitle, fontsize=10)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, width=0.7)
    return fig, axes.ravel()


def footer(fig, text):
    fig.text(0.12, 0.055, text, fontsize=8.7, va="bottom", linespacing=1.6)


def neutral_key(label, hatch=""):
    return Patch(facecolor="#dddddd", edgecolor="#555555", hatch=hatch, linewidth=0.7, label=label)


def fig1(data, n, common_n):
    fig, (ax,) = new_figure(1, f"Same {n} test questions per system; Wilson 95% confidence intervals")
    for index, system in enumerate(SYSTEMS):
        row = data["overall_metrics"][system]
        for offset, metric, marker in ((-0.18, "accuracy", "o"), (0.18, "exact_match", "s")):
            value = 100 * float(row[metric])
            low, high = (100 * float(row[metric + suffix]) for suffix in ("_wilson95_low", "_wilson95_high"))
            ax.errorbar(index + offset, value, yerr=[[value-low], [high-value]],
                        fmt=marker, color=COLORS[system], markeredgecolor=COLORS[system],
                        markerfacecolor=COLORS[system] if metric == "accuracy" else "white",
                        markersize=7, capsize=3, linewidth=1.2, zorder=4)
            ax.text(index + offset, high + 2, f"{value:.2f}%", ha="center", fontsize=9.6)
    ax.set(xticks=range(3), xticklabels=[LABELS[s] for s in SYSTEMS],
           ylabel="Score (%)", ylim=(0, 100), xlim=(-0.6, 2.6))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="y")
    ax.legend(handles=[Line2D([], [], color="#555555", marker="o", linestyle="none", label="Accuracy"),
                       Line2D([], [], color="#555555", marker="s", markerfacecolor="white", linestyle="none", label="Exact match")],
              loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    footer(fig, "Accuracy: relaxed_substring_yesno_v1. EM: exact match.\n"
                "Points and whiskers show estimates and marginal Wilson 95% CIs; differences require paired analysis.")
    return fig


def fig2(data, n, common_n):
    fig, (ax,) = new_figure(2, f"Paired by question ID; n = {n} per comparison")
    labels = []
    for index, row in enumerate(data["paired_comparison"]):
        labels.append(f"{LABELS[row['left_system']]} → {LABELS[row['right_system']]}")
        color = COLORS[row["right_system"]]
        for offset, field, marker in ((-0.2, "wins", "o"), (0, "losses", "x"),
                                      (0.2, "net_correct_gain", "D")):
            value = int(row[field]) * (-1 if field == "losses" else 1)
            y = index + offset
            if field == "net_correct_gain":
                low, high = (n*float(row[key])/100 for key in
                             ("paired_bootstrap95_low_pp", "paired_bootstrap95_high_pp"))
                ax.errorbar(value, y, xerr=[[value-low], [high-value]], fmt=marker,
                            color=color, markersize=6, capsize=3, linewidth=1.2, zorder=4)
            else:
                ax.plot(value, y, marker=marker, color=color, markersize=7, linestyle="none", zorder=4)
            ax.annotate(f"{value:+d}", (value, y), xytext=(0, -15 if field == "net_correct_gain" else 8),
                        textcoords="offset points", ha="center", fontsize=9.5)
    maximum = max(int(row[field]) for row in data["paired_comparison"]
                  for field in ("wins", "losses", "net_correct_gain"))
    ax.set(yticks=range(3), yticklabels=labels, xlabel="Paired question count (losses shown negative)",
           xlim=(-maximum*1.2, maximum*1.2), ylim=(2.7, -0.7))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, prune="both"))
    ax.axvline(0, color="#777777", linewidth=0.8)
    ax.grid(axis="x")
    ax.legend(handles=[Line2D([], [], color="#555555", marker=marker, linestyle="none", label=label)
                       for marker, label in (("o", "Wins: wrong → correct"), ("x", "Losses: correct → wrong"),
                                             ("D", "Net gain + 95% CI"))], loc="lower center",
              bbox_to_anchor=(0.5, 1.06), ncol=3, fontsize=9)
    footer(fig, "Net-gain whiskers: paired-bootstrap accuracy-difference CI (pp) × n / 100; losses shown negative.\n"
                "Counts come from the same question set. Colors identify the destination system; net gain = wins − losses.")
    return fig


def fig3(data, n, common_n):
    fig, (ax,) = new_figure(3, f"100% stacked proportions; n = {n} per system")
    for index, system in enumerate(SYSTEMS):
        counts = {int(row["revisions"]): int(row["n"]) for row in data["revision_distribution"]
                  if row["system"] == system}
        widths = [100*counts.get(revision, 0)/n for revision in range(4)]
        assert math.isclose(sum(widths), 100)
        left = 0
        for revision, width in enumerate(widths):
            if not width:
                continue
            ax.barh(index, width, left=left, height=0.5, color=colors.to_rgba(COLORS[system], 0.28),
                    edgecolor=COLORS[system], hatch=HATCHES[revision], linewidth=0.8, zorder=3)
            ax.text(left + width/2, index, f"{width:.1f}%", ha="center", va="center", fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
            left += width
    ax.set(yticks=range(3), yticklabels=[f"{LABELS[s]}\nn = {n}" for s in SYSTEMS],
           xlim=(0, 100), ylim=(2.65, -0.65), xlabel="Questions (%)")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x")
    ax.legend(handles=[neutral_key(f"{r} revision" + ("s" if r != 1 else ""), HATCHES[r]) for r in range(4)],
              loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4)
    footer(fig, "Each row sums to 100%; absent revision-count categories are zero.\n"
                "System identity uses row color; hatching identifies revision count.")
    return fig


def fig4(data, n, common_n):
    fig, (ax,) = new_figure(4, f"Critic systems only; denominator = all {n} questions per system")
    reasons = (("good", "Good"), ("repeated_answer", "Repeated answer"),
               ("max_revisions", "Max revisions"), ("invalid_critic_output", "Invalid Critic output"))
    for index, system in enumerate(("sft", "ppo275")):
        row = data["stop_reason_analysis"][system]
        left = 0
        for category, (reason, label) in enumerate(reasons):
            count = int(row[reason + "_count"])
            width = 100*count/n
            ax.barh(index, width, left=left, height=0.46, color=colors.to_rgba(COLORS[system], 0.28),
                    edgecolor=COLORS[system], hatch=HATCHES[category], linewidth=0.65, zorder=3)
            if reason == "invalid_critic_output":
                ax.annotate(f"Invalid output: {count} ({width:.3f}%)", (left+width/2, index),
                            xytext=(72, index-0.43), ha="center", va="center", fontsize=9.3,
                            arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.7})
            else:
                ax.text(left+width/2, index, f"{width:.2f}%", ha="center", va="center", fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
            left += width
        assert math.isclose(left, 100)
        false = data["false_good_analysis"][system]
        ax.text(0, index+0.39,
                f"False Good: {false['false_good_count']}/{false['good_count']} = {100*float(false['false_good_rate']):.2f}%",
                ha="left", va="center", fontsize=9.5)
    ax.set(yticks=[0, 1], yticklabels=[f"{LABELS[s]}\nn = {n}" for s in ("sft", "ppo275")],
           xlim=(0, 100), ylim=(1.68, -0.68), xlabel="Questions (%)")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis="x")
    ax.legend(handles=[neutral_key(label, HATCHES[i]) for i, (reason, label) in enumerate(reasons)],
              loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4, fontsize=9)
    footer(fig, "RAG has no Critic, so Critic stopping reasons and False Good Rate are not applicable.\n"
                "False Good Rate = final-wrong Good stops / all Good stops; tiny segments retain their actual widths.")
    return fig


def bootstrap_mean_ci(values, replicates=20000, seed=20261031):
    values = np.asarray(values, dtype=float)
    assert values.ndim == 2 and len(values) > 0 and np.isfinite(values).all()
    rng = np.random.default_rng(seed)
    means = np.empty((replicates, values.shape[1]))
    for start in range(0, replicates, 256):
        stop = min(start+256, replicates)
        indices = rng.integers(0, len(values), size=(stop-start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0)


def fig5(data, n, common_n):
    fig, axes = new_figure(5, "Saved wall-time measurements and historical combined estimates", panels=2)
    columns = ("average_postprocess_wall_seconds", "common_successful_combined_wall_estimate_seconds")
    panel_titles = (f"(a) Extra postprocess wall time\nn = {n} per system",
                    f"(b) Combined wall estimate\nsame n = {common_n} common successes")
    maximum = max(float(data["timing_analysis"][s][key]) for s in SYSTEMS for key in columns)
    samples = (data["postprocess_wall_samples"], data["common_combined_wall_samples"])
    for ax, column, title, values in zip(axes, columns, panel_titles, samples):
        interval = bootstrap_mean_ci(values)
        for index, system in enumerate(SYSTEMS):
            value = float(data["timing_analysis"][system][column])
            low, high = interval[:, index]
            assert low <= value <= high
            ax.errorbar(index, value, yerr=[[value-low], [high-value]], fmt="o", color=COLORS[system],
                        markersize=7, capsize=3, linewidth=1.2, clip_on=False, zorder=3)
            ax.annotate(f"{value:.2f}", (index, high), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=10)
        ax.set(xticks=range(3), xticklabels=[LABELS[s] for s in SYSTEMS], ylim=(0, maximum*1.2))
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, fontsize=10.5, pad=12)
        ax.grid(axis="y")
        ax.yaxis.set_major_locator(MaxNLocator(5, prune="upper"))
    axes[0].set_ylabel("Mean wall time (s/question)")
    footer(fig, "Whiskers: question-paired bootstrap 95% CIs (20,000 resamples); exclude run-to-run timing variation.\n"
                "Combined = historical initial latency + saved postprocess wall time, not contemporaneous online timing.\n"
                "RAG caches initial answers; zero extra time is not zero inference time.")
    return fig


def fig6(data, n, common_n):
    fig, (ax,) = new_figure(6, f"Same {n} test questions; observed system configurations")
    offsets = {"baseline": (16, -33), "sft": (-12, 34), "ppo275": (14, -37)}
    for system, marker in zip(SYSTEMS, ("o", "s", "^")):
        row = data["overall_metrics"][system]
        x = float(data["timing_analysis"][system]["average_postprocess_wall_seconds"])
        y = 100*float(row["accuracy"])
        low, high = (100*float(row[key]) for key in ("accuracy_wilson95_low", "accuracy_wilson95_high"))
        ax.errorbar(x, y, yerr=[[y-low], [high-y]], fmt=marker, color=COLORS[system],
                    markeredgecolor="#222222", markeredgewidth=0.6, markersize=8,
                    capsize=3, linewidth=1.2, zorder=4)
        ax.annotate(f"{LABELS[system]}\n{y:.2f}%; {x:.2f} s/question", (x, y),
                    xytext=offsets[system], textcoords="offset points", fontsize=10,
                    ha="right" if system == "sft" else "left", va="center",
                    arrowprops={"arrowstyle": "-", "color": "#555555", "linewidth": 0.7})
    xmax = max(float(data["timing_analysis"][s]["average_postprocess_wall_seconds"]) for s in SYSTEMS)
    ax.set(xlim=(-0.6, xmax*1.35), ylim=(0, 100), ylabel="Accuracy (%)",
           xlabel="Mean extra postprocess wall time (s/question)")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks(np.arange(0, xmax*1.35, 4))
    ax.grid(axis="both")
    footer(fig, "Vertical whiskers: Wilson 95% CIs for Accuracy. Mean extra wall time includes all attempted questions.\n"
                "RAG reuses the shared initial-answer cache. Points are discrete configurations; no fitted trade-off curve is implied.")
    return fig


def export_figure(fig, number):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            assert box.x0 >= -1 and box.y0 >= -1, text.get_text()
            assert box.x1 <= fig.bbox.width+1 and box.y1 <= fig.bbox.height+1, text.get_text()
    for extension in ("png", "svg", "pdf"):
        path = FIGURES / (FILENAMES[number-1] + "." + extension)
        temporary = path.with_suffix("." + extension + ".tmp")
        metadata = {"Title": TITLES[number-1]}
        if extension == "pdf":
            metadata.update({"Creator": "Matplotlib / Task3 Person2", "CreationDate": None, "ModDate": None})
        elif extension == "svg":
            metadata.update({"Creator": "Matplotlib / Task3 Person2", "Date": None})
        fig.savefig(temporary, format=extension, dpi=300, facecolor="white", metadata=metadata)
        temporary.replace(path)
        print(f"FIGURE {path} | bytes={path.stat().st_size}")
    plt.close(fig)


def write_captions(data, n, common_n):
    false = data["false_good_analysis"]
    captions = [
        f"三系统在同一组 {n} 道正式测试题上的 Accuracy 与 Exact Match（EM）点图。RAG、SFT、PPO 分别用灰色、蓝色、橙色表示；实心圆为 Accuracy，空心方形为 EM。两项比例均以全部 {n} 题为分母，错误退出记录按正式评分计为错误；误差线均为双侧 Wilson 95% 置信区间。Accuracy 保持 relaxed_substring_yesno_v1，EM 使用正式严格匹配。纵轴为完整的 0%–100%。这些是各比例的边际区间，系统差异需按相同 question_id 进行成对分析。数据来源：overall_metrics.csv，并与正式逐题结果及人员一的 Wilson 函数核对。",
        f"RAG→SFT、RAG→PPO、SFT→PPO 三组比较，每组均按相同的 {n} 个 question_id 配对。Wins 为前者错误而后者正确的题数，以圆点表示；Losses 为前者正确而后者错误的题数，以叉号在零左侧显示其负数；Net Correct Gain = Wins − Losses，以菱形表示。颜色对应后一个系统。净增题数的 95% 区间由正式成对 Bootstrap Accuracy 差值区间（百分点）乘以 {n}/100 转为相同题数尺度；使用 20,000 次题级重采样及种子 20261031，p 值采用原始精确双侧检验值。逐题采用 relaxed_substring_yesno_v1 并执行同题配对统计。数据来源：paired_comparison.csv；前两组也对应以 baseline_correct 为初始基准的修正与损坏。",
        f"各系统 0、1、2、3 次修正题目的 100% 堆叠水平柱状图。每段比例 = 该系统相应修正次数题数 / {n}，每行总计 100%；未出现的次数类别为零。系统身份由行标签及灰、蓝、橙色区分，纹理表示修正次数，数字标签显示实际比例的四舍五入值。RAG 直接复用初始回答，修正次数为零。数据来源：revision_distribution.csv；所有类别计数均与正式结果逐题核对。",
        f"SFT 与 PPO 的 Good、Repeated Answer、Max Revisions、Invalid Critic Output 停止原因分布，每个系统均以全部 {n} 道题为分母，每行合计 100%。该分布适用于采用 Critic 的 SFT 与 PPO 系统。Invalid Critic Output 按实际比例绘制，并标注题数及比例。False Good Rate 的独立分母是 Good 数：SFT 为 {false['sft']['false_good_count']}/{false['sft']['good_count']} = {100*float(false['sft']['false_good_rate']):.2f}%，PPO 为 {false['ppo275']['false_good_count']}/{false['ppo275']['good_count']} = {100*float(false['ppo275']['false_good_rate']):.2f}%。Good 表示 Critic 的接受判定，答案正确性采用独立评分。数据来源：stop_reason_analysis.csv 与 false_good_analysis.csv。",
        f"两种墙钟时间口径以均值及题级 Bootstrap 95% 区间分别展示，采用相同纵轴尺度，单位为 s/question。(a) 平均额外后处理墙钟时间，以全部 {n} 道题计算，包含错误退出前已记录的后处理成本；(b) 三系统同一组 {common_n} 道共同成功题上的平均组合墙钟时间估计，组合值 = 历史初始成功请求耗时 + 已记录的额外后处理墙钟时间。各面板按 question_id 对三系统共同重采样 20,000 次，随机种子 20261031，取均值分布 2.5% 与 97.5% 分位数；区间反映本次固定运行的题级重采样不确定性。共同成功按三个系统均 status == success 定义。组合值由历史成功请求耗时与保存的后处理记录估计。RAG 复用初始回答缓存，额外后处理时间为零。后处理遵循 cached_stages_trace_io_excluded_v2，不计轨迹落盘时间。数据来源：timing_analysis.csv 与同一组正式逐题计时记录。",
        f"三系统的 Accuracy 与平均额外后处理墙钟时间观测点，颜色与标记形状分别区分 RAG、SFT、PPO，纵向误差线为 Accuracy 的 Wilson 95% 置信区间。两轴数据均覆盖同一组 {n} 道测试题；横轴单位为 s/question，纵轴以完整 0%–100% 表示正式 Accuracy。墙钟耗时作为运行开销指标，包含已记录的网络等待等成本，不等同于纯 GPU 时间或 FLOPs；RAG 使用共享初始回答缓存。图中仅展示三个离散配置，不拟合或外推连续权衡曲线，也不将全部耗时差异归因于单一算法。数据来源：overall_metrics.csv 与 timing_analysis.csv。",
    ]
    text = "\n\n".join(f"## Fig. {i}. {title}\n\n{caption}" for i, (title, caption) in enumerate(zip(TITLES, captions), 1)) + "\n"
    path = FIGURES / "figure_captions.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    print(f"CAPTIONS {path}")


def main():
    data, n, common_n = load_data()
    family = choose_font()
    FIGURES.mkdir(exist_ok=True)
    assert FIGURES.resolve().is_relative_to(WORK)
    assert np.array_equal(bootstrap_mean_ci(np.ones((4, 3)), replicates=32), np.ones((2, 3)))
    style = {"font.family": [family, "Microsoft YaHei", "SimHei", "DejaVu Sans"], "font.size": 10.5,
             "text.color": "#252525", "axes.labelcolor": "#252525",
             "axes.labelsize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
             "legend.fontsize": 10, "legend.frameon": False, "axes.linewidth": 0.8,
             "axes.axisbelow": True, "axes.unicode_minus": True,
             "grid.color": "#D9DEE3", "grid.linewidth": 0.6,
             "hatch.linewidth": 0.6, "figure.facecolor": "white", "axes.facecolor": "white",
             "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
             "svg.hashsalt": "task3-person2-formal-2691"}
    with plt.rc_context(style):
        for number, plot in enumerate((fig1, fig2, fig3, fig4, fig5, fig6), 1):
            export_figure(plot(data, n, common_n), number)
    write_captions(data, n, common_n)
    print(f"FONT {family}; PNG 300 DPI, 3000 x 1800 pixels; SVG/PDF vector; n={n}, common n={common_n}.")
    print("Offline CPU plotting only. Source ZIP and stage-two CSVs are read-only; no model or API call is made.")


if __name__ == "__main__":
    main()
