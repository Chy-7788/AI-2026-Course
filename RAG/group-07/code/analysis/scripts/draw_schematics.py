"""Draw two editable, source-grounded schematics offline; keep existing figures intact.

SVG uses native rect/polygon/polyline/text elements, not text outlines or images.
The same primitive coordinates render the PDF and 300-DPI PNG via Matplotlib.
"""
import csv
import hashlib
import json
from math import hypot
import struct
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon

from analyze_results import ARCHIVE, WORK, SYSTEMS, as_bool, original
from extract_cases import CASE_IDS, validate_case
from plot_results import COLORS, FIGURES, choose_font

INK = "#243747"
MUTED = "#526270"
BORDER = "#CCD5DC"
PALE = "#F5F7F9"
FAIL = "#A54B3F"
FAIL_PALE = "#FCF5F2"
GREEN = "#256C5C"
GREEN_PALE = "#F2F8F5"
QWEN = "#386A7D"
QWEN_PALE = "#F0F6F8"
SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def load_evidence():
    with (WORK / "cases/case_comparison.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["question_id"] for row in rows} == set(CASE_IDS) and len(rows) == 5
    cases, categories = {}, {}
    for row in rows:
        sid = row["question_id"]
        case = json.loads((WORK / "cases" / row["raw_json_file"]).read_text(encoding="utf-8"))
        validate_case(case, sid)
        assert json.loads(row["references"]) == case["example"]["answers"]
        for system in SYSTEMS:
            result = case["systems"][system]["result"]
            assert as_bool(row[f"{system}_accuracy"]) == result["correct"]
            assert as_bool(row[f"{system}_em"]) == result["exact_match"]
            assert row[f"{system}_final_answer"] == result["final_answer"]
            assert int(row[f"{system}_revision_count"]) == result["revision_count"]
            assert int(row[f"{system}_critique_count"]) == result["critique_count"]
            assert row[f"{system}_stop_reason"] == result["stop_reason"]
        cases[sid] = case
        categories[row["primary_category"]] = sid
    assert set(categories) == {"Success", "Retrieval Failure", "Evidence Misuse", "False Good", "Ineffective Revision"}
    with ZipFile(ARCHIVE, "r") as archive:
        metadata = json.loads(archive.read("task3_person1_handoff/metadata/experiment.json"))
    assert metadata["n"] == 2691
    assert metadata["qwen_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert metadata["settings"]["max_revisions"] == 3 and metadata["settings"]["max_critiques"] == 4
    assert metadata["models"]["sft"]["base_kind"] == "raw_llama_nf4_plus_sft_lora"
    assert metadata["models"]["sft"]["base_expected_repository"].endswith("Llama-3.1-8B-Instruct")
    ppo = metadata["models"]["ppo275"]
    assert ppo["base_kind"] == "bf16_merged_sft_then_nf4_plus_ppo_lora"
    assert ppo["checkpoint_rollout_batches"] == 275 and ppo["training_steps"] == 550
    assert ppo["training_complete"] is False
    return cases, categories, metadata


class Canvas:
    """One set of point coordinates for native SVG and Matplotlib exports."""

    def __init__(self, width, height, title, description, provenance):
        self.width, self.height, self.title = width, height, title
        self.fig = plt.figure(figsize=(width / 72, height / 72), dpi=144)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.ax.set_axis_off()
        self.root = ET.Element(f"{{{SVG_NS}}}svg", {
            "width": f"{width}pt", "height": f"{height}pt", "viewBox": f"0 0 {width} {height}",
            "version": "1.1", "role": "img", "aria-labelledby": "figure-title figure-description",
        })
        ET.SubElement(self.root, "title", {"id": "figure-title"}).text = title
        ET.SubElement(self.root, "desc", {"id": "figure-description"}).text = description
        ET.SubElement(self.root, "metadata").text = json.dumps(provenance, ensure_ascii=False, sort_keys=True)
        self.ids, self.texts = set(), []
        self.box("background", 0, 0, width, height, edge="none", fill="white", radius=0)

    def element(self, tag, name, **attrs):
        assert name not in self.ids, name
        self.ids.add(name)
        return ET.SubElement(self.root, tag, {"id": name, **{key.replace("_", "-"): str(value) for key, value in attrs.items()}})

    def box(self, name, x, y, width, height, edge=BORDER, fill="white", radius=5, lw=0.9):
        self.element("rect", name, x=x, y=y, width=width, height=height, rx=radius,
                     fill=fill, stroke=edge, stroke_width=lw)
        patch = FancyBboxPatch((x, y), width, height,
                              boxstyle=f"round,pad=0,rounding_size={radius}",
                              linewidth=lw, edgecolor=edge, facecolor=fill)
        self.ax.add_patch(patch)

    def polygon(self, name, points, edge=INK, fill="white", lw=1.0):
        self.element("polygon", name, points=" ".join(f"{x:g},{y:g}" for x, y in points),
                     stroke=edge, fill=fill, stroke_width=lw, stroke_linejoin="round")
        self.ax.add_patch(Polygon(points, closed=True, edgecolor=edge, facecolor=fill, linewidth=lw, joinstyle="round"))

    def line(self, name, points, color=MUTED, lw=1.1, arrow=False, dashed=False):
        attrs = {"points": " ".join(f"{x:g},{y:g}" for x, y in points), "fill": "none",
                 "stroke": color, "stroke_width": lw, "stroke_linecap": "round", "stroke_linejoin": "round"}
        if dashed:
            attrs["stroke_dasharray"] = "3 3"
        self.element("polyline", name, **attrs)
        self.ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=lw,
                     linestyle=(0, (3, 3)) if dashed else "-", solid_capstyle="round", solid_joinstyle="round")
        if arrow:
            (px, py), (x, y) = points[-2:]
            length = hypot(x - px, y - py)
            assert length > 0, name
            dx, dy = (x - px) / length, (y - py) / length
            base_x, base_y = x - 5.5 * dx, y - 5.5 * dy
            self.polygon(name + "-arrowhead", [(x, y), (base_x - 2.6 * dy, base_y + 2.6 * dx),
                                              (base_x + 2.6 * dy, base_y - 2.6 * dx)],
                         edge=color, fill=color, lw=0.3)

    def text(self, name, x, y, value, size=11.5, color=INK, bold=False, anchor="start", bounds=None):
        assert "\n" not in value, "Each text line must remain an independent editable SVG element"
        element = self.element("text", name, x=x, y=y, fill=color, font_size=size,
                               font_family=", ".join(plt.rcParams["font.family"]),
                               font_weight="bold" if bold else "normal", text_anchor=anchor)
        element.text = value
        artist = self.ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                              ha={"start": "left", "middle": "center", "end": "right"}[anchor], va="baseline")
        self.texts.append((name, artist, bounds))

    def node(self, name, x, y, width, height, lines, color=INK, fill="white", size=11.2):
        self.box(name + "-box", x, y, width, height, edge=color, fill=fill, radius=4)
        spacing = size + 3
        first = y + height / 2 + size * 0.34 - spacing * (len(lines) - 1) / 2
        for i, value in enumerate(lines):
            self.text(f"{name}-label-{i + 1}", x + width / 2, first + i * spacing, value,
                      size=size, color=color, anchor="middle", bounds=(x + 4, y + 2, width - 8, height - 4))

    def export(self, stem):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes = []
        for name, artist, bounds in self.texts:
            extent = artist.get_window_extent(renderer).transformed(self.ax.transData.inverted())
            x0, y0, x1, y1 = min(extent.x0, extent.x1), min(extent.y0, extent.y1), max(extent.x0, extent.x1), max(extent.y0, extent.y1)
            left, top, width, height = bounds or (6, 6, self.width - 12, self.height - 12)
            assert left - 0.5 <= x0 and x1 <= left + width + 0.5, (name, "horizontal overflow", (x0, x1), bounds)
            assert top - 0.5 <= y0 and y1 <= top + height + 0.5, (name, "vertical overflow", (y0, y1), bounds)
            for previous, (a, b, c, d) in boxes:
                assert min(x1, c) - max(x0, a) < 0.4 or min(y1, d) - max(y0, b) < 0.4, (name, "text overlap", previous)
            boxes.append((name, (x0, y0, x1, y1)))
        svg = ET.tostring(self.root, encoding="utf-8", xml_declaration=True)
        parsed = ET.fromstring(svg)
        assert not any(node.tag.split("}")[-1] in {"image", "use", "foreignObject", "script"} for node in parsed.iter())
        assert len(parsed.findall(f"{{{SVG_NS}}}text")) == len(self.texts)
        # The direct SVG is flat: every shape, connector, arrowhead and text has its own ID.
        for extension in ("svg", "pdf", "png"):
            path = FIGURES / f"{stem}.{extension}"
            temporary = path.with_suffix(f".{extension}.tmp")
            if extension == "svg":
                temporary.write_bytes(svg)
            else:
                metadata = {"Title": self.title}
                if extension == "pdf":
                    metadata.update({"Creator": "Matplotlib / Task3 Person2", "CreationDate": None, "ModDate": None})
                self.fig.savefig(temporary, format=extension, dpi=300, facecolor="white", metadata=metadata)
            temporary.replace(path)
            print(f"FIGURE {path} | {path.stat().st_size} bytes")
        png = (FIGURES / f"{stem}.png").read_bytes()
        assert struct.unpack(">II", png[16:24]) == (round(self.width * 300 / 72), round(self.height * 300 / 72))
        location = png.index(b"pHYs")
        x_dpi, y_dpi, units = struct.unpack(">IIB", png[location + 4:location + 13])
        assert units == 1 and abs(x_dpi * 0.0254 - 300) < 0.1 and abs(y_dpi * 0.0254 - 300) < 0.1
        pdf = (FIGURES / f"{stem}.pdf").read_bytes()
        assert b"/Subtype /Image" not in pdf and b"/FontFile2" in pdf
        print(f"EDITABLE {len(self.texts)} native text elements; {len(self.ids)} individually identified elements; PNG 300 DPI.")
        plt.close(self.fig)


def failure_patterns(cases, categories, provenance):
    title = "Failure Patterns in Critique-Based Answer Refinement"
    canvas = Canvas(756, 720, title,
                    "Four observed failure mechanisms in a two-by-two layout, with one successful correction control. "
                    "Cases illustrate refinement mechanisms using the formal string-match score. "
                    "Evidence is evaluated against the fixed retrieval documents.", provenance)
    canvas.text("title", 28, 32, title, size=19.4, bold=True)
    canvas.text("subtitle", 28, 55, "批判修正系统的四类典型失败模式与成功对照 · 2WikiMultiHopQA", size=12, color=MUTED)
    canvas.line("title-rule", [(28, 70), (728, 70)], color=BORDER, lw=0.8)

    specs = [
        ("a", "Retrieval Failure", (28, 86),
         ["固定 Top-10 缺少必要证据，", "后续生成依赖无文档支持的外部知识。"],
         [["Question", "+ Top-10"], ["必要证据", "缺失"], ["无依据补全", "错误传播"]]),
        ("b", "Evidence Misuse", (388, 86),
         ["相关文档已经出现，但发生实体混淆、", "错误证据归属或无依据推断。"],
         [["D6: June", "证据充分"], ["PPO: Bad", "改写为 July"], ["正确 → 错误", "有害修正"]]),
        ("c", "False Good", (28, 312),
         ["Critic 接受正式评分错误的答案，", "未能阻止错误回答被直接放行。"],
         [["错误答案", "British"], ["Critic", "Good"], ["停止", "保留错误"]]),
        ("d", "Ineffective Revision", (388, 312),
         ["反馈未改善答案，导致重复重写；", "也可能将原本正确的答案改错。"],
         [["Bad 反馈", "无新增证据"], ["Qwen 重写", "内容重复"], ["重复停止", "得分未改善"]]),
    ]
    for letter, category, (x, y), description, nodes in specs:
        sid = categories[category]
        case = cases[sid]
        results = {system: case["systems"][system]["result"] for system in SYSTEMS}
        if category == "Retrieval Failure":
            assert all(results[s]["stop_reason"] == "max_revisions" for s in ("sft", "ppo275"))
            observation = ["The Vortex：电影—导演—死亡日期链缺失。",
                           f"SFT / PPO：均达到 {results['sft']['revision_count']} 次修正上限。"]
        elif category == "Evidence Misuse":
            assert results["sft"]["correct"] and not results["ppo275"]["correct"]
            assert "21 June 1377" in case["example"]["ctxs"][5]["text"]
            revisions = [e for e in case["systems"]["ppo275"]["trajectory"]["events"] if e["stage"] == "revision"]
            assert "21 June 1377" in revisions[0]["response"]["text"]
            assert "21 July 1377" in revisions[1]["response"]["text"]
            observation = ["PPO 第 2 次修正：21 June → 21 July 1377。", "SFT 保留正确答案；PPO 最终错误。"]
        elif category == "False Good":
            assert all(results[s]["stop_reason"] == "good" and not results[s]["correct"] for s in ("sft", "ppo275"))
            assert all(results[s]["revision_count"] == 0 and results[s]["critique_count"] == 1 for s in ("sft", "ppo275"))
            assert results["baseline"]["final_answer"] == "British" and case["example"]["answers"] == ["American"]
            observation = [f"SFT / PPO：首轮 Good；{results['sft']['revision_count']} 次修正。", "参考 American；Top-10 未提供国籍证据。"]
        else:
            assert all(results[s]["stop_reason"] == "repeated_answer" for s in ("sft", "ppo275"))
            for system, first, second in (("sft", 1, 2), ("ppo275", 0, 1)):
                revisions = [e for e in case["systems"][system]["trajectory"]["events"] if e["stage"] == "revision"]
                assert revisions[first]["response"]["text"].strip() == revisions[second]["response"]["text"].strip()
                assert not results[system]["correct"]
            observation = ["SFT 第 2、3 次修正全文相同；", "PPO 第 1、2 次相同；均重复停止。"]
        canvas.box(f"{letter}-panel", x, y, 340, 210)
        canvas.box(f"{letter}-accent", x, y + 15, 3, 26, edge="none", fill=FAIL, radius=0)
        canvas.text(f"{letter}-letter", x + 16, y + 26, letter, size=11, color=FAIL, bold=True)
        canvas.text(f"{letter}-title", x + 36, y + 26, category, size=16.3, bold=True)
        for i, value in enumerate(description):
            canvas.text(f"{letter}-description-{i + 1}", x + 16, y + 49 + 16 * i, value, size=11.6)
        canvas.text(f"{letter}-mechanism", x + 16, y + 86, "失败机制", size=10.3, color=MUTED)
        for i, labels in enumerate(nodes):
            node_x = x + 16 + 110 * i
            canvas.node(f"{letter}-step-{i + 1}", node_x, y + 94, 88, 34, labels,
                        color=FAIL if i == 2 else MUTED, fill=FAIL_PALE if i == 2 else PALE, size=10.5)
            if i < 2:
                canvas.line(f"{letter}-step-link-{i + 1}", [(node_x + 92, y + 111), (node_x + 106, y + 111)],
                            color=FAIL if i == 1 else MUTED, arrow=True)
        canvas.text(f"{letter}-case-id", x + 16, y + 151, f"Case: {sid}", size=11.6, bold=True)
        for i, value in enumerate(observation):
            canvas.text(f"{letter}-observation-{i + 1}", x + 16, y + 172 + i * 17, value, size=11.2, color=MUTED)

    sid = categories["Success"]
    case = cases[sid]
    sft, ppo = (case["systems"][s]["result"] for s in ("sft", "ppo275"))
    assert not case["systems"]["baseline"]["result"]["correct"] and sft["correct"] and ppo["correct"]
    first_revision = next(e for e in case["systems"]["ppo275"]["trajectory"]["events"] if e["stage"] == "revision")
    first_answer = original.ev.parse_answer(first_revision["response"]["text"])[1]
    assert original.ev.score(first_answer, case["example"]["answers"])["relaxed_accuracy"]
    canvas.box("success-panel", 28, 540, 700, 130, edge=GREEN, fill=GREEN_PALE)
    canvas.text("success-title", 44, 563, "Successful Correction", size=16.3, color=GREEN, bold=True)
    canvas.text("success-case-id", 712, 562, f"Case: {sid}", size=11.6, color=GREEN, anchor="end", bold=True)
    canvas.text("success-description", 44, 583, "正确证据定位、针对性批判与准确修正共同恢复可核实的答案。", size=11.6)
    success_steps = [["证据定位", "D9/D10 关系 + D3/D5 日期"],
                     ["纠错反馈", "定位身份错误；反馈仍有瑕疵"],
                     ["准确修正", f"1822 → {sft['final_answer']}"]]
    for i, labels in enumerate(success_steps):
        x = 44 + i * 230
        canvas.node(f"success-step-{i + 1}", x, 596, 208, 36, labels, color=GREEN, size=10.8)
        if i < 2:
            canvas.line(f"success-link-{i + 1}", [(x + 212, 614), (x + 226, 614)], color=GREEN, arrow=True)
    canvas.text("success-rounds", 44, 654,
                f"SFT {sft['revision_count']} 次修正；PPO {ppo['revision_count']} 次修正（首次已正确，后续修正无得分收益）。",
                size=11.2, color=MUTED)
    canvas.text("evidence-note", 28, 691, "案例用于机制分析，答案按统一规则评分，证据依据固定检索文档。", size=10.4, color=MUTED)
    canvas.text("success-note", 28, 707, "D1–D10 表示固定检索文档的原始排序；单独记录证据引用与答案匹配。", size=10.4, color=MUTED)
    canvas.export("Failure_Patterns_Critique_Refinement")


def refinement_branch(canvas, system, x, title, model_lines, max_revisions, max_critiques):
    color, center = COLORS[system], x + 108
    canvas.box(f"{system}-panel", x, 316, 216, 366, edge=color)
    canvas.box(f"{system}-header-bg", x + 1, 317, 214, 35, edge="none",
               fill="#F0F6FB" if system == "sft" else "#FDF3EB", radius=4)
    canvas.text(f"{system}-title", x + 16, 340, title, size=14.8, bold=True, color=color)
    for i, value in enumerate(model_lines):
        canvas.text(f"{system}-model-{i + 1}", center, 371 + i * 17, value, size=12, anchor="middle")
    canvas.node(f"{system}-critic", x + 24, 405, 168, 38, ["LLaMA Critic"], color=color, size=12)
    canvas.line(f"{system}-critic-to-verdict", [(center, 443), (center, 456)], color=color, arrow=True)
    canvas.polygon(f"{system}-verdict-diamond", [(center, 456), (center + 46, 480), (center, 504), (center - 46, 480)],
                   edge=color, fill="white")
    canvas.text(f"{system}-verdict-label", center, 483.7, "Verdict", size=11, anchor="middle")
    canvas.line(f"{system}-good-to-final", [(center - 46, 480), (x + 20, 480), (x + 20, 641), (x + 27, 641)], color=color, arrow=True)
    canvas.text(f"{system}-good-label", x + 21, 469, "Good", size=11, bold=True, color=color)
    canvas.text(f"{system}-stop-label", x + 23, 506, "停止", size=10.5, color=color)
    canvas.line(f"{system}-bad-to-qwen", [(center, 504), (center, 541)], color=color, arrow=True)
    canvas.text(f"{system}-bad-label", center + 9, 524, "Bad", size=11, color=color, bold=True)
    canvas.text(f"{system}-feedback-label", center + 9, 537, "未达修正上限", size=9.7, color=MUTED)
    canvas.node(f"{system}-qwen-revision", center - 50, 541, 124, 43,
                ["Qwen 修正", "依据修改意见再答"], color=QWEN, fill=QWEN_PALE, size=11.1)
    canvas.line(f"{system}-return-to-critic", [(center + 74, 562.5), (x + 206, 562.5), (x + 206, 424), (x + 192, 424)],
                color=color, arrow=True)
    canvas.text(f"{system}-return-label", center + 26, 593, "未触发停止则再批判", size=9.8, color=MUTED, anchor="middle")
    canvas.text(f"{system}-limit-label", center, 612,
                f"最多 {max_revisions} 次修正 · {max_critiques} 次批判", size=10.7, anchor="middle", color=MUTED)
    canvas.line(f"{system}-other-stop-to-final", [(x + 192, 436), (x + 198, 436), (x + 198, 641), (x + 189, 641)],
                color=MUTED, arrow=True, dashed=True)
    canvas.line(f"{system}-repetition-to-stop", [(center + 74, 575), (x + 198, 575)], color=MUTED, dashed=True)
    canvas.node(f"{system}-final", x + 27, 623, 162, 36, ["Final Answer"], color=color, size=12)
    canvas.text(f"{system}-other-stop-label", x + 27, 674, "虚线：其他停止", size=9.5, color=MUTED)
    return center


def evaluation_architecture(metadata, provenance):
    canvas = Canvas(756, 930, "2WikiMultiHopQA Three-System Unified Evaluation Architecture",
                    "Top-down architecture: fixed question/documents, one Qwen initial-answer cache, parallel ordinary RAG, "
                    "SFT Critic and PPO Critic branches, and question-aligned offline evaluation. Qwen answers and revises; "
                    "LLaMA critiques. PPO updates only the Critic. The saved checkpoint-275 is from an incomplete training plan.", provenance)
    canvas.text("title", 28, 32, "2WikiMultiHopQA · Three-System Unified Evaluation", size=18.3, bold=True)
    canvas.text("subtitle", 28, 55, "固定文档 · 共享初始回答 · 统一批判修正控制 · 逐题对齐评测", size=12, color=MUTED)
    canvas.line("title-rule", [(28, 70), (728, 70)], color=BORDER, lw=0.8)
    canvas.text("input-layer", 28, 107, "01", size=11, color=MUTED, bold=True)
    canvas.node("input", 122, 86, 512, 58,
                ["Question + Fixed Top-10 Retrieved Documents", "三个系统使用相同的问题与固定文档"], size=13)
    canvas.line("input-to-qwen", [(378, 144), (378, 174)], color=QWEN, arrow=True)
    canvas.text("initial-layer", 28, 195, "02", size=11, color=MUTED, bold=True)
    canvas.box("shared-qwen-box", 100, 174, 556, 90, edge=QWEN, fill=QWEN_PALE)
    canvas.text("shared-qwen-model", 378, 199, metadata["qwen_model"].removeprefix("Qwen/"), size=16, bold=True, color=QWEN, anchor="middle")
    canvas.text("shared-qwen-role", 378, 219, "回答与修正模型 · 参数固定；PPO 不更新 Qwen", size=12, color=QWEN, anchor="middle")
    canvas.box("shared-cache-box", 120, 232, 516, 23, edge=QWEN, fill="white", radius=3, lw=0.8)
    canvas.text("shared-cache-label", 378, 248, "Initial Answer Cache · 三系统共用同一份初始回答缓存", size=11.9, bold=True, anchor="middle")
    canvas.line("shared-cache-to-fork", [(378, 264), (378, 292)], color=MUTED)
    canvas.line("shared-initial-bus", [(136, 292), (620, 292)], color=MUTED)
    canvas.text("parallel-layer", 28, 303, "03", size=11, color=MUTED, bold=True)
    for system, center in zip(SYSTEMS, (136, 378, 620)):
        canvas.line(f"shared-initial-to-{system}", [(center, 292), (center, 316)], color=COLORS[system], arrow=True)

    color = COLORS["baseline"]
    canvas.box("baseline-panel", 28, 316, 216, 366, edge=color)
    canvas.box("baseline-header-bg", 29, 317, 214, 35, edge="none", fill=PALE, radius=4)
    canvas.text("baseline-title", 44, 340, "A  Ordinary RAG", size=14.8, bold=True, color=INK)
    canvas.text("baseline-role", 136, 379, "直接输出共享初始答案", size=12, anchor="middle")
    canvas.node("baseline-initial-answer", 52, 405, 168, 44,
                ["Initial Answer", "不执行批判修正"], color=MUTED, fill=PALE, size=11.8)
    canvas.line("baseline-direct-output", [(136, 449), (136, 623)], color=color, arrow=True)
    canvas.text("baseline-no-critic", 148, 502, "No Critic", size=11, color=MUTED)
    canvas.text("baseline-no-revision", 148, 520, "No revision", size=11, color=MUTED)
    canvas.node("baseline-final", 55, 623, 162, 36, ["Final Answer"], color=MUTED, size=12)
    max_revisions, max_critiques = (metadata["settings"][key] for key in ("max_revisions", "max_critiques"))
    refinement_branch(canvas, "sft", 270, "B  SFT Critic", ["LLaMA-3.1-8B-Instruct", "+ SFT LoRA"], max_revisions, max_critiques)
    checkpoint = metadata["models"]["ppo275"]["checkpoint_rollout_batches"]
    refinement_branch(canvas, "ppo275", 512, "C  PPO Critic", ["Merged SFT Backbone", f"+ PPO Checkpoint-{checkpoint}"], max_revisions, max_critiques)

    # Limits are enforced before another revision; repetition/invalid output can stop earlier.
    for system, center in zip(SYSTEMS, (136, 378, 620)):
        canvas.line(f"{system}-output-to-bus", [(center, 659), (center, 682), (center, 720)], color=COLORS[system])
    canvas.line("evaluation-merge-bus", [(136, 720), (620, 720)], color=MUTED)
    canvas.line("bus-to-evaluation", [(378, 720), (378, 746)], color=MUTED, arrow=True)
    canvas.text("evaluation-layer", 28, 773, "04", size=11, color=MUTED, bold=True)
    canvas.box("evaluation-box", 80, 746, 596, 98, edge=INK, fill=PALE)
    canvas.text("evaluation-title", 378, 771, "Unified Evaluation · 统一评测", size=16, anchor="middle", bold=True)
    canvas.text("evaluation-samples", 378, 792, f"{metadata['n']} Questions · labeled test_eval", size=12.5, anchor="middle")
    canvas.text("evaluation-metrics-1", 378, 812, "Accuracy · Exact Match · Average Revisions", size=12, anchor="middle")
    canvas.text("evaluation-metrics-2", 378, 831, "Stopping Reason · Inference Time", size=12, anchor="middle")
    ppo = metadata["models"]["ppo275"]
    canvas.text("ppo-scope-note", 28, 868,
                f"PPO 仅优化 Critic。Checkpoint-{checkpoint}：{checkpoint} rollout batches / {ppo['training_steps']} 次优化更新；训练计划未完成。",
                size=11.2, color=COLORS["ppo275"], bold=True)
    canvas.text("stopping-note", 28, 886, "停止条件：Good / Repeated Answer / Max Revisions / Invalid Critic Output；答案另行评分。", size=10.6, color=MUTED)
    canvas.text("scoring-note", 28, 903, f"Accuracy：{metadata['scoring_standard']}；参考答案只用于评测，不输入生成或批判模型。", size=10.6, color=MUTED)
    canvas.text("timing-note", 28, 920, "时间为历史初始请求与后处理组合估计；RAG 初始请求耗时单列。", size=10.6, color=MUTED)
    canvas.export("Three_System_Unified_Evaluation_Architecture")


def main():
    cases, categories, metadata = load_evidence()
    family = choose_font()
    cjk = next(name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC")
               if any(font.name == name for font in font_manager.fontManager.ttflist))
    assert FIGURES.resolve().is_relative_to(WORK.resolve())
    FIGURES.mkdir(exist_ok=True)
    provenance = {
        "source_archive": ARCHIVE.name,
        "source_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "case_materials": "cases/casebook.md; cases/case_comparison.csv; five original case JSONs",
        "question_ids": list(CASE_IDS),
        "architecture_source": "task3_person1_handoff/metadata/experiment.json; code/evaluate.py",
        "description": "Mechanism schematic, not a model execution or training result; no external facts added.",
    }
    with plt.rc_context({"font.family": [family, cjk, "DejaVu Sans"], "font.size": 11.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "figure.facecolor": "white", "axes.facecolor": "white"}):
        failure_patterns(cases, categories, provenance)
        evaluation_architecture(metadata, provenance)
    print(f"FONTS {family}; {cjk}. CPU/offline only. Existing experimental tables, figures and source results are untouched.")


if __name__ == "__main__":
    main()
