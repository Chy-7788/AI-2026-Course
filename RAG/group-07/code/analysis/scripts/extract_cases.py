"""Export the five specified stage-four cases, detailed casebook and comparison CSV.

Reuses person one's inspect_case.main/find and preserves all original JSON fields.
Selected cases illustrate the observed refinement mechanisms.
"""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from analyze_results import ARCHIVE, WORK, SYSTEMS, original
import inspect_case as original_inspector

CASE_IDS = (
    "train_139713", "train_14242", "train_4485", "train_20297", "train_10403",
)
CASE_NOTES = {
    "train_139713": [
        "成功纠错：父亲身份消歧与出生日期连接",
        [
            1,
            5,
            9
        ],
        {
            "role": "success",
            "category": "Success",
            "secondary": "",
            "gold_status": "consistent_and_supported",
            "reference_support": "supported",
            "gold_review": "标准答案与 gold_rationale 的最终结论均为 October 31, 1801；父子关系由 D9/D10 核实，出生日期由 D3/D5 核实，未发现相反的答案结论。这里采用原始文档支持结论。",
            "doc_notes": [
                "Theodore William Dwight 的 1822 年与 cousin 关系；非目标父亲，是初始身份混淆来源。",
                "同一非目标人物的父祖关系，不能替代 Theodore Dwight Woolsey。",
                "直接给出父亲 Theodore Dwight Woolsey 的出生日期。",
                "Theodore Winthrop 与 Woolsey 家族的旁系关系，不能回答目标日期。",
                "直接给出 Theodore Dwight Woolsey 生于 October 31, 1801。",
                "Theodore Salisbury Woolsey Jr. 的生活及家庭，非所问父亲。",
                "Jr. 的父亲和祖父关系，可辅助消除代际混淆。",
                "同上，可辅助核实三代人物。",
                "明确被问者是 Theodore Dwight Woolsey 的儿子，是关系证据。",
                "再次给出该父子关系，不直接给父亲的出生日期。"
            ],
            "evidence": "所需两跳链完整：Theodore Salisbury Woolsey → father Theodore Dwight Woolsey（D9/D10）→ October 31, 1801（D3/D5）。缺失的不是检索证据，而是初始回答的身份及代际连接。Theodore William Dwight、Theodore Dwight Woolsey 与同名 Jr. 不能混同。",
            "initial": "初始最终答案 1822 的正式 Accuracy 与 EM 均为 0。正文先识别出正确父亲，随后把 D1 的 Theodore William Dwight 错认成祖父，并将他的 1822 年移作父亲出生年。这违背 D1 的 cousin 关系及 D5 的直接日期，属于可定位的证据误用，不是必要证据未召回。",
            "sft": "第 0 轮 Bad 的拒绝方向合理，但反馈先把被问者本人生日 October 22, 1852 称为正确答案，又声称文档没有父亲出生日期，均不准确；后半段则给出正确的 October 31, 1801。第 1 次修正采用该日期，下一轮 Good 停止。最终答案可由 D5 核实，但修正正文把父亲日期同时归给 D10，仍有局部引证不精确；不能因最终得分正确就认定每条批判及引用正确。",
            "ppo275": "第 0 轮 Bad 同样混写 1852 与父亲的 1801，但指出 D5。第 1 次修正已经使用 D9/D10 的父子关系和 D5 的日期完成正确链条；第 1 轮仍被判 Bad，反馈继续把 1852 称为正确答案，是对已正确且有依据回答的无效拒绝。第 2 次修正保留 October 31, 1801，第 2 轮才输出 Good。相比 SFT 多一次修正与批判，无额外题级得分收益，最终未被改错。",
            "improvements": "该例单列为成功纠错：最终答案及可核实的两跳链得到恢复。残余问题包括近名实体/代际混淆、批判内部矛盾和不必要继续修正。改进方向是显式维护被问者—father—日期的关系约束，核对批判所称正确答案与引文的一致性，并让已有完整证据链的正确回答及时停止。这些方向未在本阶段实施或验证。"
        }
    ],
    "train_14242": [
        "检索证据缺失：戏剧、剧情词与目标电影混淆",
        [
            6,
            9,
            10
        ],
        {
            "role": "failure",
            "category": "Retrieval Failure",
            "secondary": "Evidence Misuse;Ineffective Revision",
            "gold_status": "conclusion_consistent_but_source_claims_unverified",
            "reference_support": "insufficient",
            "gold_review": "标准答案 18 February 1958 与 gold_rationale 最后的 February 18, 1958 是同一天，未出现相反的答案结论。但 rationale 声称外部搜索及 Ethel Clayton 为目标导演，没有交付文档支持；D6 实际为 theater 巡演语境，也不是其所称电影证据。本文不把这些陈述当作真实搜索或已核实事实。本例仅用于固定 Top-10 证据缺失和反馈传播的机制分析，不直接用于证明真实导演及死亡日期。",
            "doc_notes": [
                "另一部 Superman 纪录片及其导演，不能连接目标电影和死亡日期。",
                "Pat Murphy 生平，没有目标 The Vortex 的身份链。",
                "Zoom 剧情中的 vortex 是现象，不是目标影片身份。",
                "Mission to Mars 的 Martian vortex 特效，不能支持所问日期。",
                "另一部短片及 Jan Švankmajer，非目标影片链。",
                "Rose Hobart 在 theater 与 Noël Coward 巡演 The Vortex；未写目标电影导演或死亡日期。",
                "Blind Date (2007) 与 Stanley Tucci、Theo van Gogh，非目标影片。",
                "同上，不能回答目标导演日期。",
                "Blind Date (1959) 的 Joseph Losey，非 The Vortex，亦未给死亡日期。",
                "另一影片叙事中的 The Equestrian Vortex，不能直接当作目标 The Vortex。"
            ],
            "evidence": "十篇材料均未形成目标影片 → 导演 → 死亡日期链。D6 属戏剧巡演，D3 是 Zoom 的情节词，D10 是另一影片叙事中的 The Equestrian Vortex。标准参考日期与输出 25 March 1973 都不能从这些片段独立证明。Retrieval Failure 在此只指交付固定 Top-10 的证据不足，不外推整个语料库召回能力；也不以 gold_rationale 的未证实外部叙述补齐缺口。",
            "initial": "初始最终答案 Not provided 的正式两项评分均为 0。正文已区分 Zoom 中的 vortex 与目标片名，并指出缺少导演及死亡日期；在固定证据范围内拒绝给出确定日期有其依据。但关于可能是短片或大片片段的猜测也无直接支持，不能升格为事实。正式失分与证据约束下的拒答需分开表述。",
            "sft": "第 0 轮 Bad 提及不相关的 Blind Date 导演 Joseph Losey，并补入文档未载的 July 23, 2005；第 1 次修正仍为 Not provided。第 1 轮改把 D6 的巡演人物 Noël Coward 当成目标导演并给出 25 March 1973，第 2 次修正跟随该日期。第 2、3 轮继续 Bad 且要求相同日期，第 3 次修正无实质改善，最后 max_revisions。批判没有引入有效新文档，反而把人物关联和日期猜测变成确定陈述。",
            "ppo275": "第 0 轮即从 D6 推断 Noël Coward 为目标电影导演并给出 25 March 1973；第 1 次修正误称 D6 载有该日期。后续持续 Bad 并要求同一结论，第 2 次修正继续混同戏剧和电影；第 3 次最后承认日期来自 Critic feedback，仍将反馈当成答案来源。第 3 轮 Bad 后 max_revisions。相比 SFT，更早采用无依据日期；两个最终得分均为 0，均无 Good 停止。",
            "improvements": "主要问题是固定检索材料缺少必要身份和日期证据；次要问题是作品类型/同名消歧失败，以及批判意见被当作事实来源传播。改进方向是区分戏剧与电影，补取目标电影导演及传记片段，并要求每个日期指向实际证据；证据不足时显式拒答或请求补充检索，不靠循环重写生成确定日期。本阶段没有实施补检索、新推理或外部事实核实。"
        }
    ],
    "train_4485": [
        "PPO 证据误用与过度修正：June 被改成无依据的 July",
        [
            6,
            7,
            10
        ],
        {
            "role": "failure",
            "category": "Evidence Misuse",
            "secondary": "Ineffective Revision",
            "gold_status": "conclusion_consistent_citation_number_error",
            "reference_support": "supported",
            "gold_review": "标准答案与 gold_rationale 的最终结论均为 21 June 1377，未出现相反的答案结论。但 rationale 引用编号错置：它把确切日期归给 D7，并称 D6 不含日期；实际 D6 明确写出该日期，D7 主要提供父女关系及 Isabella 本人生卒。本文不采用其错误引证，以 D6 与 D7/D10 原文核实结论。",
            "doc_notes": [
                "Isabel de Forz / Countess of Devon，非 Bedford 目标人物。",
                "Countess of Menteith，非目标人物。",
                "目标人物的婚约及父亲资助，未给父亲死亡日期。",
                "Countess of Lennox 及其家庭，非目标人物。",
                "目标人物婚约经历，未给父亲死亡日期。",
                "直接写父亲 died on 21 June 1377，是明确的日期证据。",
                "明确父亲是 Edward III；Isabella 本人生卒为 16 June 1332 – c. April 1379，未给 21 July 1377。",
                "Countess of Lennox，非目标人物。",
                "丈夫封爵及迁居，未给父亲死亡日期。",
                "再次明确 Isabella 是 Edward III 的女儿，可与 D6 连接。"
            ],
            "evidence": "D7/D10 确认问题中的 Isabella 的父亲为 Edward III，D6 明确写她在父亲身边、父亲死于 21 June 1377。现有证据完整，无需借近名 Isabella 或本人死亡日期推断。D7 不含 21 July 1377，且记本人约于 April 1379 去世，不能支持后续把她和父亲死亡事件等同的推断。",
            "initial": "初始正文正确引用 D6 的日期与 D7/D10 的父女关系，最终 21 June 1377 的正式 Accuracy 和 EM 均为 1。当前片段能直接支持这一正确初始答案，不能把它描述为缺证据的猜中。",
            "sft": "唯一的第 0 轮批判为 Good，未修正并保留 21 June 1377。该停止方向与 D6 的直接证据相符。此例中 SFT 是保留正确初始回答，并未进行纠错。",
            "ppo275": "第 0 轮 Bad 仍认可 21 June 1377，却要求补上初始正文已经写出的 D6 依据；第 1 次修正仅重述正确日期。关键转折在第 1 轮批判：它无引文宣称应为 21 July 1377，第 2 次修正因而改错。正文同时承认 D6 写 June，又虚称 D7 给出 July，并把女儿和父亲死亡事件混同。第 2 轮继续用 D7 作错误依据，第 3 次修正强化相同答案；最后第 3 轮仍为 Bad，因 max_revisions 停止。此例没有 Good 或 repeated_answer 停止，不能归为 False Good。",
            "improvements": "主要机制是对直接受支持的正确日期做无依据月份替换，伴随错误归因、实体事件混淆及有害修正。应核对每次日期更改的原文出处，分开维护父亲与女儿的事件；更改已有受支持答案需要实际且一致的新证据。持续要求与引文冲突的修改时，可考虑保留或回退最近受支持版本。上述内容用于后续改进实验设计。"
        }
    ],
    "train_20297": [
        "错误 Good 停止：国籍证据缺口被常识断言掩盖",
        [
            5,
            8,
            9
        ],
        {
            "role": "failure",
            "category": "False Good",
            "secondary": "Retrieval Failure;Evidence Misuse",
            "gold_status": "conclusion_consistent_but_nationality_unverified",
            "reference_support": "insufficient",
            "gold_review": "标准答案和 gold_rationale 结论均为 American，未出现相反结论。但 rationale 把导演国籍作为已知事实补入，Top-10 只支持影片—Richard Lester 关系，未直接提供其国籍。本文不声称 American 已获文档独立验证；False Good 依正式评分定义，同时说明证据边界。",
            "doc_notes": [
                "Musketeers 系列和 Richard Lester 的导演关系，未给国籍。",
                "同一导演关联及影评，未给国籍。",
                "两片拆分和演员合同争议，非导演国籍证据。",
                "Simon Ward 的出演经历与 Lester 国籍属于不同事实项。",
                "Richard Lester 的作品经历，未给国籍。",
                "Lester 与 Superman II 等作品的导演关系，未给国籍。",
                "Faye Dunaway 的角色及作品，未给 Lester 国籍。",
                "American 修饰另一历史电影 The Hawaiians，不是 Lester 的国籍。",
                "目标影片与 Richard Lester 的关系，未给国籍。",
                "同上，未闭合导演—国籍这一跳。"
            ],
            "evidence": "多个片段能把目标影片与 Richard Lester 相连，但导演国籍这一跳缺失。D8 的 American 指向 The Hawaiians，不能因 has_answer 或关键词出现就移接到导演国籍。当前标准参考 American 的独立文档核实仍为证据不足。",
            "initial": "初始最终答案 British 按正式 Accuracy 与 EM 均为 0。正文承认没有显式国籍证据，却以 Richard Lester is known to be British 的常识断言给出确定回答。可确认的是断言未获当前片段支持且与正式参考不符；本文不自行补写真实国籍或国籍变迁。",
            "sft": "只有第 0 轮批判，全文为 [Good]；随后零次修正保留 British。按正式标记构成 Good 且最终错误；对要求答案及实质推理均有依据的 Critic 任务，也没有消除候选正文承认的缺证据问题。不存在可以自行补写的后续批判或修正。",
            "ppo275": "与 SFT 相同，第 0 轮直接 [Good]，零次修正保留 British，同样构成正式 False Good。轨迹中没有可观察的停止行为差异，不能根据模型名称推测谁做了更深入核验。本例是错误接受，不是修正次数上限或重复回答。",
            "improvements": "主要失败为 Critic 接受与正式参考不符、且国籍缺少当前文档支持的确定回答；另有检索缺口与用常识替代引文的行为。改进方向是分别核对影片—导演、导演—国籍两跳，要求 Good 的支持片段属于同一实体；缺失一跳时明确标注证据不足，并在未来针对缺口补检索。不将缺少国籍引文解释成已证明相反国籍。"
        }
    ],
    "train_10403": [
        "重复修正无效：配偶证据缺失与问题时间条件漂移",
        [
            5,
            6,
            9
        ],
        {
            "role": "failure",
            "category": "Ineffective Revision",
            "secondary": "Retrieval Failure;Evidence Misuse",
            "gold_status": "conclusion_consistent_but_spouse_unverified",
            "reference_support": "insufficient",
            "gold_review": "标准答案与 gold_rationale 的最终姓名均为 David Furnish，未出现相反结论。rationale 明确使用文档外知识，Top-10 未提供该配偶关系；其婚姻年份、家庭叙述及模型给出的其他配偶关系均不当成已验证事实。本例仅以原文讨论固定证据缺失、反复重写和正式评分，不独立核实婚姻史。",
            "doc_notes": [
                "目标歌曲与 Elton John 专辑和录音的关系，未给配偶。",
                "Linkin Park 的 Burn It Down，非目标歌曲。",
                "建筑 widow's walk 中的 spouses，不是目标歌手的配偶证据。",
                "Elton John 另一首歌曲及演出背景，未给配偶。",
                "演唱会翻唱者 Bruce Hornsby，不能替代目标歌手；未给配偶。",
                "明确 Burn Down the Mission performed by Elton John，支持第一跳；未给配偶。",
                "Ricki-Lee Coulter 的 Burn It Down，非目标歌曲。",
                "Laura Nyro 对 Elton John 作品的影响，未给配偶。",
                "目标歌曲属于 Elton John 专辑，支持第一跳，未给配偶。",
                "歌曲结构及演出经历，未给配偶。"
            ],
            "evidence": "D6 直接给出演唱者 Elton John，D9 也提供专辑关系，第一跳可验证；第二跳配偶缺失。D5 的同曲翻唱者、D3 的 spouses 字样不能补齐该关系。题目未限定在 1970 年录音或发行时的配偶，生成过程中加入此时间条件没有问题或文档依据。",
            "initial": "初始最终答案 Not provided 的正式两项评分均为 0。承认配偶证据缺失符合材料，但正文还加入 Renate Blauel、1994 的未证实婚姻叙述，并按录音年份改写问题时间条件。这些姓名和年份仅作为生成内容记录，不作为外部已核实事实。",
            "sft": "第 0 轮 Bad 一面说文档无答案，一面从外部知识引入 Renate Blauel；第 1 次修正仍为 Not provided。第 1 轮再把 first wife 当成所问 spouse，第 2 次修正改为 Renate Blauel。第 2 轮继续给出无文档支持的发行时配偶断言，第 3 次修正与第 2 次正文逐字相同，触发 repeated_answer。三次修正没有获得正式正确答案，批判也未提供新增证据，反而混用未指定时间和第一任配偶关系。",
            "ppo275": "两轮批判都以外部知识提出 Renate Blauel；两次 Qwen 修正全文相同，仍用发行前未婚的生成式推断结束为 Not provided，第 2 次后 repeated_answer 停止。相比 SFT 修正更少，但最终答案未改变且仍失分，不能将次数较少直接解释为纠错更好。两者都未输出 Good，也不是从正式正确初始答案改错，而是无效修正及重复终止。",
            "improvements": "固定证据未补充时，重写无法补齐配偶关系，且反馈和回答发生时间/关系约束漂移。应保留问题的 spouse 关系，避免擅自改为发行时配偶或 first wife，并要求反馈给出实际关系证据。循环控制可同时核对答案及实质证据是否进展，而不是仅看措辞变化；拒答与补检索策略需未来单独评价。本阶段未运行新的检索、推理或训练。"
        }
    ]
}


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def validate_case(case, sid):
    example, cache = case["example"], case["initial_cache"]
    base = case["systems"]["baseline"]["result"]
    assert case["question_id"] == example["sample_id"] == cache["id"] == sid
    assert isinstance(sid, str) and example["split"] == cache["split"] == "test_eval"
    docs = example["ctxs"]
    assert len(docs) == 10 and [doc["rank"] for doc in docs] == list(range(1, 11))
    assert all(isinstance(doc["doc_id"], str) and doc["doc_id"] for doc in docs)
    assert len(CASE_NOTES[sid][2]["doc_notes"]) == len(docs)
    assert all(isinstance(answer, str) for answer in example["answers"])
    assert cache["ground_truth"]["answers"] == example["answers"]
    assert cache["initial_response"]["raw_output"].strip() == base["initial_response"]
    for system in SYSTEMS:
        item = case["systems"][system]
        row, events = item["result"], item["trajectory"]["events"]
        assert row["question_id"] == item["trajectory"]["question_id"] == sid
        assert row["references"] == example["answers"]
        assert row["initial_response"] == base["initial_response"]
        assert row["scoring_standard"] == "relaxed_substring_yesno_v1"
        assert type(row["correct"]) is bool and type(row["exact_match"]) is bool
        _, answer, _ = original.ev.parse_answer(row["final_response"])
        score = original.ev.score(answer, row["references"])
        assert answer == row["final_answer"]
        assert row["correct"] == (row["status"] == "success" and score["relaxed_accuracy"])
        assert row["exact_match"] == (row["status"] == "success" and score["exact_match"])
        critiques = [event for event in events if event["stage"] == "critique"]
        revisions = [event for event in events if event["stage"] == "revision"]
        assert len(critiques) == row["critique_count"]
        assert len(revisions) == row["revision_count"]
        assert all(isinstance(event["response"]["text"], str) for event in critiques + revisions)
        if row["stop_reason"] == "repeated_answer":
            previous = [row["initial_response"].strip()] + [
                event["response"]["text"].strip() for event in revisions[:-1]]
            assert revisions[-1]["response"]["text"].strip() in previous


def quote(text):
    return "\n".join("> " + line for line in text.splitlines())


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|"*len(headers)]
    lines += ["| " + " | ".join(cell(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def trajectory(case, system, interpretation):
    paragraphs = [interpretation]
    for index, event in enumerate(case["systems"][system]["trajectory"]["events"]):
        if event["stage"] not in {"critique", "revision"}:
            continue
        kind = "批判" if event["stage"] == "critique" else "Qwen 修正回答"
        verdict = f"，verdict={event['verdict']}" if event["stage"] == "critique" else ""
        paragraphs += [
            f"##### 第 {event['revision']} 轮{kind}{verdict}",
            f"原始字段：systems.{system}.trajectory.events[{index}].response.text；以下为完整响应正文。",
            quote(event["response"]["text"]),
        ]
        if event["stage"] == "revision":
            _, answer, _ = original.ev.parse_answer(event["response"]["text"])
            paragraphs.append("本轮按正式解析器提取的最终答案：" + answer)
    if not any(event["stage"] == "revision" for event in case["systems"][system]["trajectory"]["events"]):
        paragraphs.append("该系统未执行 Qwen 修正，没有缺省或自行补写的修正轮次。")
    return paragraphs


def write_casebook(output, cases):
    paragraphs = [
        "# 2WikiMultiHopQA 成功与失败案例分析：指定五例",
        "本案例集只分析指定的五个 question_id，成功案例与失败案例分开组织。目的性选例用于说明可观察机制，不用于估计总体发生率；总体指标仍以正式 2691 题为准。正式 Accuracy 沿用 relaxed_substring_yesno_v1，EM 沿用正式严格匹配，不使用训练奖励代替正确性。Good 与 status=success 都不等同于答案正确。",
        "材料来自人员一正式包的 eval_2691.jsonl、qwen_initial_2691.jsonl、三系统 results 与 traces，并复用其 inspect_case.py 提取。每例 JSON 保留十篇完整文档、doc_id、初始缓存及全部请求/响应事件；本文列出完整初始回答及每轮批判、修正响应，不截断影响结论的轮次。事件索引及批判轮次从 0 开始，修正次数从 1 开始。",
        "标准答案和 gold_rationale 的结论、实际引用来源及证据充分性分别说明。gold_rationale 中自称搜索或使用外部知识的文字不被当作本阶段实施过的检索，也不自动视为已核实事实。若答案结论与 rationale 存在相反的逻辑结论，不直接据其构造正式事实案例；对引证错位以原文核实，对缺乏文档支持的参考事实明确保留证据不足。",
        "四类失败的口径：Retrieval Failure 指当前固定 Top-10 缺少必要支持；Evidence Misuse 指错误引用、实体/关系错配或无依据推断；False Good 指 good 停止且按正式标记最终错误；Ineffective Revision 指修正无有效得分改善，或破坏原先受支持的正确答案。同一失败可有次要机制，但不根据模型名称或最终分数单独归因。",
        "可重复生成脚本：[extract_cases.py](../scripts/extract_cases.py)。关键指标：[case_comparison.csv](case_comparison.csv)。其余已有案例 JSON 仅作保留材料，不进入本书或对照表。",
        "## 一、成功纠错案例",
    ]
    for number, sid in enumerate(CASE_IDS, 1):
        if number == 2:
            paragraphs.append("## 二、失败案例")
        case = cases[sid]
        title, ranks, notes = CASE_NOTES[sid]
        base = case["systems"]["baseline"]["result"]
        paragraphs += [
            f"### 案例 {number}：{title}（{sid}）",
            f"完整原始材料：[{sid}.json]({sid}.json)。",
            "#### A. 问题背景与标准答案",
            "**原始问题：** " + case["example"]["question"],
            "**标准答案（正式 references）：** " + json.dumps(case["example"]["answers"], ensure_ascii=False),
            "**标准答案与 gold_rationale 的关系：** " + notes["gold_review"],
            "**原始 gold_rationale（生成内容，事实效力按上述边界处理）：**",
            quote(case["example"]["rationale"]),
            "#### B. 检索证据分析",
        ]
        paragraphs.append(markdown_table(
            ["文档编号", "doc_id", "原始标题", "对本问题的实际证据作用"],
            [[f"Document {doc['rank']}", doc["doc_id"], doc["title"], notes["doc_notes"][doc["rank"]-1]]
             for doc in case["example"]["ctxs"]]))
        paragraphs.append(notes["evidence"])
        for rank in ranks:
            doc = next(doc for doc in case["example"]["ctxs"] if doc["rank"] == rank)
            paragraphs += [f"**关键原文：Document {rank}，doc_id={doc['doc_id']}，{doc['title']}**",
                           quote(doc["text"])]
        paragraphs += [
            "#### C. 初始回答分析",
            f"初始正式 Accuracy={int(base['correct'])}，EM={int(base['exact_match'])}；原始字段为 initial_cache.initial_response.raw_output。",
            quote(case["initial_cache"]["initial_response"]["raw_output"]),
            notes["initial"],
            "#### D. SFT Critic 分析",
        ]
        paragraphs.extend(trajectory(case, "sft", notes["sft"]))
        paragraphs.append("#### E. PPO Critic 分析")
        paragraphs.extend(trajectory(case, "ppo275", notes["ppo275"]))
        paragraphs.append("#### F. 最终结果")
        rows = []
        for system in SYSTEMS:
            row = case["systems"][system]["result"]
            rows.append([system, row["final_answer"], int(row["correct"]), int(row["exact_match"]),
                         row["revision_count"], row["critique_count"], row["stop_reason"], row["status"]])
        paragraphs.append(markdown_table(
            ["系统", "最终答案", "Accuracy (0/1)", "EM (0/1)", "修正次数", "批判次数", "停止原因", "状态"], rows))
        for system in ("sft", "ppo275"):
            sequence = [base["initial_answer"]]
            sequence += [original.ev.parse_answer(event["response"]["text"])[1]
                         for event in case["systems"][system]["trajectory"]["events"] if event["stage"] == "revision"]
            paragraphs.append(f"**{system} 答案变化链：** " + " → ".join(sequence))
        paragraphs += [
            "#### G. 原因归纳与改进方向",
            f"主类别：{notes['category']}；次要机制：" + (notes["secondary"] or "成功案例单列，不计入失败类别。"),
            notes["improvements"],
        ]
    path = output / "casebook.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"CASEBOOK {path}")


def write_comparison(output, cases):
    rows = []
    for sid in CASE_IDS:
        case = cases[sid]
        notes = CASE_NOTES[sid][2]
        base = case["systems"]["baseline"]["result"]
        row = {
            "question_id": sid,
            "case_role": notes["role"],
            "primary_category": notes["category"],
            "secondary_categories": notes["secondary"],
            "question": case["example"]["question"],
            "references": json.dumps(case["example"]["answers"], ensure_ascii=False),
            "gold_rationale_relation": notes["gold_status"],
            "reference_support_in_top10": notes["reference_support"],
            "document_count": len(case["example"]["ctxs"]),
            "document_id_map": json.dumps([{"document": doc["rank"], "doc_id": doc["doc_id"], "title": doc["title"]}
                                           for doc in case["example"]["ctxs"]], ensure_ascii=False),
            "initial_answer": base["initial_answer"],
            "initial_accuracy": int(base["correct"]),
            "initial_em": int(base["exact_match"]),
            "scoring_standard": base["scoring_standard"],
            "raw_json_file": f"{sid}.json",
        }
        for system in SYSTEMS:
            item = case["systems"][system]
            result = item["result"]
            row.update({
                f"{system}_final_answer": result["final_answer"],
                f"{system}_accuracy": int(result["correct"]),
                f"{system}_em": int(result["exact_match"]),
                f"{system}_revision_count": result["revision_count"],
                f"{system}_critique_count": result["critique_count"],
                f"{system}_stop_reason": result["stop_reason"],
                f"{system}_status": result["status"],
                f"{system}_false_good": int(result["stop_reason"] == "good" and not result["correct"]),
                f"{system}_damaged": int(base["correct"] and not result["correct"]),
                f"{system}_accuracy_change": int(result["correct"])-int(base["correct"]),
                f"{system}_trace_event_count": len(item["trajectory"]["events"]),
            })
        rows.append(row)
    path = output / "case_comparison.csv"
    temporary = path.with_suffix(".csv.tmp")
    original.csv_file(temporary, rows)
    temporary.replace(path)
    print(f"COMPARISON {path} | rows={len(rows)}")


def main():
    selected = set(CASE_IDS)
    cases = {}
    assert selected == set(CASE_NOTES)
    assert len(selected) == len(CASE_IDS) and all(isinstance(sid, str) for sid in selected)
    output = (WORK / "cases").resolve()
    assert output.is_relative_to(WORK)
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="task3_recorded_cases_") as temporary, ZipFile(ARCHIVE, "r") as archive:
        root = Path(temporary)
        probe = root / "id_self_check.jsonl"
        probe.write_text('{"question_id":"0001"}\n{"question_id":"1"}\n', encoding="utf-8")
        assert original_inspector.find(probe, "0001")["question_id"] == "0001"
        assert original_inspector.find(probe, "1")["question_id"] == "1"
        members = [("data/eval_2691.jsonl", "sample_id"), ("data/qwen_initial_2691.jsonl", "id")]
        members += [(f"results/systems/{system}/results.jsonl", "question_id") for system in SYSTEMS]
        members += [(f"traces/{system}.jsonl", "question_id") for system in SYSTEMS]
        # Stage complete selected lines once; the original finder requires filesystem paths.
        for member, key in members:
            target = root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            found = set()
            with archive.open("task3_person1_handoff/" + member) as source, target.open("wb") as destination:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sid = row[key]
                    assert isinstance(sid, str)
                    if sid in selected:
                        assert sid not in found, (member, sid)
                        destination.write(line if line.endswith(b"\n") else line + b"\n")
                        found.add(sid)
            assert found == selected, (member, selected-found)
        old_root, old_arguments = original_inspector.ROOT, sys.argv
        try:
            original_inspector.ROOT = root
            for sid in CASE_IDS:
                path = output / f"{sid}.json"
                sys.argv = ["inspect_case.py", "--id", sid, "--output", str(path)]
                with redirect_stdout(io.StringIO()):
                    original_inspector.main()
                case = json.loads(path.read_text(encoding="utf-8"))
                assert case["question_id"] == case["example"]["sample_id"] == case["initial_cache"]["id"] == sid
                validate_case(case, sid)
                cases[sid] = case
                for system in SYSTEMS:
                    item = case["systems"][system]
                    assert item["result"]["question_id"] == item["trajectory"]["question_id"] == sid
                    assert item["trajectory"]["events"]
                    assert all(event["question_id"] == sid for event in item["trajectory"]["events"])
                print(f"CASE {path} | documents={len(case['example']['ctxs'])} | "
                      + ", ".join(f"{s}: {len(case['systems'][s]['trajectory']['events'])} events" for s in SYSTEMS))
        finally:
            original_inspector.ROOT, sys.argv = old_root, old_arguments
    print("Complete original documents, cache, results, request messages and response events were preserved.")
    write_casebook(output, cases)
    write_comparison(output, cases)


if __name__ == "__main__":
    main()
