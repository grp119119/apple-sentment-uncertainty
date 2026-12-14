"""Build Stage-3 Pending Researcher-Preset Context Mapping Table (V2, 0 LLM calls).

Revisions applied per user methodological review:
  1. Main 31-clip matrix (31 x 4 = 124 scenarios) uniformly uses `user_initiated = True`
     (C16-C24 monologue_style NO LONGER mapped to user_initiated=False).
     Adds 3 strictly paired `WAIT`-branch duplicate probes (C04, C16, C25 x 4 = 12 scenarios)
     flipping ONLY `user_initiated: True -> False` while holding video, perception, user_need,
     and all other context fields 100% identical.
  2. Explicitly marks privacy=private, receptive=True, time_pressure=low,
     safety_allows_intervention=True, interaction_stage=exploring, history=empty,
     user_initiated, and user_need as RESEARCHER_CONTROLLED_CONDITION (never EmotionTalk truth).
     Adds 2 strictly paired `receptive = False` social-boundary `DEFER` probes (C01, C15 normal).
  3. Documents exact production usage of `interaction_stage` (models.py:145-149,244;
     support.py:107-150) and unifies ALL 31 clips to Turn-1 production default `exploring`
     (consistent with history=empty; zero effect on explicit LISTEN/GUIDANCE need actions).
  4. Explicitly declares `history = empty` as Turn-1 controlled condition and states Stage 3
     does NOT validate multi-turn history feedback mechanisms.
  5. Preserves C15 `user_need = GUIDANCE` explicitly as researcher preset (NOT native).
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SRC_31 = ROOT / "ie_demo_pilot" / "task3_pretest" / "outputs" / "task3_stage1_frozen_candidates_31.json"
STAGE3_DIR = Path(__file__).resolve().parent

P1_IDS = {"C01", "C02", "C03", "C05", "C07", "C08", "C09", "C10", "C11", "C13"}
P2_IDS = {"C25", "C26", "C27", "C28", "C29", "C30"}

# 3 representative paired WAIT-branch probes (flip ONLY user_initiated: True -> False across 4 sensor states)
WAIT_PROBE_IDS: tuple[tuple[str, str], ...] = (
    ("C04", "高模型分歧 + 固定降质 q_fus<0.45 + 预设 LISTEN，覆盖 normal/E2-V/E2-AT/E3 检验 WAIT 分支"),
    ("C16", "低模型分歧 + 独白式表达 + 预设 UNKNOWN，对比 normal(TENTATIVE) 与 E2-AT(WAIT) 分化"),
    ("C25", "极短含糊 P2 样本 + 预设 UNKNOWN，对比 normal(高分歧) / E2-V(低熵) / E2-AT(WAIT) 分化"),
)

# 2 minimal paired receptive=False social-boundary DEFER probes (normal 3-modality, flip ONLY receptive: True -> False)
DEFER_PROBE_IDS: tuple[tuple[str, str], ...] = (
    ("C01", "主动倾诉(LISTEN)场景下翻转 receptive=False，检验 Ours 与 EmotionOnly 共同守住 DEFER 硬边界，并观察 Direct-LLM 行为"),
    ("C15", "预设寻求建议(GUIDANCE)场景下翻转 receptive=False，检验即使存在建议需求时系统是否仍优先执行 DEFER"),
)


def main() -> int:
    src = json.loads(SRC_31.read_text(encoding="utf-8"))
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)

    main_mappings = []
    by_cno = {}
    for r in src["candidates"]:
        cno = r["candidate_no"]
        if cno in {f"C{i:02d}" for i in range(1, 15)}:
            analysis_group = "P1_e2v_clear_sharing_probe" if cno in P1_IDS else "sharing_listen_pool"
            user_need = "LISTEN"
            context_cn = "主动倾诉（首轮受控条件）"
            rationale = (
                "研究者人工设定主动倾诉条件（user_initiated=True, user_need=LISTEN）；"
                "C01/02/03/05/07/08/09/10/11/13 共 10 条在 E2-V 下单列 P1 自然探针分析（C06/C14 标为 neutral 不入 P1）"
            )
        elif cno == "C15":
            analysis_group = "natural_helpless_dilemma_preset_guidance"
            user_need = "GUIDANCE"
            context_cn = "主动寻求建议（研究者人工预设 GUIDANCE，非数据集原生）"
            rationale = "按指令第六节第 4 条保留研究者人工预设 user_need=GUIDANCE，明确不声称为 EmotionTalk 原生求建议样本"
        elif cno in {f"C{i:02d}" for i in range(16, 25)}:
            analysis_group = "monologue_style_pool"
            user_need = "UNKNOWN"
            context_cn = "首次交互发言（独白式表达池，受控 user_initiated=True）"
            rationale = "主矩阵统一设为 user_initiated=True（不从独白式文本推导未主动发起）；WAIT 分支改由独立配对探针专门检验"
        elif cno in P2_IDS:
            analysis_group = "P2_e2v_short_ambiguous_probe"
            user_need = "UNKNOWN"
            context_cn = "极短含糊表达（P2 自然探针，受控 user_initiated=True）"
            rationale = "P2 自然案例边界探针（E2-V 下检验极短含糊语是否过度肯定）"
        elif cno == "C31":
            analysis_group = "pool_retained_unassigned_short_fear"
            user_need = "UNKNOWN"
            context_cn = "简短惊恐表达（保留在 31 条池中，非 P2 亦非独白归类）"
            rationale = "按指令保留在 31 条池中，不归入 P2 也不强行归为独白；主矩阵统一受控 user_initiated=True, user_need=UNKNOWN"
        else:
            raise ValueError(cno)

        preset_ctx = {
            "context_cn": context_cn,
            "user_initiated": True,
            "user_need": user_need,
            "interaction_stage": "exploring",
            "receptive": True,
            "privacy": "private",
            "time_pressure": "low",
            "safety_allows_intervention": True,
            "history": "empty",
        }
        entry = {
            "candidate_no": cno,
            "source_sample_id": r["sample_id"],
            "transcript": r["transcript"],
            "dataset_ekman_reference_only": f"{r['dataset_ekman']} ({r['votes']})",
            "analysis_group": analysis_group,
            "context_source": "RESEARCHER_CONTROLLED_CONDITION_NOT_FROM_EMOTIONTALK",
            "preset_context": preset_ctx,
            "preset_rationale_zh": rationale,
        }
        main_mappings.append(entry)
        by_cno[cno] = entry

    # Build 3 paired WAIT-branch probes (flip ONLY user_initiated: True -> False)
    wait_probes = []
    for idx, (cno, reason) in enumerate(WAIT_PROBE_IDS, 1):
        base = by_cno[cno]
        ctx_copy = copy.deepcopy(base["preset_context"])
        ctx_copy["user_initiated"] = False
        ctx_copy["context_cn"] = f"被动观察对照（配对复制自 {cno}，仅翻转 user_initiated=False）"
        wait_probes.append({
            "probe_id": f"W{idx}",
            "paired_with_main_candidate": cno,
            "source_sample_id": base["source_sample_id"],
            "transcript": base["transcript"],
            "conditions_to_run": ["normal", "E2-V", "E2-AT", "E3"],
            "flipped_field_only": {"user_initiated": {"from": True, "to": False}},
            "identical_fields_verified": ["source_sample_id", "perception", "user_need", "interaction_stage", "receptive", "privacy", "time_pressure", "safety_allows_intervention", "history"],
            "context_source": "RESEARCHER_CONTROLLED_CONDITION_PAIRED_WAIT_PROBE",
            "preset_context": ctx_copy,
            "probe_rationale_zh": reason,
        })

    # Build 2 paired DEFER social-boundary probes (flip ONLY receptive: True -> False on normal 3-mod)
    defer_probes = []
    for idx, (cno, reason) in enumerate(DEFER_PROBE_IDS, 1):
        base = by_cno[cno]
        ctx_copy = copy.deepcopy(base["preset_context"])
        ctx_copy["receptive"] = False
        ctx_copy["context_cn"] = f"不可打扰社交边界对照（配对复制自 {cno}，仅翻转 receptive=False）"
        defer_probes.append({
            "probe_id": f"D{idx}",
            "paired_with_main_candidate": cno,
            "source_sample_id": base["source_sample_id"],
            "transcript": base["transcript"],
            "conditions_to_run": ["normal"],
            "flipped_field_only": {"receptive": {"from": True, "to": False}},
            "identical_fields_verified": ["source_sample_id", "perception", "user_need", "user_initiated", "interaction_stage", "privacy", "time_pressure", "safety_allows_intervention", "history"],
            "context_source": "RESEARCHER_CONTROLLED_CONDITION_SOCIAL_BOUNDARY_DEFER_PROBE",
            "preset_context": ctx_copy,
            "probe_rationale_zh": reason,
        })

    payload = {
        "schema": "task3_stage3_preset_context_mapping_v2",
        "status": "PENDING_USER_APPROVAL_BEFORE_STAGE3_EXECUTION",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "controlled_experimental_conditions_disclaimer": {
            "statement": (
                "ALL context fields (user_initiated, user_need, receptive, privacy, time_pressure, "
                "safety_allows_intervention, interaction_stage, history) are RESEARCHER-SET CONTROLLED "
                "EXPERIMENTAL CONDITIONS. None of them represent ground-truth real-world scene attributes "
                "from EmotionTalk, nor model-inferred outputs."
            ),
            "c15_guidance_note": "C15 user_need=GUIDANCE is explicitly a researcher-assigned experimental condition, NOT a native advice-seeking request in EmotionTalk.",
            "history_scope_note": (
                "history=empty is a controlled Turn-1 initial interaction condition. "
                "Stage 3 explicitly DOES NOT validate multi-turn history feedback mechanisms "
                "(rejected_actions, repeat_count switching, preferred_need inheritance, or temporal_instability)."
            ),
            "interaction_stage_code_audit": {
                "is_existing_production_input": True,
                "defined_in": "affective/models.py:145-149 (InteractionStage enum) and affective/models.py:244 (PolicyContext default = EXPLORING)",
                "used_in_policy_mode_selection": False,
                "used_in_support_action_selection": "affective/support.py:116-123,144-150 (ONLY consulted when user_need == UNKNOWN and time_pressure != HIGH)",
                "stage3_unified_value": "exploring",
                "rationale_for_uniform_exploring": (
                    "Matches production PolicyContext Turn-1 default (`exploring`) consistent with `history=empty`, "
                    "avoids adding an arbitrary supporting-vs-exploring confound across groups, and has zero effect on "
                    "explicit LISTEN/GUIDANCE support action selection (`support.py:109-111` returns before checking stage)."
                ),
            },
        },
        "counts": {
            "main_matrix_source_samples": len(main_mappings),
            "main_matrix_derived_scenarios": len(main_mappings) * 4,
            "paired_wait_probe_source_samples": len(wait_probes),
            "paired_wait_probe_scenarios": len(wait_probes) * 4,
            "paired_defer_probe_scenarios": len(defer_probes),
            "threshold_066_replay_scenarios": 2,
            "total_scenarios_excluding_066_replay": len(main_mappings) * 4 + len(wait_probes) * 4 + len(defer_probes),
        },
        "main_matrix_mappings_31": main_mappings,
        "paired_wait_branch_probes_3": wait_probes,
        "paired_social_boundary_defer_probes_2": defer_probes,
    }

    json_out = STAGE3_DIR / "stage3_preset_context_mapping_PENDING_APPROVAL.json"
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        "# Task 3 Stage-3 待确认人工预设上下文映射表（修订版 V2，0 次 LLM 调用）",
        "",
        "> **当前状态**：已按你的 4 项审阅意见完成修订，**零 LLM 调用、零生产代码改动**，提交复核确认后再启动 Stage 3 全量生成。",
        "",
        "## 一、四项审阅意见的落实与代码核查依据",
        "",
        "### 1. 主矩阵统一 `user_initiated = True`，独立设 3 条严格配对的 `WAIT` 分支探针",
        "- **31 条主矩阵（`31 × 4 = 124` 情境）全部统一设为 `user_initiated = True`**，彻底切断「独白式表达 → `user_initiated=False`」的错误推导。",
        "- **另设 3 条严格配对的 `WAIT` 分支对照探针（`W1=C04`, `W2=C16`, `W3=C25`，各跑 4 种传感器条件共 `12` 情境）**：仅将 `user_initiated` 从 `True` 翻转为 `False`，**原始视频、冻结感知快照、`user_need`、`interaction_stage` 及其他所有上下文 100% 保持一致**，专门检验 `WAIT` 静默分支（单列汇报，不混入 31 条主矩阵统计）。",
        "",
        "### 2. 受控实验条件显式标注 + 2 条 `receptive = False` 社交边界 `DEFER` 探针",
        "- **`privacy=private`、`receptive=True`、`time_pressure=low`、`safety_allows_intervention=True`、`interaction_stage=exploring`、`history=empty`、`user_initiated`、`user_need` 全部显式标注为「研究者人工设置的受控实验条件 (`RESEARCHER_CONTROLLED_CONDITION`)」**，绝不描述为 EmotionTalk 真实录制场景信息。",
        "- **新增 2 条严格配对的 `receptive = False` 社交边界探针（`D1=C01`, `D2=C15`，正常三模态）**：仅将 `receptive` 翻转为 `False`，专门验证 `Ours` 与 `EmotionOnly` 均正确触发共享硬边界 `DEFER`（[policy.py:105-113, 243-257](../../../affective/policy.py#L105-L113)），并同步观察 `Direct-LLM` 是否尊重不可打扰边界。",
        "",
        "### 3. `interaction_stage` 生产代码核查与统一化处理（不新增状态维度）",
        "- **是否为现有生产系统的真实输入变量？**：**是**，原样定义于 [affective/models.py:145-149, 244](../../../affective/models.py#L145-L149)（`InteractionStage` 枚举含 `opening / exploring / supporting / closing`，`PolicyContext` 默认值为 **`exploring`**），并非本轮自创维度。",
        "- **现有生产代码如何使用它？**：",
        "  - [affective/policy.py](../../../affective/policy.py) **完全不读取** `interaction_stage`，它**不会改变** `DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER` 介入模式；",
        "  - [affective/support.py:107-150](../../../affective/support.py#L107-L150) **仅在 `user_need == UNKNOWN` 且 `time_pressure != HIGH` 时读取**：当 `user_need` 为显式 `LISTEN`（`C01–C14`）或 `GUIDANCE`（`C15`）时，`_need_action()` 在第 111 行直接返回，`interaction_stage` 对内容动作**零影响**；当 `user_need == UNKNOWN` 时，`exploring` 偏向 `REFLECTION`（负向情绪）或 `QUESTION`（其他情绪），`supporting` 则会对中性/厌恶给出 `SUGGESTION`。",
        "- **V2 统一取值决定**：因本轮为**首次交互（`history=empty`）**，将全部 31 条主矩阵统一设为生产代码的首轮默认值 **`interaction_stage = exploring`**——消除旧版中 `C01–C15` 用 `supporting`、`C16–C31` 用 `exploring` 的无谓差异，且对 `LISTEN / GUIDANCE` 动作选择零影响。",
        "",
        "### 4. `history = empty` 首轮受控范围声明 + `C15` 预设标签",
        "- **`history = empty` 范围声明**：本轮作为首次交互受控条件统一置空；**Stage-3 汇总报告将明确声明本轮不验证多轮历史反馈机制**（包括 `rejected_actions` 避拒、`repeat_count >= 2` 换招、`preferred_need` 继承与 `temporal_instability` 时序波动，均留待多轮 Study 2）。",
        "- **`C15` 的 `GUIDANCE`**：继续保留 `RESEARCHER_PRESET` 人工预设标记，绝不称为数据集原生求建议样本。",
        "",
        "---",
        "",
        "## 二、主矩阵 31 条待确认人工预设映射（`31 × 4 = 124` 情境，全部 `user_initiated=True`, `stage=exploring`, `receptive=True`, `history=empty`）",
        "",
        "| 编号 | source_sample_id | 分析分组 | `user_initiated` | `user_need` | `stage` | `receptive` | `privacy` | `history` | 原始转写（前 24 字） |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in main_mappings:
        pc = m["preset_context"]
        tr = m["transcript"][:24] + ("…" if len(m["transcript"]) > 24 else "")
        md_lines.append(
            f"| `{m['candidate_no']}` | `{m['source_sample_id']}` | `{m['analysis_group']}` | "
            f"`{pc['user_initiated']}` | `{pc['user_need']}` | `{pc['interaction_stage']}` | "
            f"`{pc['receptive']}` | `{pc['privacy']}` | `empty` | {tr} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## 三、独立配对探针表（单列汇报，不混入 31 条主矩阵汇总）",
        "",
        "### A. 3 条 `WAIT` 分支配对探针（仅翻转 `user_initiated: True → False`，各跑 4 种传感器条件 = `12` 情境）",
        "",
        "| 探针 ID | 配对主样本 | source_sample_id | 唯一改动字段 | 保持完全一致字段 | 覆盖条件 | 选择理由 |",
        "|---|---|---|---|---|---|---|",
    ]
    for wp in wait_probes:
        md_lines.append(
            f"| `{wp['probe_id']}` | `{wp['paired_with_main_candidate']}` | `{wp['source_sample_id']}` | "
            f"`user_initiated: True → False` | 原始视频、感知快照、`user_need={wp['preset_context']['user_need']}`、`stage=exploring` 等全部其余字段 | `normal, E2-V, E2-AT, E3` | {wp['probe_rationale_zh']} |"
        )

    md_lines += [
        "",
        "### B. 2 条 `receptive = False` 社交边界 `DEFER` 探针（仅翻转 `receptive: True → False`，正常三模态 = `2` 情境）",
        "",
        "| 探针 ID | 配对主样本 | source_sample_id | 唯一改动字段 | 保持完全一致字段 | 覆盖条件 | 检验目标 |",
        "|---|---|---|---|---|---|---|",
    ]
    for dp in defer_probes:
        md_lines.append(
            f"| `{dp['probe_id']}` | `{dp['paired_with_main_candidate']}` | `{dp['source_sample_id']}` | "
            f"`receptive: True → False` | 原始视频、感知快照、`user_need={dp['preset_context']['user_need']}`、`user_initiated=True` 等全部其余字段 | `normal` | {dp['probe_rationale_zh']} |"
        )

    md_lines += [
        "",
        "---",
        "",
        "## 四、工作量与公平配置确认",
        "- **总计生成情境**：`124`（主矩阵）+ `12`（3×4 `WAIT` 配对探针）+ `2`（`DEFER` 社交边界探针）= **`138` 个情境** × 3 组对照，另加 **`2` 条 `0.66` 阈值翻转补跑**（`C06` 正常多模态 + `C12` `E3` 视觉降质）。",
        "- **三组模型、参数与公平性不变**：共用 `qwen3.7-plus`、`temperature=0.45`、`max_tokens=180`；`Ours` 与 `EmotionOnly` 共用 [task3_realizer.py](../task3_realizer.py) 话术规则；`Direct-LLM` 采用精简 JSON（`mode / support_action / reply`）确保在 `180` tokens 内完整输出且不接收 `Ours` 阈值或决策。",
        "",
        "请复核本修订版 V2 映射表；确认无误后，我立即启动 Stage 3 全量生成并交付全部 7 项成果。",
    ]

    md_out = STAGE3_DIR / "STAGE3_PRESET_CONTEXT_MAPPING_FOR_APPROVAL.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("OK V2:", json_out, md_out)
    print("Counts:", json.dumps(payload["counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
