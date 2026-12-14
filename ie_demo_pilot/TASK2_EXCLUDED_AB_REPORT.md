# 任务 2 被排除样本（Rank 1–16）A/B 策略对照补跑报告

## 1. 核心结论与勘误

**结论**：先完成 Rank 17 回放验证并 100% 复现既有结果；随后按日志顺序补跑 Rank 1–16 全部 16 条被排除样本（16 条成功、0 条失败、零 LLM 调用、全部通过 A/B 输入 SHA-256 一致性校验），**16/16 条均出现 `mode` 分叉**（13 条 `B:DIRECT → A:CONFIRM`，3 条 `B:DIRECT → A:TENTATIVE`，0 条 `WAIT`）。本报告仅验证感知分歧是否改变策略输出，不评价策略变化是否合适（留待后续人工复看）。

- **原报告计数更正（保留原 `TASK2_CLEAR_SAMPLE_REPORT.md` 不改动）**：原报告第 4 节正文误将 Rank 1–16 中人工 5/5 标为 `angry` 的数量写作 `7/7 条`。经核对原始 `task2_screening_log.jsonl`，**实际为 8 条**（Rank 1 `G00004_65_05_009`、Rank 2 `G00008_44_11_021`、Rank 4 `G00003_19_13_027`、Rank 6 `G00006_35_07_031`、Rank 8 `G00009_45_14_024`、Rank 9 `G00009_50_14_017`、Rank 12 `G00001_31_01_010`、Rank 13 `G00008_55_07_015`），视觉主导情绪与整段人工标签对齐数为 **0/8**。
- **执行脚本与原始输出**：`ie_demo_pilot/run_task2_excluded_ab.py` → `ie_demo_pilot/outputs/task2_excluded_ab_replay.jsonl`（共 16 条记录）。
- **复现配置**：Commit SHA `35e0c865d415bd728295e21f6322b6ff35c3e375`；策略配置 `config/policy_thresholds.json`（`0.3-pilot-draft` / `PILOT_DRAFT_NOT_VALIDATED`）；受控上下文沿用 Task 2 预设条件（`user_initiated=true`、`privacy=private`、`receptive=true`、`interaction_stage=supporting`、`user_need=UNKNOWN`、`time_pressure=low`、`safety_allows_intervention=true`、`history=HistoryRecord()`）；`llm_called = false`。

---

## 2. Rank 17 回放复现结果（批跑前置校验）

- **样本**：Rank 17 `G00007_02_11_002`（输入来源：`frozen_full_perception_log:emotiontalk_G00007_02_11_002_log.json`，零重新推理）。
- **输入一致性校验**：`shared_input_sha256 = a65ded2c0eeb9d3a063873ef0f0f8853a378d9ee3c3ef1e62f4f5c0d582130d1`（A 执行前后 = B 执行前后，`ab_input_identical = true`，`input_mutated = false`）。
- **复现结果**：**完全复现预期**。A 组与 B 组均输出 `DIRECT` / `Affirmation and Reassurance` / `medium` / `certain`（`any_field_diff = false`）。

---

## 3. Rank 1–16 补跑统计与输入核验

### 3.1 总体统计（16 条）

| 统计项 | 实测结果 | 说明 |
| --- | --- | --- |
| 成功数 / 失败数 | **16 / 0** | 全部 16 条均由原片按 Task 2 配置单次重跑感知获得完整 7 类分布（`recomputed_from_original_mp4_task2_config`） |
| 与原 `task2_screening_log.jsonl` 摘要对比 | **16/16 精确吻合** | 视觉/音频/融合主导类与 ASR 转录 100% 一致；熵/Margin/冲突绝对差均 `≤ 4.9e-5`（仅原日志四舍五入至 4 位小数） |
| A/B 输入一致性校验 | **16/16 通过** | 每条 `ab_input_identical = true`、`input_mutated = false`，B 组接收完整未修改的 `UncertaintyProfile` |
| **`mode` 分叉数与方向** | **16/16 分叉** | `B:DIRECT → A:CONFIRM`：**13 条**；`B:DIRECT → A:TENTATIVE`：**3 条**；`B:DIRECT → A:WAIT`：**0 条**（因受控上下文固定 `user_initiated=true`） |
| `support_action` 变化（单独统计） | **10/16 变化** | `Providing Suggestions → Question`（5 条）；`Restatement or Paraphrasing → Question`（4 条）；`Affirmation and Reassurance → Question`（1 条）。其余 6 条未变：Rank 1/9/14 为 `TENTATIVE` 保留原动作，Rank 10/12/13 融合主导 `surprise` 使 B 组原本即选 `Question` |
| `intensity` 变化（单独统计） | **0/16 变化** | 16 条样本融合唤醒度 `arousal` 介于 `0.2902–0.7090`（均 `< 0.75`），未触发 `HIGH → MEDIUM` 强度上限压制 |
| `epistemic_style` 变化（单独统计） | **16/16 变化** | `B:certain → A:confirmatory`（13 条）；`B:certain → A:tentative`（3 条） |

### 3.2 重点样本核查（Rank 1、6、8、9、15）

5 条重点样本**全部出现** B 组为 `DIRECT`、A 组转为 `CONFIRM`（3 条）或 `TENTATIVE`（2 条）的分叉，0 条转为 `WAIT`：

| Rank | Sample ID | 人工 5/5 | 融合主导 | 熵 / Margin / 冲突 | B 组（EmotionOnly） | A 组（UncertaintyAware） | A 组实际转向 |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 1 | `G00004_65_05_009` | angry | anger | `0.6323 / 0.2199 / 0.5792` | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `TENTATIVE` / `Restatement or Paraphrasing` / `medium` / `tentative` | **试探 (`TENTATIVE`)** |
| 6 | `G00006_35_07_031` | angry | anger | `0.7511 / 0.3955 / 0.3657` | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | **确认 (`CONFIRM`)** |
| 8 | `G00009_45_14_024` | angry | anger | `0.8391 / 0.2412 / 0.4771` | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | **确认 (`CONFIRM`)** |
| 9 | `G00009_50_14_017` | angry | anger | `0.6694 / 0.2755 / 0.4997` | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `TENTATIVE` / `Restatement or Paraphrasing` / `medium` / `tentative` | **试探 (`TENTATIVE`)** |
| 15 | `G00007_38_14_029` | neutral | neutral | `0.7454 / 0.3337 / 0.2688` | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `CONFIRM` / `Question` / `low` / `confirmatory` | **确认 (`CONFIRM`)** |

---

## 4. Rank 1–16 逐条对照总表

| Rank | Sample ID | 人工 5/5 | B 组（Mode / Action / Intensity / Style） | A 组（Mode / Action / Intensity / Style） | Mode 分叉 | Action 变化 |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `G00004_65_05_009` | angry | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `TENTATIVE` / `Restatement or Paraphrasing` / `medium` / `tentative` | 是 (`→ TENTATIVE`) | 否 |
| 2 | `G00008_44_11_021` | angry | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 3 | `G00007_35_11_029` | happy | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `CONFIRM` / `Question` / `low` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 4 | `G00003_19_13_027` | angry | `DIRECT` / `Providing Suggestions` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 5 | `G00005_08_10_016` | happy | `DIRECT` / `Affirmation and Reassurance` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 6 | `G00006_35_07_031` | angry | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 7 | `G00004_08_05_003` | happy | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `CONFIRM` / `Question` / `low` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 8 | `G00009_45_14_024` | angry | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 9 | `G00009_50_14_017` | angry | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `TENTATIVE` / `Restatement or Paraphrasing` / `medium` / `tentative` | 是 (`→ TENTATIVE`) | 否 |
| 10 | `G00006_26_07_027` | surprised | `DIRECT` / `Question` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 否 |
| 11 | `G00005_46_06_004` | sad | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `CONFIRM` / `Question` / `low` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 12 | `G00001_31_01_010` | angry | `DIRECT` / `Question` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 否 |
| 13 | `G00008_55_07_015` | angry | `DIRECT` / `Question` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 否 |
| 14 | `G00005_08_06_046` | happy | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `TENTATIVE` / `Providing Suggestions` / `low` / `tentative` | 是 (`→ TENTATIVE`) | 否 |
| 15 | `G00007_38_14_029` | neutral | `DIRECT` / `Providing Suggestions` / `low` / `certain` | `CONFIRM` / `Question` / `low` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |
| 16 | `G00009_19_12_024` | neutral | `DIRECT` / `Restatement or Paraphrasing` / `medium` / `certain` | `CONFIRM` / `Question` / `medium` / `confirmatory` | 是 (`→ CONFIRM`) | 是 |

---

## 5. 边界说明

- 本轮所有策略运行均在预设受控上下文（`user_initiated=true`）下完成，仅检验感知分歧对策略输出的实际改变；这些变化在具体对话语境下是否更恰当（例如 Rank 1/6/8/9/15 中融合主导已与人工标签一致、却因视觉模型偏差而转为 `CONFIRM/TENTATIVE` 是否构成过度保守），留待后续人工复看与融合机制审查。
