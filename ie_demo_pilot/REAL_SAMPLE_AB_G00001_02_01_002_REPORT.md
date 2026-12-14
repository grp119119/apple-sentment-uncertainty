# Real-sample Paired Policy Comparison 实测报告（`G00001_02_01_002`）

## 1. 实验定位与控制条件

**结论**：将 EmotionTalk 单条真实感知结果（`G00001_02_01_002`）置于预先设定的受控交互上下文中，在严格相同的输入快照（SHA-256 完全一致、零重新推理）下，A 组（`UncertaintyAwarePolicy`）输出 `CONFIRM → Question (low, confirmatory)`，B 组（`EmotionOnlyPolicy`）输出 `DIRECT → Reflection of Feelings (low, certain)`，在介入模式、支持动作与认知表达姿态三项上均产生分叉。

- **定位说明**：本实验属于**单样本、受控上下文的策略级验证**，用于检验真实音视频分歧输入下不确定性门控是否改变介入决策，不构成用户体验改善证据。
- **输入来源**：直接读取已冻结的真实感知融合日志 `ie_demo_pilot/outputs/emotiontalk_G00001_02_01_002_log.json`（`re_inferred = false`，`llm_called = false`），不重新调用视觉、音频、ASR 或 LLM。
- **受控交互上下文（实验预设条件，非 EmotionTalk 原始标注）**：`user_initiated = true`、`privacy = private`、`receptive = true`、`interaction_stage = supporting`、`user_need = UNKNOWN`、`time_pressure = low`、`safety_allows_intervention = true`、`history = HistoryRecord()`（空历史）。
- **复现命令与日志**：`python3.12 ie_demo_pilot/run_real_sample_ab.py` → `ie_demo_pilot/outputs/real_sample_ab_G00001_02_01_002.json`。

---

## 2. 输入一致性与关键感知摘要

| 核验项 | 实测值 |
| --- | --- |
| 共享输入 SHA-256（A 执行前后 = B 执行前后） | `ebdc064f2ac3ca15dca0c5f28cbfc846de5e98c0419c17a3de276893b0d3db30` |
| 共享历史 SHA-256 | `849efc86d8c45296ed996c76d8561d0f4ded687a722a5e3b1bdf02a9e1e5467c` |
| `ab_input_identical` / `input_mutated` | `true` / `false`（B 组接收完整未修改的 `UncertaintyProfile`） |
| 融合主导情绪与分布前二 | `sadness` (`0.4154`) vs `neutral` (`0.3910`) |
| 融合效价 / 唤醒度 | `valence = -0.3188` / `arousal = 0.3792`（< `0.45`，基础强度为 `low`） |
| 关键不确定性指标 | `predictive_entropy = 0.6843`、`top_two_margin = 0.0244`、`cross_modal_disagreement = 0.4862`、`signal_quality = 0.6451`、`data_coverage = 1.0` |
| 策略配置文件 | `config/policy_thresholds.json`（`0.3-pilot-draft` / `PILOT_DRAFT_NOT_VALIDATED`） |

---

## 3. A/B 实测决策对照表

| 维度 | A 组（`UncertaintyAwarePolicy` / `0.3-pilot-draft`） | B 组（`EmotionOnlyPolicy` / `0.3-baseline`） | 是否变化 |
| --- | --- | --- | --- |
| `mode` | **`CONFIRM`** | **`DIRECT`** | **是** |
| `support_action` | **`Question`** | **`Reflection of Feelings`** | **是** |
| `intensity` | `low` | `low` | 否 |
| `epistemic_style` | **`confirmatory`** | **`certain`** | **是** |
| `reasons` | `fear or sadness favors reflection of feelings`; `emotion probabilities are highly ambiguous or unstable`; `CONFIRM temporarily replaces the affect-led content action with a clarification question` | `fear or sadness favors reflection of feelings`; `baseline intentionally ignores perceptual uncertainty` | **是** |

---

## 4. 精确代码分支说明与局限

1. **与事前推演核对**：结果与事前推演完全一致，并进一步明确了两个精确细节：
   - **强度为何同为 `low`**：日志中融合唤醒度 `arousal = 0.3792 < 0.45`，因此 `_base_intensity(affect)` 在 A、B 两组中均给出 `low`（未触达 `CONFIRM` 的 `medium` 上限）。
   - **A 组进入 `CONFIRM` 的精确触发条件**：在 `affective/policy.py:132-185` 中，`highly_ambiguous` 优先于 `moderately_uncertain` 判定；本样本直接因 `top_two_margin = 0.0244 <= 0.18` 命中 `highly_ambiguous` 提前返回 `CONFIRM`（`cross_modal_disagreement = 0.4862 >= 0.35` 也超过阈值，但位于后续的 `moderately_uncertain` 分支，本轮无需走到该分支）。
2. **局限性**：本结果仅基于单条真实音视频样本与预设受控上下文，尚需按计划进入任务 2（补充一条清晰一致的真实样本）以检验低不确定性下两组是否保持合理一致。
