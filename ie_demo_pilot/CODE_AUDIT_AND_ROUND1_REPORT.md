# IE 2027 V&D 第一轮最小配对实验：代码审查与实测报告

## 1. 代码审查与 A/B 公平性核查

**结论**：现有 `UncertaintyAwarePolicy`（A 组）与 `EmotionOnlyPolicy`（B 组）构成有效单变量对照，无需修改任何策略代码或默认阈值；本轮独立实验脚本直接复用仓库现有函数并统一读取 `config/policy_thresholds.json`。

### 1.1 实际调用链与模块位置

| 环节 | 仓库文件与入口 | 说明 |
| --- | --- | --- |
| 实时 GUI / CLI 入口 | `main_v4.py`（`StrategyAppV4`）、`run_live_interaction.py` | 均通过 `InteractiveSessionRunner`（`affective/perception/stream_coordinator.py:311`）调度摄像头与麦克风 |
| 离线双条件旧入口 | `experiment_runner.py` | 复用 `AffectiveInterventionPipeline`；但对 A/B 分别执行了融合（未共享单次融合快照） |
| 感知模块 | `affective/perception/visual_detector.py`、`audio_detector.py` | 视觉 YuNet+HSEmotion、语音 emotion2vec+SenseVoice，统一输出 `PerceptionRecord`（Ekman 7 类） |
| 融合与不确定性 | `affective/perception/adapter.py:178`（`safe_fuse_records`）→ `affective/fusion.py:25` → `affective/uncertainty.py:64` | 单次融合输出 `AffectEstimate` 与 `UncertaintyProfile`（熵、Margin、信号质量、覆盖率、JS 跨模态冲突、TV 时序波动） |
| A 组策略（Ours） | `affective/policy.py:77`（`UncertaintyAwarePolicy.decide`） | 根据多源不确定性在 `DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER` 间切换并约束强度与姿态 |
| B 组策略（Baseline） | `affective/policy.py:230`（`EmotionOnlyPolicy.decide`） | **忽略不确定性代码位置：`affective/policy.py:236-270`**；函数接收完整 `uncertainty` 参数但全程不读取，除共享安全/拒接/暂停边界外恒输出 `DIRECT / certain` |
| 支持动作与 Need | `affective/support.py:107`（`select_support_action`） | A、B 两组均调用同一函数，综合 `UserNeed`、`AffectEstimate`、`HistoryRecord` 与 `TimePressure` 选择动作 |
| 历史与反馈更新 | `affective/history.py:25`（`update_history`） | 记录 `preferred_need`、拒绝动作 `rejected_actions`、重复次数 `repeat_count` 与情绪趋势；`WAIT/DEFER/CONFIRM` 不污染动作历史 |
| 阈值配置 | `config/policy_thresholds.json`（`0.3-pilot-draft` / `PILOT_DRAFT_NOT_VALIDATED`） | `experiment_runner.py` 从 JSON 加载；`InteractiveSessionRunner` 默认调用内置 `PilotThresholds()`（当前 9 项数值完全一致，加载来源不同） |

### 1.2 A/B 公平性检查结果

- **一致项**：支持动作选择函数（`select_support_action`）、安全/接纳度/暂停边界（`DEFER`）、基础强度映射（`_base_intensity`）、公共场景降档（`Privacy.PUBLIC` → `_reduce_intensity`）完全一致。
- **已记录差异**：无影响策略对比的非目标规则差异。CLI（`experiment_runner.py`）与实时入口（`main_v4.py` / `run_live_interaction.py`）的差异在于阈值加载源（JSON 文件 vs 代码默认值）以及实时入口在开启 `.env` 时调用 LLM；本轮第一阶段实验选定独立脚本 `ie_demo_pilot/run_round1_pilot.py`（统一读 JSON、不调用 LLM、单次融合），后续 IE Demo 实时交互入口选定 `main_v4.py`。
- **仓库现有样本与测试**：执行前 `tests/` 共 66 项单元测试通过；`data/journeys/` 有 7 份会话摘要 JSON（未含原始分通道 7 类 `PerceptionRecord`），`data/test_faces/` 有 3 张人脸图、`data/test_audio/` 有 2 段旧音频（非同步录制），因此本轮 Case 1 / Case 2 使用明确标记 `synthetic` 的结构化 `PerceptionRecord`。

---

## 2. 第一轮配对实验结果与输入一致性证明

执行命令：`python3.12 ie_demo_pilot/run_round1_pilot.py`（`llm_called = false`，所有轮次 `fusion_call_count = 1`）。

### 2.1 对照结果表

| 场景 | 轮次 | 不确定性关键值（熵 / Margin / 冲突 / 波动） | A 组动作（Ours） | B 组动作（EmotionOnly） | 是否变化 | A 组实际触发依据 |
| --- | --- | --- | --- | --- | --- | --- |
| Case 1（一致） | Round 1 | 0.3209 / 0.7071 / 0.0020 / 0.0000 | `DIRECT` → `Providing Suggestions` (`low`, `certain`) | `DIRECT` → `Providing Suggestions` (`low`, `certain`) | 否 | `explicit guidance need favors a small suggestion`; `the affect estimate is sufficiently clear for direct support` |
| Case 2（视听冲突） | Round 1 | 0.7556 / 0.0033 / 0.5112 / 0.0000 | `CONFIRM` → `Question` (`medium`, `confirmatory`) | `DIRECT` → `Providing Suggestions` (`medium`, `certain`) | **是**（Mode / Action / Style） | `emotion probabilities are highly ambiguous or unstable`; `CONFIRM temporarily replaces the affect-led content action with a clarification question` |
| Case 2（受控反馈） | Round 2 (`Controlled Feedback`) | 0.5985 / 0.2145 / 0.3081 / 0.3304 | `TENTATIVE` → `Reflection of Feelings` (`low`, `tentative`) | `DIRECT` → `Reflection of Feelings` (`low`, `certain`) | **是**（Mode / Style） | `explicit listening need favors reflection of feelings`; `partial uncertainty requires a low-commitment, correctable response` |

### 2.2 A/B 输入一致性与零篡改证明

原始快照保存于 `ie_demo_pilot/outputs/input_snapshots.json`，逐轮日志保存于 `ie_demo_pilot/outputs/round1_logs.jsonl`。

| 场景 / 轮次 | `fusion_call_count` | A/B 共享输入 SHA-256（前 16 位） | 历史快照 SHA-256（前 16 位） | A/B 输入一致 & 执行前后零篡改 |
| --- | --- | --- | --- | --- |
| `case_1_congruent / round_1` | 1 | `2d730ee817908a2f` | `849efc86d8c45296` | `true`（`pre == post`） |
| `case_2_conflict / round_1` | 1 | `eca22260d6e2151b` | `849efc86d8c45296` | `true`（`pre == post`） |
| `case_2_conflict / round_2_controlled_feedback` | 1 | `e9a5673bf8fc2b31` | `f48178c2164814dc` | `true`（`pre == post`） |

---

## 3. 两个代表性逐轮案例

### 案例 1：`case_1_congruent`（视听一致，`synthetic`）
- **输入**：视觉 `sadness=0.80`（质 0.90）、语音 `sadness=0.84`（质 0.88）、文本 `sadness=0.78`（质 0.85），`Need=GUIDANCE`，主动私密。
- **融合结果**：主导 `sadness`，熵 `0.3209`（< `0.50`）、Margin `0.7071`（> `0.32`）、冲突 `0.0020`。
- **决策对照**：A、B 均输出 `DIRECT → Providing Suggestions (low, certain)`；低不确定性下不确定性门控未引入额外保守延迟。

### 案例 2：`case_2_conflict`（视听冲突 + 受控反馈，`synthetic`）
- **Round 1 输入**：视觉微笑 `joy=0.74`（质 0.88）、语音紧张 `fear=0.56, sadness=0.34`（质 0.86）、文本中性 `neutral=0.62`（质 0.80），`Need=GUIDANCE`。
- **Round 1 融合与对照**：跨模态冲突 `0.5112`（≥ `0.35`）同时将融合分布拉平（熵 `0.7556` ≥ `0.72`、Margin `0.0033` ≤ `0.18`），A 组触发 `highly_ambiguous` 分支转为 `CONFIRM → Question (medium, confirmatory)`；B 组忽略同一份 `UncertaintyProfile`，仍输出 `DIRECT → Providing Suggestions (medium, certain)`。
- **Round 2 受控反馈**：对共享空历史与共享预设上一轮动作（`DIRECT → Providing Suggestions`）调用一次 `update_history(need=LISTEN, effect=UNCHANGED, accepted=False)`，生成共享反馈后历史（`rejected_actions=["Providing Suggestions"], preferred_need="LISTEN"`）。新一轮单次融合（计入上轮分布得时序波动 `0.3304`，熵 `0.5985`、Margin `0.2145`、冲突 `0.3081`）后，A/B 均按共享反馈将内容动作切至 `Reflection of Feelings`，但 A 组在中等不确定下采用 `TENTATIVE / tentative`，B 组保持 `DIRECT / certain`。

---

## 4. 客观结果分析与当前边界

1. **已观测到的行为变化**：在严格相同的单次融合输入快照下，低不确定性一致场景（Case 1）两组决策一致；高歧义视听冲突场景（Case 2 Round 1）不确定性门控改变了 Mode、Support Action 与 Epistemic Style；受控反馈后（Case 2 Round 2），两组同样响应反馈切换了支持动作，但不确定性门控在中等不确定条件下仍独立维持低承诺姿态（`TENTATIVE` vs `DIRECT`）。
2. **Controlled Feedback 的解释边界**：在共享反馈后历史与共享新 Need 条件下，A/B 两组调用相同的 `select_support_action`，因此“动作从 `Providing Suggestions` 切至 `Reflection of Feelings`”对两组是一致的；若要观察“A 组首轮 `CONFIRM` 不污染历史 vs B 组首轮 `DIRECT` 被拒绝后拉黑动作”的分叉效应，需在后续阶段单独开展 `Free Evolution` 对照。
3. **本轮未完成事项与待审查项**：
   - 本轮全部记录为 `synthetic`，尚未接入真实录制回放（`replay`）与实时摄像头/麦克风复跑（第 9 章待本轮审查通过后启动）。
   - 当前阈值仍为 `PILOT_DRAFT_NOT_VALIDATED`；未调用 LLM，不涉及自然语言回复质量或用户体验结论。
   - **已按 Step 8 停止扩展，等待人工审查确认后再决定是否进入扩展与真实录制阶段。**
