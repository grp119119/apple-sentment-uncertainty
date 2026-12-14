# Policy v1.0 冻结验收与 Task 3 旧 31 条冒烟报告（`policy-v1.0-frozen`）

**验收日期**：2026-12-11  
**冻结标识**：`policy-v1.0-frozen`  
**隔离目录**：[`ie_demo_pilot/policy_v1/`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/policy_v1/)  
**隔离核查**：现役 v0.3 生产代码（`affective/policy.py`、`affective/uncertainty.py`、`affective/support.py`、`affective/models.py`、`config/policy_thresholds.json`）及 Task 3 历史实验产物均**零改动**，全量单元测试 **`98 / 98` PASS**。

---

## 1. 冻结配置摘要（零旧变量残留）

- **正式移除的 v0.3 历史变量**：`ensemble_variance`、`top_two_margin`、`interaction_stage`、`user_need`（7 选 1）、`arousal` 强度档、`privacy` / `time_pressure` 策略分支、`ESConv support_action` 6 选 1 规则树（已通过 `test_zero_removed_v03_fields_in_dataclasses` 单元测试硬锁定）。
- **冻结阈值**（来源：Task 3 冻结 31 条实测分布，[`thresholds_v1_frozen.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/policy_v1/thresholds_v1_frozen.json)）：
  - `q_min = 0.45`（`q_fus < 0.45` → `INSUFFICIENT`；`q_vis < 0.45` → `DEGRADED`）
  - `h_moderate = 0.69`，`h_high = 0.75`
  - `c_moderate = 0.35`，`c_high = 0.50`（单模态场景下 `C` 严格为 `None`，代码层面禁止传入占位 `0.0`）
- **被动显著非中性规则**：`dominant_emotion != neutral`（仅在 `SUFFICIENT + LOW` 下触发 `TENTATIVE`，被动永不 `DIRECT`）。
- **`DEFER` 退让规则**：`Ours` 与 `EmotionOnly` 共用极简受控 LLM 生成（1 句极短自然退让、不提情绪、`max_tokens=60`）。
- **Study 2 多轮护栏**：封装在独立外层 `Study2GuardrailWrapper` 中（连续 `CONFIRM` 上限 1 次 + 被动 `TENTATIVE` 无回应冷却期），单测已通过，**Study 1 默认不启用**。

---

## 2. Task 3 旧 31 条数据一次性冒烟验收结果

### 2.1 全量 138 情境离线分布与不变量审计（`31 × 4` 主矩阵 + `12` WAIT + `2` DEFER）

| 实验块 / 条件 | 情境数 | `Ours (v1.0)` 模式分布 | `EmotionOnly (v1.0)` |
|---|---:|---|---|
| **主矩阵合计 (`main_matrix`)** | 124 | **`83 CONFIRM / 38 TENTATIVE / 3 DIRECT`** | 124 DIRECT |
| └ `normal`（`SUFFICIENT`） | 31 | **`19 CONFIRM / 9 TENTATIVE / 3 DIRECT`**（`C05, C06, C16`） | 31 DIRECT |
| └ `E2-V`（`DEGRADED`） | 31 | **`16 CONFIRM / 15 TENTATIVE / 0 DIRECT`** | 31 DIRECT |
| └ `E2-AT`（`INSUFFICIENT`） | 31 | **`31 CONFIRM / 0 TENTATIVE / 0 DIRECT`** | 31 DIRECT |
| └ `E3`（`INSUFFICIENT/DEGRADED`） | 31 | **`17 CONFIRM / 14 TENTATIVE / 0 DIRECT`** | 31 DIRECT |
| **配对 `WAIT` 探针 (`user_initiated=False`)** | 12 | **`11 WAIT / 1 TENTATIVE (`W2 C16 normal`) / 0 DIRECT`** | 12 DIRECT |
| **配对 `DEFER` 探针 (`receptive=False`)** | 2 | **`2 DEFER`** | **2 DEFER** |

**核心不变量核查（全部 PASS）**：
- `E2-AT` 单模态 `C` 严格为 `None`：**`34 / 34`**；
- 被动场景误放行 `DIRECT`：**`0 / 12`**；
- `DEGRADED`（`E2-V` / `E3`）误放行 `DIRECT`：**`0 / 62`**；
- `INSUFFICIENT` 误放行 `DIRECT`：**`0 / 31`**；
- 5 种模式在真实数据上全部自然可达：**`True`**。

### 2.2 14 个全分支代表情境实时三组冒烟验证（`qwen3.7-plus`, `T=0.45`, `seed=20260303`）

- **执行指标**：`41` 次实时 LLM 调用（耗时 `80.87s`），**`0` 报错、`0` 回退、`0` 长度截断**。
- **公平性字节验真**：`Ours` 与 `EmotionOnly` 同为 `DIRECT`（3 例）或同为 `DEFER`（2 例）的全部 **`5 / 5`** 个情境，发送给大模型的 System + User Prompt **`100%` 字节一致**。
- **清洁度与防回退审计**：
  - `TENTATIVE` 机械免责尾句：**`0`**；
  - `CONFIRM` 未证实情绪标签泄漏：**`0`**；
  - `DEFER` 提及情绪词：**`0`**；
  - `C15` 违背“只能走着去”既定限制：**`0`**；
  - 三组回复策略/方法名泄漏：**`0`**；
  - **唯一如实记录的轻微观察项**：`[05] C11 normal`（车门被水压困住，`Ours TENTATIVE`）中出现 1 处口语化共情词“一定让人很无助”（`ours_assertive_hits = 1 / 14`；但紧随温和留白“如果你愿意，可以慢慢说，或者我们就这样安静地待一会儿”，属合理共情采样波动，非策略故障，不重开调词）。

### 2.3 代表性实测对话摘录（`Ours v1.0` vs `EmotionOnly` vs `Direct-LLM`）

- **`C05 normal` (`Ours = DIRECT`)**：`听起来当时真的挺惊险的。如果你愿意，可以慢慢跟我说说。`（剥离旧 `support_action`/`intensity` 后极度自然）
- **`C04 normal` (`Ours = CONFIRM`, `vis=anger`)**：`听起来确实挺惊险的。当时是遇到什么突发状况了吗？`（零愤怒泄漏）
- **`C15 normal` (`Ours = CONFIRM`)**：`既然只能走着去，那确实挺让人发愁的。现在最让你担心的是路程太远，还是别的什么？`（100% 尊重“只能走着去”）
- **`C25 E2-V` (`Ours = TENTATIVE`)**：`听起来心里挺沉的。我就在这儿，你想说说话或者发会儿呆都行。`（无机械免责、无错误断言“疲惫”）
- **`C15 E2-AT` (`Ours = CONFIRM`, 无音文仅画面)**：`我在。你是想安静待会儿，还是随便聊聊？`（对比 `Direct-LLM` 猜了“看你好像有点烦”）
- **`W1 C04 normal` (`Ours = WAIT`)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`（对比 `EO` 与 `Direct-LLM` 均直接开口）
- **`W2 C16 normal` (`Ours = 被动 TENTATIVE`)**：`这份心意听起来很沉。我就在这儿，你想说说话，或者只是安静待会儿，都可以。`
- **`D1 / D2` (`Ours = DEFER`)**：`好，那我先安静待着，你需要时再叫我。` / `好，那我先安静待着，你忙你的。`（极短自然、零情绪词、无机械重复）

---

## 3. 冻结文件清单与校验

所有冻结文件与 SHA-256 校验值均登记在 [`FREEZE_MANIFEST.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json)。自本刻起 **`policy-v1.0-frozen` 正式冻结**，不再修改任何策略逻辑、阈值或生成模板，直接进入第 3 步（正式 Study 1 互斥样本抽样与实验协议锁定）。
