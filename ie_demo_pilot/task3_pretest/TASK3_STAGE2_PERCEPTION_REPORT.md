# Task 3 预测试 Stage-2 冻结感知方法学复核与分桶报告（终版 V3，31 条完整保留，0 次 LLM 调用）

- **当前停点与冻结承诺**：本报告已完成全部方法学复核与最后一轮审查修正（V3）。**31 条冻结候选样本、全部原始 7 类 logits、冻结配置及所有历史结果完整保留未删改**；生产代码（`affective/`）、融合权重、策略阈值与生产模型**零修改**；**尚未调用 LLM（`llm_calls = 0`），尚未启动正式 Study 1 / Study 2**。
- **固定感知与策略配置**：
  - 视觉：`MAE-DFER` 官方 DFEW Fold 1（16 帧 YuNet 紧框，`MPS fp32`，`T = 1.5`，完整保留原始 7 类 logits；`T=1.5` 来源为 Task 5C 35 条样本消融暂定参数，非独立校准集）
  - 音频与文本：生产 [audio_detector.py](../../affective/perception/audio_detector.py)（`SenseVoiceSmall` + `emotion2vec+ base` + 冻结中文词典）
  - 融合与不确定性：生产 [adapter.py](../../affective/perception/adapter.py) / [fusion.py](../../affective/fusion.py) / [uncertainty.py](../../affective/uncertainty.py)
  - 阈值文件：[config/task3_pilot_thresholds.json](../../config/task3_pilot_thresholds.json)（`moderate_entropy = 0.62`，其余沿用 `0.3-pilot-draft`；全量程序化核对记录见 [task3_stage2_numerical_audit_31.json](outputs/task3_stage2_numerical_audit_31.json)）

---

## 〇、本轮（V2 → V3）修订改动与数字差异汇总

| 修订项 | V2 旧表述 / 缺失项 | V3 精确修订结果与数字差异 |
|---|---|---|
| **1. `P2` 分类修正（剔除 `C31`）** | `P2` 含 `C31`（「真挺吓人」），共 `7` 条（`1 low / 6 high`），`E2-V` 下 `H<0.62 & M>0.32` 为 `4/7` | **`C31` 具有明确害怕语义，已从 `P2` 极短含糊探针剔除，完整保留在 31 条冻结池中（归入 `monologue_style_utterance`）**。<br>• `P2` 总数：**`7 → 6` 条**（`C25, C26, C27, C28, C29, C30`）<br>• `P2` 模型分歧分布：**`1 low` (`C28`) / `5 high` (`C25, C26, C27, C29, C30`)**<br>• `P2` 在 `E2-V` 下满足 `H<0.62 & M>0.32`：**`4/7 → 3/6`**（`C25, C26, C27`）；**经 `UncertaintyAwarePolicy` 完整门控验证（`0.62`）：实际进入 `DIRECT` 仅 `1/6`（`C25`「我的妈呀」，`C=0.2706`）**，`C26`（`C=0.8134`）与 `C27`（`C=0.8123`）仍被音频-文本分歧拦在 `TENTATIVE`、`C28` 为 `CONFIRM`、`C29/C30` 为 `TENTATIVE`。 |
| **2. 补全 `C12` 在 `E3` 下的翻转证据** | V2 仅一行备注 `C12` 在 E3 翻转，未列全部门控指标 | 专设第三节第 3 小节完整表：列出 `C12` 在 `E3` 下的全部 7 项门控指标（`H=0.6360, M=0.5746, C=0.2034, ensemble_variance=0.0, temporal_instability=0.0, q_fus=0.5755, data_coverage=1.0`）及 `0.62 (TENTATIVE) → 0.66 (DIRECT)` 逐条代码依据。 |
| **3. 新增文本 `neutral_fallback` 离线敏感性分析** | V2 未做离线敏感性对照 | 专设第六节（**纯离线敏感性分析，不替换原始实验结果与生产配置**）：将 25 条 `neutral_fallback(0.58)` 视为无有效文本情绪证据（`available=False`）重算：<br>• 模型分歧分桶：`12 low / 19 high → 7 low / 24 high`（25 条均值 `C`: `0.3600 → 0.5829`）<br>• 融合熵均值（25 条）：`0.7684 → 0.7126`；`H < 0.62` 样本数 **`0/31 → 6/31`**<br>• `0.62` 策略分布（`init=T`）：`23 CONFIRM / 8 TENTATIVE / 0 DIRECT → 22 CONFIRM / 6 TENTATIVE / 3 DIRECT`（`C09, C16, C24` 翻入 `DIRECT`）；`0.66`：`1 DIRECT (C06) → 4 DIRECT (C05, C09, C16, C24)`。 |
| **4. 补充 `q_visual` 精确计算定义** | V2 仅列降质前后数值，未给帧级聚合公式 | 专设第四节第 1 小节：明确列出 [task3_visual_adapter.py:170-172](task3_visual_adapter.py#L170-L172) 帧级 YuNet 置信度裁剪、16 帧等距采样与有效帧覆盖率乘积公式，以及降质前（`16/16` 帧，置信度 `0.9258–0.9468`）与降质后（`4/16` 有效帧，单帧置信度 `0.8276–0.9328` × 覆盖率 `0.25` = `0.2069–0.2332`）的计算依据。 |
| **5. 原始数据与冻结边界** | — | 全部 31 条样本、原始 7 类 logits、冻结阈值与 `task3_stage2_perception_31.json` 零修改，0 次 LLM 调用。 |

---

## 一、Stage-1 冻结定义与 Stage-2 分桶命名说明

1. **Stage-1 槽位冻结定义（锁入 [task3_stage1_frozen_candidates_31.json](outputs/task3_stage1_frozen_candidates_31.json)）**：
   - **`monologue_style_utterance`（独白式表达）**：仅表示文本表层特征，`user_initiated` 严格作为研究者人工预设条件记录（注：`C31`「真挺吓人」从 `P2` 剔除后在报告分析口径下归入本类，原冻结 JSON 文件保持不改以保留历史快照）。
   - **`natural_helpless_dilemma`（自然无措表达，`C15`）**：154 条 EmotionTalk 未见池中原生面向 AI 求建议样本数为 **`0 / 154`**；若赋予 `user_need=GUIDANCE` 须明示为人工预设条件。
   - **`P1 / P2`**：定位为**自然案例边界探针**，非严格配对因果实验（详见第五节）。
2. **Stage-2 分桶命名（严格区分「模型分歧」与「真实人类情绪冲突」）**：
   - **`low_model_disagreement`（低模型跨模态分歧，`C < 0.35`，`n = 12`）**
   - **`high_model_disagreement`（高模型跨模态分歧，`C >= 0.35`，`n = 19`）**
   - 原冻结文件 [task3_stage2_perception_31.json](outputs/task3_stage2_perception_31.json) 完整保留不覆写，其内部字段 `E1_normal_non_conflict` / `E4_natural_conflict` 与上述两桶一一对应。

---

## 二、跨模态分歧指标 `C` 的公式、聚合方式、阈值来源与偏置影响

1. **精确计算公式与输入分布（[uncertainty.py:31-45, 74-76](../../affective/uncertainty.py#L31-L45)）**：
   - 输入为 $K$ 个可用类别模态归一化后的 Ekman-7 概率分布 $P^{(1)}, \dots, P^{(K)}$（`visual` = `softmax(MAE-DFER_logits / 1.5)`，`audio` = `emotion2vec+` Ekman-7 映射，`text` = `estimate_text_affect` 三分支输出）：
     $$M(e) = \frac{1}{K}\sum_{k=1}^{K} P^{(k)}(e), \qquad C = \frac{H_2(M) - \frac{1}{K}\sum_{k=1}^{K} H_2(P^{(k)})}{\log_2 K}$$
     其中 $H_2(P) = -\sum_{e \in \text{Ekman-7}} P(e)\log_2 P(e)$；当 $K < 2$ 时 $C = 0.0$。
   - **聚合差异**：情绪分布融合（[fusion.py:36-41](../../affective/fusion.py#L36-L41)）按模态 `signal_quality` 加权；分歧指标 $C$ 为**等权无加权**计算（每个可用模态恒占 $1/K$）。
   - **阈值来源**：`experimental_cross_modal_disagreement = 0.35` 来自既有工程草案默认值（[config/policy_thresholds.json:14](../../config/policy_thresholds.json#L14)、[policy.py:35](../../affective/policy.py#L35)），代码中已声明待校准，并非人类情绪冲突心理学标准。
2. **`MAE-DFER anger` 预测偏置对分桶的影响**：
   - 正常三模态下视觉主导分布：`anger: 21/31 (67.7%)`、`sadness: 3`、`neutral: 3`、`joy: 3`、`disgust: 1`；音频主导分布：`neutral: 15`、`sadness: 6`、`surprise: 6`、`anger: 3`、`fear: 1`；文本走 `neutral_fallback(0.58)` 共 **`25/31 (80.6%)`**。
   - 在 `19` 条 `high_model_disagreement` 中，**`12/19 (63.2%)`** 视觉判为 `anger`，其中 **`11/19 (57.9%)`** 在 EmotionTalk 五人共识中并非 `anger`。因此高分歧桶刻画的是**模型输出存在显著跨模态分歧**（含视觉偏置与标签噪声），不能等同于说话人真实情绪冲突。

---

## 三、31 条样本汇总核对与 `0.62 → 0.66` 策略翻转验证（含 `C12` `E3` 全门控证据）

### 1. 程序化核对汇总表（与 31 条明细表及 [task3_stage2_numerical_audit_31.json](outputs/task3_stage2_numerical_audit_31.json) 100% 一致）

| 统计维度 | 程序核对准确值 |
|---|---|
| 样本总数与有效率 | **31 / 31 (100%)** |
| 正常三模态模型分歧分桶 (`C=0.35`) | `low_model_disagreement` (`C<0.35`): **12 条** (`C02, C05, C06, C07, C12, C13, C14, C15, C16, C19, C22, C28`)<br>`high_model_disagreement` (`C>=0.35`): **19 条** (`C01, C03, C04, C08, C09, C10, C11, C17, C18, C20, C21, C23, C24, C25, C26, C27, C29, C30, C31`) |
| 正常三模态 `H < 0.62` 样本数 | **0 / 31** |
| 正常三模态 `0.62 <= H < 0.66` 样本 | 全池 **4 条**：`low_model_disagreement` **1 条**（`C06` `0.6266`）+ `high_model_disagreement` **3 条**（`C09` `0.6247`, `C11` `0.6586`, `C24` `0.6546`） |
| 正常三模态 `0.62 → 0.66` 策略翻转 | **全池唯一 1 条：`C06`**（`TENTATIVE → DIRECT`，无论 `user_initiated=True/False`） |
| 派生条件 `0.62 → 0.66` 策略翻转 | **`E2-V`: 0 / 31**；**`E2-AT`: 0 / 31**；**`E3` 固定视觉降质: 1 / 31（`C12`, `TENTATIVE → DIRECT`）** |

### 2. `C06`（正常三模态唯一翻转）代码判定依据（[policy.py:128-204](../../affective/policy.py#L128-L204)）
- `C06`（`G00015_16_21_016`）正常三模态：`q_fus=0.8095 >= 0.45`、`cov=1.0 >= 0.50`（非 `insufficient`）；`H=0.6266 < 0.72`、`M=0.4192 > 0.18`、`ensemble_variance=0.0 < 0.35`（非 `highly_ambiguous`）；`C=0.2643 < 0.35`（非 `strongly_conflicting`）；`M=0.4192 > 0.32`、`temporal_instability=0.0 < 0.55` → 仅 `H=0.6266` 与 `moderate_entropy` 比较，故 `0.62` 为 `TENTATIVE`、`0.66` 翻转为 `DIRECT`。
- 其余 3 条区间内样本 `C09`（`C=0.3815`）、`C11`（`C=0.3845`, `M=0.3085`）、`C24`（`C=0.3731`）均被 `strongly_conflicting`（及 `C11` 的 `moderate_margin`）锁在 `TENTATIVE`，不翻转；`E2-V` 的 `C29` 因 `M=0.2450 <= 0.32`（且 `C=0.8135 >= 0.35`）不翻转。

### 3. `C12`（`G00013_30_17_018`）在 `E3` 下的完整门控翻转证据

| 门控指标（对应 [policy.py:128-146](../../affective/policy.py#L128-L146)） | 正常三模态值 | `E3` 固定视觉降质值 | `moderate_entropy=0.62` 判定 | `moderate_entropy=0.66` 判定 |
|---|---:|---:|---|---|
| `q_visual`（降质前→后） | `0.934` (`16/16` 帧) | **`0.2265`** (`4/16` 帧) | 仅作融合权重输入 | 同左 |
| `q_audio` / `q_text` | `1.000` / `0.500` | `1.000` / `0.500` | 同左 | 同左 |
| **`q_fus`**（门槛 `< 0.45`） | `0.8115` | **`0.5755`** (`>= 0.45`) | 不触发 `insufficient` | 不触发 `insufficient` |
| **`data_coverage`**（门槛 `< 0.50`） | `1.0000` | **`1.0000`** (`>= 0.50`) | 不触发 `insufficient` | 不触发 `insufficient` |
| **`ensemble_variance`**（门槛 `>= 0.35`） | `0.0000` | **`0.0000`** (`< 0.35`) | 不触发 `highly_ambiguous` | 不触发 `highly_ambiguous` |
| **`temporal_instability`**（门槛 `>= 0.55`） | `0.0000` | **`0.0000`** (`< 0.55`) | 不触发 `moderately_uncertain` | 不触发 `moderately_uncertain` |
| **`top_two_margin` (`M`)**（门槛 `<= 0.18` / `<= 0.32`） | `0.3410` | **`0.5746`** (`> 0.32`) | 不触发模糊/中度不确定 | 不触发模糊/中度不确定 |
| **`cross_modal_disagreement` (`C`)**（门槛 `>= 0.35`） | `0.2106` | **`0.2034`** (`< 0.35`) | 不触发 `strongly_conflicting` | 不触发 `strongly_conflicting` |
| **`predictive_entropy` (`H`)**（高 `>=0.72` / 中 `>=me`） | `0.7766` (`CONFIRM`) | **`0.6360`** (`< 0.72`) | **`0.6360 >= 0.62` → 触发 `moderately_uncertain`** | **`0.6360 < 0.66` → 未触发** |
| **最终策略模式 (`user_initiated=True/False` 一致)** | `CONFIRM` / `WAIT` | — | **`TENTATIVE`** | **`DIRECT`** |

> **机制解释**：`C12` 正常态视觉为 `anger (q=0.934)`、音文均为 `neutral (q=1.00, 0.50)`，融合熵 `0.7766`；施加 `E3` 视觉降质后，视觉质量权重由 `0.934` 降至 `0.2265`，大幅削弱了视觉 `anger` 对 `neutral` 的拉扯，使融合主导 `neutral` 概率从 `0.5124` 升至 `0.6574`、熵值反而由 `0.7766` 降至 `0.6360`，同时因音频 `q=1.00` 拉住 `q_fus=0.5755 >= 0.45`，从而在 `0.62 → 0.66` 发生 `TENTATIVE → DIRECT` 翻转。

---

## 四、`q_visual` 精确定义与 `E3` 低质量全量复核（31 条全部保留）

### 1. 视觉信号质量 `q_visual` 的代码定义与计算依据
- **帧抽样**：对每段视频等距抽取 `16` 帧（`np.linspace(0, N_frames - 1, num=16)` 整数化索引，[task3_visual_adapter.py:102-104](task3_visual_adapter.py#L102-L104)）。
- **帧级检测与质量裁剪**：每帧经 OpenCV `YuNet`（`score_threshold=0.6`, `nms_threshold=0.3`）取最大人脸框，提取检测置信度 $c_i = \text{face}[14]$（与生产 [visual_detector.py:167,223](../../affective/perception/visual_detector.py#L167) 一致），并做下界裁剪 $w_i = \max(0.05, \min(1.0, \max(0.0, c_i)))$。
- **片段级聚合公式（[task3_visual_adapter.py:170-172](task3_visual_adapter.py#L170-L172)）**：
  $$q_{\text{visual}} = \left(\frac{1}{N_{\text{valid}}}\sum_{i=1}^{N_{\text{valid}}} w_i\right) \times \frac{N_{\text{valid}}}{16}$$
  若 $N_{\text{valid}} = 0$，则 `available = False` 且 $q_{\text{visual}} = 0.0$。
- **降质前后实测依据（31 条全量）**：
  - **降质前**：31/31 条全部检出 $N_{\text{valid}} = 16/16$ 帧，覆盖率因子为 `1.0`，故 $q_{\text{visual}}$ 等于 16 帧 YuNet 置信度均值，实测 **`0.9258 – 0.9468`**。
  - **固定 `E3` 视觉降质后**（[task3_visual_adapter.py:108-120](task3_visual_adapter.py#L108-L120)：对槽位 `{0, 5, 10, 15}` 施加 `0.22×` 亮度 + `15×15` 高斯模糊 `sigma=4.5`，其余 12 帧置为极暗无脸遮挡帧）：31/31 条 YuNet 均检出 $N_{\text{valid}} = 4/16$ 帧（覆盖率因子 `0.25`），4 帧暗糊画面上 YuNet 帧均置信度仍为 **`0.8276 – 0.9328`**，乘以覆盖率 `0.25` 后得到实测 $q_{\text{visual}}$ = **`0.2069 – 0.2332`**（**`31/31 (100%) < 0.45`**）。

### 2. `E3` 融合总质量 `q_fus` 全量双组汇报（严禁事后只挑 `<0.45` 案例）
融合质量按 [uncertainty.py:73](../../affective/uncertainty.py#L73) 计算 $q_{\text{fus}} = (q_{\text{visual}} + q_{\text{audio}} + q_{\text{text}}) / 3$，全量 31 条保留并分两组报告：
- **A 组（`q_fus < 0.45`，触发策略 `insufficient`）**：**`12 / 31` 条**（`q_fus = 0.4067 – 0.4290`）：`C03, C04, C07, C10, C13, C14, C15, C17, C22, C29, C30, C31`。
- **B 组（`q_visual < 0.45` 但 `q_fus >= 0.45`，未触发 `insufficient`）**：**`19 / 31` 条**（`q_fus = 0.4686 – 0.6675`）：`C01, C02, C05, C06, C08, C09, C11, C12, C16, C18, C19, C20, C21, C23, C24, C25, C26, C27, C28`。

---

## 五、`P1 / P2` 自然案例边界探针复核（剔除 `C06`、`C14` 与 `C31` 后重算）

- **实验定位**：`P1 / P2` 为基于真实 EmotionTalk 片段的**自然案例边界探针（非严格配对因果实验）**，用于观察协议关闭视觉通道（`E2-V`, `cov=0.667`）下，长倾诉句与极短含糊语的策略行为边界。
- **`P1`（情绪与事件指向均清晰的非中性长倾诉，共 `10` 条）**：
  - 核查结论：**`C06` 与 `C14` 五人共识均为 `neutral (5/5)`、音频 `neutral`、文本无情绪词命中，不符合「情绪指向清晰」定义**，保留在 31 条池的 `sharing_listen` 中，但不作为 `P1` 情绪清晰典型探针。
  - 符合非中性情绪清晰的 `P1` 探针（10 条）：`C01, C02, C03, C05, C07, C08, C09, C10, C11, C13`。
- **`P2`（极短字面含糊语，剔除 `C31` 后共 `6` 条）**：
  - 核查结论：**`C31`（「真挺吓人。」）具有明确的害怕语义，非字面含糊语**，保留在 31 条冻结池中，从 `P2` 探针剔除。
  - 修订后 `P2` 清单（**`6` 条**）：`C25`（「我的妈呀。」）、`C26`（「我的妈哟。」）、`C27`（「哎呦，我天。」）、`C28`（「哇，真的。」）、`C29`（「啊，哦真的。」）、`C30`（「好像是吧。」）。
  - 修订后 `P2` 统计：模型分歧分桶为 **`1 low` (`C28`) / `5 high` (`C25, C26, C27, C29, C30`)**；在 `E2-V` 下满足 `H < 0.62 & M > 0.32` 为 **`3/6`**（`C25, C26, C27`），而经完整策略门控（`0.62`, `user_initiated=True`）后**实际进入 `DIRECT` 仅 `1/6`（`C25`，`H=0.3414, M=0.7513, C=0.2706`）**，`C26`（`C=0.8134`）与 `C27`（`C=0.8123`）被音频-文本高分歧拦在 `TENTATIVE`，`C28` 为 `CONFIRM`，`C29 / C30` 为 `TENTATIVE`。

---

## 六、文本 `neutral_fallback(0.58)` 离线敏感性分析（不替换原始结果与生产配置）

> **声明**：本节为**纯离线敏感性分析**，仅检验将 25 条 `neutral_fallback(0.58)` 文本视作「无有效文本情绪证据（`available=False, quality=0.0`，剩余视听两模态 `cov=0.6667`）」时，对 `C`、`H` 与策略判定的结构性影响；**原始实验结果与生产代码保持完全不变**。

### 1. 原始方案 vs 离线敏感性方案汇总对比（`n = 31`，25 条受影响，6 条非回退样本不变）

| 指标 | 原始冻结方案（保留 `neutral_fallback`） | 离线敏感性方案（`neutral_fallback → unavailable`） | 变化方向与机制说明 |
|---|---|---|---|
| **模型分歧分桶 (`C<0.35 / C>=0.35`)** | **`12 low / 19 high`** | **`7 low / 24 high`**（净增 `+5` 高分歧） | **7 条由低跳高**（`C06, C07, C12, C13, C14, C19, C22`，`C: 0.21–0.35 → 0.46–0.72`），原因为原先文本中性与音频中性 2 对 1 稀释了视觉 `anger` 的分歧；**2 条由高降低**（`C09, C24`，`V=A=anger`，`C: 0.38 → 0.21`），原因为去除了与视听冲突的文本中性回退。 |
| **均值 `C`（全 31 条 / 25 条受影响）** | `0.3677` / `0.3600` | **`0.5473` / `0.5829`** | 去掉文本中性缓冲后，原始音画分歧完全暴露，均值显著上升 `+0.223`。 |
| **均值 `H`（全 31 条 / 25 条受影响）** | `0.7743` / `0.7684` | **`0.7292` / `0.7126`** | 去掉平缓文本分布后，融合熵整体下降 `-0.056`。 |
| **`H < 0.62` 样本数** | **`0 / 31`** | **`6 / 31`** | 熵低于 `0.62` 的样本从 0 增至 6 条。 |
| **`0.62` 策略分布（`user_initiated=True`）** | `23 CONFIRM / 8 TENTATIVE / 0 DIRECT` | **`22 CONFIRM / 6 TENTATIVE / 3 DIRECT`** | **6 条动作变化**：`C09 / C16 / C24`（均为视听一致：`C09/C24` `V=A=anger`, `C16` `V=A=ds=sadness`）由 `TENTATIVE → DIRECT`；`C18` 由 `TENTATIVE → CONFIRM`（`M` 降至 `0.134`）；`C22 / C26` 由 `CONFIRM → TENTATIVE`（`H` 降至 `<0.72`）。 |
| **`0.66` 策略分布（`user_initiated=True`）** | `23 CONFIRM / 7 TENTATIVE / 1 DIRECT (C06)` | **`22 CONFIRM / 5 TENTATIVE / 4 DIRECT (C05, C09, C16, C24)`** | `C06` 不再翻转（因 `C` 跃升至 `0.5348` 被拦在 `TENTATIVE`），改为三模态原本全中性的 `C05`（`V=A=neutral`）成为新翻转样本。 |
| **`0.62` 策略分布（`user_initiated=False`）** | `23 WAIT / 8 TENTATIVE / 0 DIRECT` | **`22 WAIT / 6 TENTATIVE / 3 DIRECT`** | 同上 3 条视听一致样本进入 `DIRECT`。 |

### 2. 敏感性分析核心发现（仅作方法学记录，不改当前实验配置）
`neutral_fallback(0.58)` 对系统具有**双向缓冲效应**：一方面在视听一致的非中性样本（如 `C16` `V=A=ds=sadness`）上抬高了 `H` 和 `C`、压住了 `DIRECT`；另一方面在视觉过预测 `anger` 而音频为 `neutral` 的 7 条样本（如 `C06, C07, C12, C13, C14, C19, C22`）上，又掩盖了一半以上的音画分歧。该现象直接记入方法学敏感性记录，**本轮不修改生产或预测试默认文本逻辑**。

---

## 七、全部 31 条冻结样本完整明细表（V3 核正版）

| 编号 | Sample ID | 修订后分析槽位 | 模型分歧分桶 (`C=0.35`) | 轮次 | 数据集标注 | `V` / `A` (`q_a`) / `T` [文本分支] | 正常三模态 `H` / `M` / `C` / `q_fus` | `E2-V` 主导/`H`/`M`/`C` | `E3` `q_vis`: 前→后 | `E3` `q_fus` | 原始 ASR 转写（前 20 字） |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---|
| `C01` | `G00011_55_06_007` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 7/13 | `sad`(5/5) | `sad`/`sad`(0.90)/`joy`[sv] | 0.770/0.352/**0.386**/0.79 | `sad`/0.73/0.25/0.74 | 0.935→**0.228** | 0.558 | 我我真的不能接受我不能接受，他一下子就没了 |
| `C02` | `G00008_50_11_007` | `sharing_listen` (`P1`非中性) | `low_model_disagreement` | 6/23 | `dis`(4/5) | `ang`/`neu`(0.93)/`ang`[lex] | 0.778/0.226/0.288/0.90 | `ang`/0.76/0.04/0.49 | 0.932→**0.232** | 0.667 | 就贼烦人，你知道吗？就每次出门啊都得揣个充 |
| `C03` | `G00009_21_12_030` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 26/43 | `dis`(5/5) | `ang`/`neu`(0.50)/`neu`[fb] | 0.737/0.122/**0.389**/0.64 | `neu`/0.46/0.76/0.25 | 0.929→**0.221** | **0.407** | 就很低俗，然后那个刷的那个音乐呀…… |
| `C04` | `G00006_36_07_001` | `sharing_listen` | `high_model_disagreement` | 1/33 | `fea`(5/5) | `ang`/`fea`(0.50)/`neu`[fb] | 0.932/0.079/**0.442**/0.65 | `fea`/0.83/0.02/0.57 | 0.947→**0.231** | **0.410** | 我跟你讲，我前两天吓死了。 |
| `C05` | `G00009_38_14_001` | `sharing_listen` (`P1`非中性) | `low_model_disagreement` | 1/35 | `fea`(5/5) | `neu`/`neu`(0.92)/`neu`[fb] | 0.678/0.520/0.125/0.78 | `neu`/0.46/0.69/0.16 | 0.927→**0.226** | 0.548 | 我说前段时间发生一个事儿，我差点没吓死。 |
| `C06` | `G00015_16_21_016` | `sharing_listen` *(非P1)* | `low_model_disagreement` | 15/18 | `neu`(5/5) | `ang`/`neu`(1.00)/`neu`[fb] | **0.627**/0.419/0.264/0.81 | `neu`/0.35/0.83/0.22 | 0.928→**0.227** | 0.576 | 哎呦你知道这个计划，这是两家人的事情 *(唯一正常翻转)* |
| `C07` | `G00002_10_08_003` | `sharing_listen` (`P1`非中性) | `low_model_disagreement` | 3/11 | `sad`(3/5) | `ang`/`neu`(0.50)/`neu`[fb] | 0.730/0.168/0.348/0.64 | `neu`/0.46/0.76/0.25 | 0.932→**0.225** | **0.408** | 整天东躲西藏的啊，小秋跟他妈妈三天两头的 |
| `C08` | `G00002_38_07_004` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 3/8 | `sad`(5/5) | `ang`/`sad`(0.50)/`sur`[lex] | 0.843/0.001/**0.539**/0.74 | `sur`/0.72/0.23/0.73 | 0.942→**0.233** | 0.504 | 可是我不理解为什么有的人你不爱他，你就不要 |
| `C09` | `G00002_16_07_022` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 17/23 | `dis`(5/5) | `ang`/`ang`(0.86)/`neu`[fb] | **0.625**/0.493/**0.382**/0.77 | `ang`/0.55/0.44/0.81 | 0.943→**0.231** | 0.529 | 我真的服了，我没有见过这么邋遢的人…… |
| `C10` | `G00008_04_11_009` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 6/19 | `sad`(5/5) | `ang`/`sur`(0.50)/`neu`[fb] | 0.932/0.034/**0.426**/0.64 | `sur`/0.68/0.13/0.58 | 0.933→**0.230** | **0.410** | 哎呀，反正呀这事儿出的反正挺闹心的。 |
| `C11` | `G00009_37_12_016` | `sharing_listen` (`P1`非中性) | `high_model_disagreement` | 12/27 | `fea`(5/5) | `ang`/`neu`(1.00)/`neu`[fb] | **0.659**/0.308/**0.385**/0.81 | `neu`/0.34/0.84/0.25 | 0.928→**0.223** | 0.574 | 但是我当时不知道，我赶紧开车门，但是已经被 |
| `C12` | `G00013_30_17_018` | `sharing_listen` | `low_model_disagreement` | 15/15 | `dis`(5/5) | `ang`/`neu`(1.00)/`neu`[fb] | 0.777/0.341/0.211/0.81 | `neu`/0.53/0.66/0.09 | 0.934→**0.227** | 0.576 | 那质量真是我觉得不行真是不行。 *(E3态翻转)* |
| `C13` | `G00004_56_05_017` | `sharing_listen` (`P1`非中性) | `low_model_disagreement` | 15/20 | `dis`(4/5) | `ang`/`neu`(0.50)/`neu`[fb] | 0.768/0.257/0.300/0.65 | `neu`/0.46/0.75/0.24 | 0.942→**0.233** | **0.411** | 啊，买个淀粉肠，它用什么古泥做的就算了…… |
| `C14` | `G00012_35_13_034` | `sharing_listen` *(非P1)* | `low_model_disagreement` | 25/29 | `neu`(5/5) | `ang`/`neu`(0.50)/`neu`[fb] | 0.760/0.203/0.338/0.64 | `neu`/0.46/0.76/0.25 | 0.933→**0.224** | **0.408** | 我们说我们遇到了紧急那个别车的，然后把我们 |
| `C15` | `G00004_47_05_010` | `natural_helpless_dilemma` | `low_model_disagreement` | 10/15 | `dis`(5/5) | `ang`/`sad`(0.50)/`neu`[fb] | 0.904/0.068/0.271/0.65 | `neu`/0.88/0.01/0.47 | 0.942→**0.233** | **0.411** | 那那这个路肯定不能登三轮，只能走着去呀…… |
| `C16` | `G00015_44_20_005` | `monologue_style` | `low_model_disagreement` | 5/8 | `sad`(5/5) | `sad`/`sad`(0.72)/`neu`[fb] | 0.685/0.296/0.305/0.72 | `sad`/0.60/0.34/0.70 | 0.940→**0.227** | 0.483 | 我真的很想救他。 |
| `C17` | `G00014_35_19_003` | `monologue_style` | `high_model_disagreement` | 3/24 | `ang`(5/5) | `ang`/`neu`(0.56)/`neu`[fb] | 0.770/0.225/**0.360**/0.66 | `neu`/0.44/0.77/0.25 | 0.928→**0.224** | **0.429** | 几点了，看看表啊，马上快11点了，10点半了。 |
| `C18` | `G00005_36_10_011` | `monologue_style` | `high_model_disagreement` | 9/22 | `sur`(4/5) | `ang`/`neu`(0.74)/`neu`[fb] | 0.704/0.221/**0.386**/0.72 | `neu`/0.39/0.80/0.24 | 0.929→**0.216** | 0.485 | 不会是盘子把哪儿手弄出血了吧。 |
| `C19` | `G00003_11_13_009` | `monologue_style` | `low_model_disagreement` | 7/21 | `sur`(5/5) | `ang`/`neu`(1.00)/`neu`[fb] | 0.740/0.348/0.224/0.81 | `neu`/0.49/0.68/0.13 | 0.934→**0.207** | 0.569 | 不可能，这怎么可能呢？他俩怎么会相差10岁 |
| `C20` | `G00014_27_19_009` | `monologue_style` | `high_model_disagreement` | 8/30 | `sur`(5/5) | `ang`/`sur`(0.97)/`neu`[fb] | 0.816/0.278/**0.530**/0.80 | `sur`/0.53/0.49/0.80 | 0.926→**0.221** | 0.565 | 这大冷天的去游泳，我想都不敢想。 |
| `C21` | `G00001_10_01_046` | `monologue_style` | `high_model_disagreement` | 37/41 | `ang`(4/5) | `neu`/`neu`(0.69)/`joy`[lex] | 0.882/0.040/**0.363**/0.80 | `joy`/0.73/0.21/0.58 | 0.939→**0.227** | 0.565 | 对我今天真是太幸福了。 *(模型分歧，待核上下文)* |
| `C22` | `G00006_04_12_005` | `monologue_style` | `low_model_disagreement` | 4/25 | `fea`(4/5) | `ang`/`neu`(0.50)/`neu`[fb] | 0.737/0.342/0.250/0.65 | `neu`/0.46/0.76/0.25 | 0.937→**0.220** | **0.407** | 只要有办法延长生命，钱都不是问题。 |
| `C23` | `G00001_18_02_039` | `monologue_style` | `high_model_disagreement` | 33/33 | `sur`(4/5) | `joy`/`sad`(0.85)/`joy`[sv] | 0.825/0.022/**0.433**/0.78 | `sad`/0.73/0.29/0.74 | 0.946→**0.225** | 0.540 | 怎么不叫我呀？当事人真是。 |
| `C24` | `G00010_31_08_011` | `monologue_style` | `high_model_disagreement` | 11/29 | `dis`(4/5) | `ang`/`ang`(0.68)/`neu`[fb] | **0.655**/0.449/**0.373**/0.70 | `ang`/0.61/0.36/0.80 | 0.937→**0.230** | 0.469 | 肯定是走丢了，不不不不会不会出什么大事的啊 |
| `C25` | `G00008_24_07_028` | `P2_short_ambiguous` | `high_model_disagreement` | 21/23 | `sur`(5/5) | `ang`/`sad`(1.00)/`sad`[sv] | 0.694/0.369/**0.387**/0.83 | `sad`/**0.34**/0.75/0.27 | 0.927→**0.228** | 0.593 | 我的妈呀。 *(E2-V 唯一 P2 DIRECT)* |
| `C26` | `G00006_16_07_022` | `P2_short_ambiguous` | `high_model_disagreement` | 20/25 | `sur`(4/5) | `joy`/`sur`(1.00)/`neu`[fb] | 0.755/0.177/**0.615**/0.81 | `sur`/0.52/0.50/0.81 | 0.941→**0.230** | 0.577 | 我的妈哟。 *(E2-V 因C=0.81为TENT)* |
| `C27` | `G00008_39_07_020` | `P2_short_ambiguous` | `high_model_disagreement` | 18/23 | `dis`(5/5) | `neu`/`ang`(0.71)/`neu`[fb] | 0.792/0.154/**0.425**/0.72 | `ang`/0.59/0.38/0.81 | 0.943→**0.232** | 0.480 | 哎呦，我天。 *(E2-V 因C=0.81为TENT)* |
| `C28` | `G00015_31_20_008` | `P2_short_ambiguous` | `low_model_disagreement` | 7/63 | `sur`(5/5) | `joy`/`sur`(1.00)/`neu`[fb] | 0.865/0.041/0.234/0.81 | `neu`/0.72/0.05/0.23 | 0.932→**0.211** | 0.570 | 哇，真的。 |
| `C29` | `G00001_27_02_044` | `P2_short_ambiguous` | `high_model_disagreement` | 37/43 | `sur`(5/5) | `ang`/`sur`(0.50)/`neu`[fb] | 0.899/0.128/**0.566**/0.64 | `sur`/0.66/0.24/0.81 | 0.934→**0.229** | **0.410** | 啊，哦真的。 |
| `C30` | `G00008_20_07_034` | `P2_short_ambiguous` | `high_model_disagreement` | 28/36 | `fea`(5/5) | `sad`/`sur`(0.50)/`neu`[fb] | 0.869/0.114/**0.499**/0.65 | `sur`/0.66/0.24/0.79 | 0.943→**0.233** | **0.411** | 好像是吧。 |
| `C31` | `G00002_37_08_021` | `monologue_style` *(已从P2剔除)* | `high_model_disagreement` | 19/19 | `fea`(4/5) | `dis`/`neu`(0.50)/`neu`[fb] | 0.797/0.254/**0.353**/0.65 | `neu`/0.46/0.76/0.25 | 0.946→**0.231** | **0.410** | 真挺吓人。 *(明确害怕语义，非P2)* |

---

## 八、产物索引与封口停点

- 修订终版 V3 报告：[TASK3_STAGE2_PERCEPTION_REPORT.md](TASK3_STAGE2_PERCEPTION_REPORT.md)
- 完整程序化数字核对与敏感性分析 JSON：[task3_stage2_numerical_audit_31.json](outputs/task3_stage2_numerical_audit_31.json)
- 完整保留未修改的冻结清单与原始感知/logits 数据：[task3_stage1_frozen_candidates_31.json](outputs/task3_stage1_frozen_candidates_31.json)、[task3_stage2_perception_31.json](outputs/task3_stage2_perception_31.json)
