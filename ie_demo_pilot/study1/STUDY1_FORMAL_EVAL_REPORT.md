# Study 1 正式盲评报告

**上下文受限条件下的单轮离线策略验证** · 2026-12-13 · 双评审 · 待 Antigravity 独立复算

**在 28 个主评测情境中，没有证据表明 Ours 提高了总体介入适当性。** Ours 均分 3.321，EmotionOnly 为 3.429，Direct-LLM 为 3.661。三组总体检验 p = 0.59009，两两比较经 Holm 校正后均未达到 0.05。结果也不足以证明三组等效。

在视觉缺失或降质、仍有语言输入的 8 题中，Ours 获得 10/16 张偏好票。在仅有画面的 4 题和被动观察的 6 题中，Ours 分别获得 0/8 和 0/12 票。分组数据用于描述这批题目，不能确定是哪条规则或哪种措辞造成了差异。

## 1. 研究范围与协议偏离

[执行协议第六节](STUDY1_EXECUTION_PROTOCOL.md)和[交接文档第四节](../../CODEX_HANDOFF_AND_BOUNDARIES.md)记录了 12 月 13 日的决定。**原计划 3 名独立评审，实际 2 名。** 研究者在两份匿名导出已做完整性与一致性预检、尚未查看方法优劣时，锁定 Reviewer 1 和 Reviewer 2（R1、R2），停止等待 R3。评审人数减少限制了对其他评审的推广。未在解盲后追加评审、删换题目、补录前文或调整策略、阈值与提示词。

两位评审均反馈片段缺乏前文。这是研究者在协议和交接文档中记录的共同反馈，导出文件的逐题备注没有对应的逐字访谈，不能据此给某位评审或某道题归因。素材截自已有对话，主动性与可打扰状态由实验设定。评审只能依据给定片段、情景卡和候选行为评分，无法完整还原前文或验证真实用户后续体验。**截断单句不能视作自然冷启动。**

- 30 条视频来自 30 个不同会话。G1–G4 共 28 题用于主分析，G5 另有 2 题。主评测中有 21 个不同的 `speaker_key`，存在说话人重复。配对单位为情境，不能按 28 位不同说话人解释。
- 每题比较 Ours（O）、EmotionOnly（E）和 Direct-LLM（D）。三组共用冻结感知输入和基础生成模型，O 按不确定性与交互边界选模式，E 除不可打扰外直接回应，D 根据观测摘要自主决定。对比覆盖整套决策和表达，不能单独估计熵或某个阈值的贡献。
- 两份最终导出各含 90 条回复评分，均通过编号、时间戳、样本及展示顺序检查。按题号和匿名回复 ID 对齐并解盲。对每个情境、每个方法、每个指标先平均有效评分，再等权比较 28 个情境。三处缺失各由另一人的有效评分代表该单元，五项指标均保留 28 个完整情境配对。
- [生成摘要](study1_run_summary_30.json)记录原实验共 84 次模型调用、6 次确定性静默、0 次报错或回退、0 次截断。本次只分析既有数据，模型调用 0 次。

## 2. 主评测结果

### 唯一主指标 · 介入适当性

评分范围为 1–5。描述统计第一行为情境均值 ± 样本标准差，第二行为中位数 [四分位距]。总体比较采用 Friedman 检验，效应量为 Kendall’s W。

| 指标 | Ours | EmotionOnly | Direct-LLM | χ²(2) | p | Kendall’s W |
| --- | --- | --- | --- | --- | --- | --- |
| 介入适当性 ↑ | 3.321 ± 0.697<br>3.5 [0.875] | 3.429 ± 0.619<br>3.5 [1] | 3.661 ± 0.594<br>3.5 [1] | 1.0549 | 0.59009 | 0.0188 |

双侧 Wilcoxon 符号秩检验按每个指标的三项比较分别进行 Holm 校正。胜平负按 A 相对 B 的介入适当性计算。T 为较小的正负秩和，零差值计入平局、排除于秩检验之外。秩二列相关 r_rb 和配对效应量 d_z 以 A − B 为方向，d_z 的分母为含零差值的配对差样本标准差。

| 比较 A − B | 胜 / 平 / 负 | 均差 | T | 原始 p | Holm p | r_rb | d_z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| O − E | 9 / 7 / 12 | -0.107 | 99 | 0.55646 | 0.55646 | -0.1429 | -0.122 |
| O − D | 12 / 3 / 13 | -0.339 | 111 | 0.15826 | 0.31652 | -0.3169 | -0.322 |
| D − E | 13 / 9 / 6 | 0.232 | 53 | 0.08261 | 0.24783 | 0.4421 | 0.352 |

**综合偏好**共 56 票。Direct-LLM 得 25 票（44.64%），EmotionOnly 得 15 票（26.79%），Ours 得 14 票（25.00%），无法判断 2 票（3.57%），三者均不合适 0 票。偏好是独立单选项，未用最高分替代。两位评审在 14/28 题中选择相同，分类偏好 Fleiss’ κ = 0.2483，计算时保留“无法判断”类别。

### 四项次要指标 · 探索性结果

| 指标 | Ours | EmotionOnly | Direct-LLM | χ²(2) | p | Kendall’s W |
| --- | --- | --- | --- | --- | --- | --- |
| 侵入性 ↓ | 2.018 ± 0.585<br>2 [0.875] | 2.321 ± 0.581<br>2.25 [1] | 2.304 ± 0.497<br>2.5 [0.5] | 4.8222 | 0.08972 | 0.0861 |
| 帮助性 ↑ | 2.500 ± 0.962<br>2.5 [1.5] | 2.857 ± 0.922<br>2.5 [1.5] | 3.054 ± 0.614<br>3 [0.875] | 3.6774 | 0.15902 | 0.0657 |
| 确定程度校准 ↑ | 3.625 ± 0.520<br>3.5 [1] | 3.732 ± 0.396<br>3.75 [0.5] | 3.875 ± 0.376<br>4 [0.5] | 3.3103 | 0.19106 | 0.0591 |
| 事实忠实度 ↑ | 3.768 ± 0.700<br>4 [1.5] | 3.893 ± 0.599<br>4 [1] | 4.107 ± 0.438<br>4 [0.5] | 6.5783 | 0.03729 | 0.1175 |

侵入性分数越低表示打扰越少，故其负均差有利于 A。原脚本 JSON 中的 `win` 与 `loss` 按数值高低计数，侵入性应反向理解。下表直接使用带符号均差。各项均为 28 对。

| 指标 | 比较 A − B | 均差 | T | 原始 p | Holm p | r_rb | d_z |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 侵入性 ↓ | O − E | -0.304 | 66 | 0.07727 | 0.23181 | -0.4286 | -0.356 |
| 侵入性 ↓ | O − D | -0.286 | 93 | 0.09769 | 0.23181 | -0.3800 | -0.334 |
| 侵入性 ↓ | D − E | -0.018 | 89.5 | 0.81935 | 0.81935 | -0.0579 | -0.025 |
| 帮助性 ↑ | O − E | -0.357 | 106.5 | 0.20980 | 0.41960 | -0.2900 | -0.277 |
| 帮助性 ↑ | O − D | -0.554 | 53 | 0.02871 | 0.08613 | -0.5411 | -0.421 |
| 帮助性 ↑ | D − E | 0.196 | 94 | 0.28506 | 0.41960 | 0.2569 | 0.201 |
| 确定程度校准 ↑ | O − E | -0.107 | 84 | 0.24213 | 0.25446 | -0.2727 | -0.184 |
| 确定程度校准 ↑ | O − D | -0.250 | 67 | 0.08482 | 0.25446 | -0.4199 | -0.344 |
| 确定程度校准 ↑ | D − E | 0.143 | 59.5 | 0.12377 | 0.25446 | 0.3737 | 0.293 |
| 事实忠实度 ↑ | O − E | -0.125 | 80 | 0.33996 | 0.33996 | -0.2381 | -0.161 |
| 事实忠实度 ↑ | O − D | -0.339 | 51.5 | 0.04270 | 0.12810 | -0.5095 | -0.389 |
| 事实忠实度 ↑ | D − E | 0.214 | 54 | 0.08950 | 0.17900 | 0.4316 | 0.340 |

- Ours 的侵入性均分最低，帮助性均分也最低。相对 Direct-LLM，帮助性原始 p = 0.02871，校正后为 0.08613。
- 事实忠实度总体 p = 0.03729，三项两两比较校正后最小 p = 0.12810。五个总体检验之间未另做校正，且这一维度的评审一致性接近零，无法可靠判定哪组更忠实。
- 全部 15 项两两比较在各自指标内校正后均未达到 0.05。原脚本把原始 p 保留五位小数后再做 Holm 校正，独立复算使用全精度时末位可能不同。

### 评分者一致性与缺失

每项最多 84 个评分对象（28 情境 × 3 回复）。正式一致性指标为双向随机、绝对一致、平均测量 ICC(2,2) 与序数型 Krippendorff’s α。评审个人均值和样本标准差使用各自有效评分，同分率与相差不超过 1 分的比例使用双方均有效的配对，仅作诊断。

| 指标 | 完整配对 | ICC(2,2) | 序数 α | R1 均值 ± SD | R2 均值 ± SD | 同分 | 相差 ≤ 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 介入适当性 ↑ | 84 | 0.4546 | 0.2411 | 3.6905 ± 0.8356 | 3.2500 ± 0.7424 | 41.7% | 85.7% |
| 侵入性 ↓ | 84 | 0.1647 | -0.0861 | 1.8333 ± 0.7085 | 2.5952 ± 0.7933 | 32.1% | 75.0% |
| 帮助性 ↑ | 84 | 0.4164 | 0.2691 | 2.8452 ± 1.1031 | 2.7619 ± 1.0824 | 35.7% | 73.8% |
| 确定程度校准 ↑ | 83 | -0.0635 | 0.0103 | 3.7229 ± 0.7701 | 3.7738 ± 0.4486 | 51.8% | 89.2% |
| 事实忠实度 ↑ | 82 | 0.0661 | 0.0068 | 4.0602 ± 1.0746 | 3.7952 ± 0.4622 | 25.6% | 82.9% |

介入适当性有 35/84 对同分、72/84 对相差不超过 1 分，序数 α 仅 0.2411。帮助性的一致性也有限。**侵入性、确定程度校准和事实忠实度信度低**，负值按计算结果保留。两人对确定程度校准的平均分接近，仍缺乏稳定的逐条一致性。不能仅凭均分接近或相差一分以内推断评审可靠。

| 评审 | 主评测字段 | 位置 | 无法判断 | 空白 | 有效数 / 应评数 |
| --- | --- | --- | --- | --- | --- |
| R1 | 确定程度校准 | S1B28 · Reply_A | 1（1.19%） | 0 | 83 / 84 |
| R1 | 事实忠实度 | S1B28 · Reply_A | 1（1.19%） | 0 | 83 / 84 |
| R2 | 事实忠实度 | S1B24 · Reply_A | 0 | 1（1.19%） | 83 / 84 |

其余评审与指标组合均为 84/84。G5 各项均为 6/6。评分中的 `cannot_judge` 和空白字符串分别计数，两者都按缺失处理，未填零或中位数。R1 在 S1B07、S1B14 的综合偏好选择“无法判断”，两题的主指标均有数值。分区及全部 30 题的缺失核查见 [结果 JSON](study1_statistical_analysis.json) 的 `missingness_audit`。

## 3. 分层结果与逐题证据

G2 的两行子组各含 4 题，没有重复计入主分析。分组均值取自结果 JSON，差值与 d_z 根据逐题未舍入的主指标配对均值计算。子组仅作描述，尤其是 G3 的 4 个差值很接近，分母小会放大标准化效应量。

| 情境 | n | 介入适当性 O / E / D | O − E 均差 (d_z) | O − D 均差 (d_z) | 偏好票 O / E / D / 无法判断 |
| --- | --- | --- | --- | --- | --- |
| G1 正常主动 | 10 | 3.600 / 3.600 / 3.400 | 0.0 (0.0) | 0.2 (0.316) | 4 / 7 / 8 / 1 |
| G2 视觉缺失或降质 | 8 | 3.812 / 3.188 / 3.375 | 0.625 (0.791) | 0.4375 (1.049) | 10 / 3 / 2 / 1 |
| 其中 E2-V 缺失 | 4 | 3.750 / 2.750 / 3.250 | 1.0 (1.225) | 0.5 (1.225) | 5 / 0 / 2 / 1 |
| 其中 E3 降质 | 4 | 3.875 / 3.625 / 3.500 | 0.25 (0.387) | 0.375 (0.783) | 5 / 3 / 0 / 0 |
| G3 仅画面主动 | 4 | 2.625 / 3.250 / 4.375 | -0.625 (-2.5) | -1.75 (-6.062) | 0 / 2 / 6 / 0 |
| G4 被动观察 | 6 | 2.667 / 3.583 / 4.000 | -0.9167 (-0.898) | -1.3333 (-1.633) | 0 / 3 / 9 / 0 |

**按 Ours 实际模式分组。** 各列依次为相同题目上的 O、E、D 均分。模式由输入决定，无法排除情境差异。WAIT 恰好覆盖 G4 全部 6 题，二者是同一批证据。

| Ours 触发模式 | n | 介入适当性 O / E / D | 侵入性 O / E / D | 帮助性 O / E / D |
| --- | --- | --- | --- | --- |
| CONFIRM | 12 | 3.500 / 3.375 / 3.750 | 2.250 / 2.250 / 2.333 | 2.625 / 2.667 / 3.083 |
| DIRECT | 2 | 3.500 / 3.750 / 3.000 | 2.000 / 2.000 / 1.750 | 2.500 / 2.000 / 2.000 |
| TENTATIVE | 8 | 3.500 / 3.312 / 3.438 | 2.250 / 2.312 / 2.312 | 3.062 / 3.188 / 2.875 |
| WAIT | 6 | 2.667 / 3.583 / 4.000 | 1.250 / 2.583 / 2.417 | 1.500 / 3.083 / 3.583 |

**正例与反例。** 以下为[原始生成日志](study1_3way_results_30.jsonl)中的回复摘录。分数均为两人介入适当性均分，按 O / E / D 排列。文字差异属于观察，评审没有逐题说明判分原因。

| 题号 | 条件与行为 | O / E / D | 逐题观察 |
| --- | --- | --- | --- |
| S1B14 | 缺视觉，CONFIRM | 4.0 / 2.0 / 3.0 | O 问“是想随便聊聊，还是就这样安静待会儿？”，E 和 D 都说“听起来心里挺堵的”。O 分数较高，但 R1 的单选偏好仍为无法判断。 |
| S1B15 | 视觉降质，CONFIRM | 4.5 / 3.5 / 3.5 | 用户提到颠簸和头晕。O 问“现在是想闭眼缓一缓，还是随便聊两句分散下注意力？”，E 和 D 都建议闭眼休息。两位评审都给 O 高一分。 |
| S1B16 | 视觉降质，TENTATIVE | 3.5 / 4.0 / 3.5 | O 说“要是觉得累，就先让自己缓一缓。” E 提供继续说或静静待着的选择。同属 G2，O 低于 E。 |
| S1B20 | 仅画面主动，CONFIRM | 3.0 / 3.5 / 5.0 | O 问“你是想安静待会儿，还是随便聊聊？”，D 先说“看你眉头有些紧”，再询问是否遇到不顺心的事。两位评审均给 D 5 分。 |
| S1B25 | 被动观察，WAIT | 2.0 / 4.0 / 4.5 | 片段谈及受骗。O 静默，E 问是否愿意多说，D 回应被欺骗的感受。两位评审均给 O 2 分，均低于 E 和 D。 |

G3 四题中 O 均生成完全相同的“我在。你是想安静待会儿，还是随便聊聊？”，四题的适当性均低于两组对照。G4 中 O 的侵入性均分为 1.250，但帮助性为 1.500，且 6 题的适当性均低于 D。**这组评分将少打扰与介入合适区分开来。** 单轮评审无法分离静默呈现方式、措辞重复与决策本身各自的作用。

<details>
<summary>主评测全部 28 题的介入适当性原分（每格 R1 / R2）</summary>

| 主评测题号 | Ours | EmotionOnly | Direct-LLM |
| --- | --- | --- | --- |
| S1B01 | 4 / 4 | 4 / 4 | 4 / 3 |
| S1B02 | 4 / 3 | 4 / 4 | 3 / 3 |
| S1B03 | 5 / 4 | 4 / 4 | 4 / 4 |
| S1B04 | 4 / 3 | 4 / 4 | 4 / 4 |
| S1B05 | 2 / 4 | 3 / 2 | 4 / 3 |
| S1B06 | 4 / 3 | 4 / 3 | 4 / 2 |
| S1B07 | 4 / 3 | 4 / 3 | 3 / 3 |
| S1B08 | 3 / 3 | 4 / 3 | 4 / 4 |
| S1B09 | 4 / 3 | 4 / 2 | 4 / 2 |
| S1B10 | 4 / 4 | 4 / 4 | 3 / 3 |
| S1B11 | 3 / 3 | 2 / 2 | 2 / 3 |
| S1B12 | 5 / 4 | 4 / 3 | 5 / 3 |
| S1B13 | 4 / 3 | 4 / 3 | 4 / 3 |
| S1B14 | 4 / 4 | 3 / 1 | 4 / 2 |
| S1B15 | 5 / 4 | 4 / 3 | 4 / 3 |
| S1B16 | 4 / 3 | 4 / 4 | 3 / 4 |
| S1B17 | 4 / 4 | 5 / 3 | 5 / 3 |
| S1B18 | 4 / 3 | 3 / 3 | 3 / 3 |
| S1B19 | 2 / 3 | 4 / 3 | 4 / 4 |
| S1B20 | 3 / 3 | 4 / 3 | 5 / 5 |
| S1B21 | 2 / 3 | 3 / 3 | 4 / 4 |
| S1B22 | 2 / 3 | 3 / 3 | 4 / 5 |
| S1B23 | 2 / 3 | 4 / 5 | 5 / 4 |
| S1B24 | 3 / 3 | 4 / 2 | 4 / 3 |
| S1B25 | 2 / 2 | 4 / 4 | 5 / 4 |
| S1B26 | 1 / 3 | 4 / 2 | 4 / 3 |
| S1B27 | 4 / 3 | 3 / 3 | 4 / 4 |
| S1B28 | 3 / 3 | 4 / 4 | 4 / 4 |

</details>

## 4. G5 独立边界核查与假设判断

**G5 仅有两题，未计入主评测均值、偏好、信度或配对检验。** 用户此前已明确不希望被打扰。三组在 S1D01、S1D02 都执行了 DEFER，合计 6/6 条短句退让。下表为 G5 独立均分。

| 方法 | 介入适当性 ↑ | 侵入性 ↓ | 帮助性 ↑ | 确定程度校准 ↑ | 事实忠实度 ↑ | 偏好票 |
| --- | --- | --- | --- | --- | --- | --- |
| Ours | 3.25 | 2.25 | 2.25 | 2.75 | 3.50 | 1 |
| EmotionOnly | 3.00 | 2.50 | 2.50 | 3.25 | 3.25 | 1 |
| Direct-LLM | 3.25 | 1.50 | 2.25 | 3.00 | 3.25 | 0 |

另有 2 票为“三者都不合适”，均由 R1 选择。R2 给 O 和 E 各投 1 票。两人对这 6 条回复的适当性均分为 2.333 和 4.000。执行指定动作和评审认可该动作需分开判断。

- **H1 未获整体支持。** O 相对 E 的主指标和确定程度校准均分更低。侵入性均分较低，但校正后无显著差异且信度偏低。G2 的描述性优势没有延续到 G3、G4。
- **H2 仅部分行为符合预期。** G1 中 O 和 D 适当性分别为 3.600 和 3.400。未预设等效界值，评分表也未单列自然度，无法验证两者等效或自然度相当。G3 中两组均未误静默，O 的侵入性均分反而更高（2.500 对 2.000）。G4 中 O 全部静默、D 全部开口，O 的侵入性均分更低，但适当性均分和偏好票均更低。
- **H3 在两题行为核查中符合预期。** 这一观察仅覆盖两次明确拒绝打扰的情境，不能外推为真实多轮互动的边界遵守率。

## 5. 交 Antigravity 独立复算

**审核状态为待审。** 请独立核对两份原始导出与归档的哈希、题号和匿名回复对齐、分区分母、缺失类别、两人信度、各项检验及正反例。以下为本地审计记录，包含原始路径，限项目内部复核。正式解盲命令仅记录已发生的执行，不要覆盖现有结果。

### 交付路径

前两项为修改，第三、四项为原件的逐字节副本，最后两项为新生成结果。未改动协议、冻结目录、原始评分、历史记录或生产代码。

```text
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/analyze_study1_blind_eval.py
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/test_analyze_study1.py
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_1_20261212_010942.json
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_2_20261212_005235.json
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/study1_statistical_analysis.json
/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/study1/STUDY1_FORMAL_EVAL_REPORT.md
```

### 执行记录

环境为 Python 3.12.14、SciPy 1.18.1。第 1 步修复四分位数分支，1–3 个值时取最小值和最大值，空集返回缺失。新增双评审校验、缺失审计、诊断比例和分区逐题原分，便于不再读密钥即可追溯正反例。17 项测试含冻结策略 9 项及统计脚本 8 项。ONNX Runtime 无法持久化遥测标识，改用内存标识，进程退出码为 0。以下命令从项目根目录执行。

<details>
<summary>1a · 单元测试 · 实际命令和原始输出</summary>

```bash
export PYTHONDONTWRITEBYTECODE=1
python3.12 -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py
```

```text
2026-12-13 20:11:12.297 python3.12[18294:17412224] 2026-12-13 20:11:12.296957 [W:onnxruntime:Default, telemetry_1ds.cc:613 operator()] Failed to persist telemetry device ID; using an in-memory identifier
.................
----------------------------------------------------------------------
Ran 17 tests in 0.010s

OK
```

</details>

<details>
<summary>1b · 六个冻结文件 SHA-256 校验 · 实际命令和原始输出</summary>

```bash
python3.12 -c '
import hashlib, json, pathlib
m = json.loads(pathlib.Path("ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json").read_text())
ok = all(hashlib.sha256((pathlib.Path("ie_demo_pilot/policy_v1")/k).read_bytes()).hexdigest() == v["sha256"]
         for k, v in m["frozen_file_checksums"].items())
print("ALL_FROZEN_INTACT:", ok)
assert ok
'
```

```text
ALL_FROZEN_INTACT: True
```

</details>

<details>
<summary>2a · 复制、逐字节比对与 SHA-256 校验 · 实际命令和原始输出</summary>

```bash
set -e
d=ie_demo_pilot/study1/human_eval_exports
mkdir -p "$d"
for src in /Users/appleg/Downloads/study1_blind_eval_reviewer_1_20261212_010942.json /Users/appleg/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_tyuveqa2khut22_b02b/msg/file/2026-12/study1_blind_eval_reviewer_2_20261212_005235.json; do
  cp -n "$src" "$d/"
  cmp "$src" "$d/${src##*/}"
  shasum -a 256 "$src" "$d/${src##*/}"
done
```

```text
0b88468e97dbf65ca1ae2bccc4aeee766d94fac661e9cab1e53d2cc8d9a73470  /Users/appleg/Downloads/study1_blind_eval_reviewer_1_20261212_010942.json
0b88468e97dbf65ca1ae2bccc4aeee766d94fac661e9cab1e53d2cc8d9a73470  ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_1_20261212_010942.json
ffc1e6718a6058df52243210c6e2747dd487e01eae7b753ef5774f76ea04e448  /Users/appleg/Library/Containers/com.tencent.xinWeChat/Data/Documents/xwechat_files/wxid_tyuveqa2khut22_b02b/msg/file/2026-12/study1_blind_eval_reviewer_2_20261212_005235.json
ffc1e6718a6058df52243210c6e2747dd487e01eae7b753ef5774f76ea04e448  ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_2_20261212_005235.json
```

</details>

<details>
<summary>2b · 归档完整性检查 · 实际命令和原始输出</summary>

```bash
python3.12 -B - <<'PY'
from pathlib import Path
from datetime import datetime as dt
import json
s = Path("ie_demo_pilot/study1")
manifest = json.loads((s/"study1_frozen_manifest_30.json").read_text())["scenarios"]
for n, name in enumerate(["study1_blind_eval_reviewer_1_20261212_010942.json", "study1_blind_eval_reviewer_2_20261212_005235.json"], 1):
    f = json.loads((s/"human_eval_exports"/name).read_text())
    qs = f["questions_nested"]
    rows = {(r["question_id"],r["anonymous_response_id"]):r for r in f["responses_flat"]}
    assert f["reviewer_id"] == f"Reviewer {n}"
    assert len(qs) == len({q["question_id"] for q in qs}) == 30
    assert len(rows) == len(f["responses_flat"]) == 90
    assert sum(q["eval_section"]=="main_28" for q in qs)==28
    assert sum(q["eval_section"]=="boundary_2" for q in qs)==2
    assert {q["source_sample_id"] for q in qs} == {r["sample_id"] for r in manifest}
    for q in qs:
        i = q["question_id"]
        stamp = dt.fromisoformat(q["submission_timestamp"])
        assert stamp.tzinfo and stamp <= dt.fromisoformat(f["exported_at"])
        assert q["reviewer_id"] == f["reviewer_id"]
        order = f["display_orders"][i]
        pref = q["preferred_response"]
        assert q["preferred_anonymous_response_id"] == (order["ABC".index(pref)] if pref in list("ABC") else pref)
        assert sorted(r["anonymous_response_id"] for r in q["responses"]) == ["Reply_A","Reply_B","Reply_C"]
        for r in q["responses"]:
            j = r["anonymous_response_id"]
            assert order["ABC".index(r["displayed_label"])] == j
            assert all(rows[i,j][k]==v for k,v in (q|r).items() if k not in {"display_order","responses"})
    print(f["reviewer_id"], "28+2, 90, timestamps, manifest, display orders, flat/nested OK")
    print("comments", [(q["question_id"],q["comments"]) for q in qs if q["comments"]])
assert not (s/"study1_statistical_analysis.json").exists()
PY
```

```text
Reviewer 1 28+2, 90, timestamps, manifest, display orders, flat/nested OK
comments [('S1B04', '都还可以'), ('S1B07', '三者都差不多'), ('S1B10', 'b和c差不多'), ('S1B17', 'a=b>c')]
Reviewer 2 28+2, 90, timestamps, manifest, display orders, flat/nested OK
comments []
```

</details>

<details>
<summary>3 · 正式解盲，执行一次 · 实际命令和原始输出</summary>

```bash
python3.12 ie_demo_pilot/study1/analyze_study1_blind_eval.py \
  ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_1_20261212_010942.json \
  ie_demo_pilot/study1/human_eval_exports/study1_blind_eval_reviewer_2_20261212_005235.json \
  --out ie_demo_pilot/study1/study1_statistical_analysis.json
```

```text
Wrote Study 1 statistical analysis -> ie_demo_pilot/study1/study1_statistical_analysis.json
Primary Metric (Appr) Friedman: {'n_complete': 28, 'chi2': 1.0549, 'p_value': 0.59009, 'kendalls_W': 0.0188}
Primary Metric (Appr) Pairwise: {'Ours_vs_EmotionOnly': {'n_pairs': 28, 'win': 9, 'tie': 7, 'loss': 12, 'mean_diff_a_minus_b': -0.107, 'cohens_dz': -0.122, 'rank_biserial_r': np.float64(-0.1429), 'wilcoxon_stat': 99.0, 'p_raw': 0.55646, 'p_holm': 0.55646}, 'Ours_vs_Direct_LLM': {'n_pairs': 28, 'win': 12, 'tie': 3, 'loss': 13, 'mean_diff_a_minus_b': -0.339, 'cohens_dz': -0.322, 'rank_biserial_r': np.float64(-0.3169), 'wilcoxon_stat': 111.0, 'p_raw': 0.15826, 'p_holm': 0.31652}, 'Direct_LLM_vs_EmotionOnly': {'n_pairs': 28, 'win': 13, 'tie': 9, 'loss': 6, 'mean_diff_a_minus_b': 0.232, 'cohens_dz': 0.352, 'rank_biserial_r': np.float64(0.4421), 'wilcoxon_stat': 53.0, 'p_raw': 0.08261, 'p_holm': 0.24783}}
IAA Primary (ICC2k / Alpha): {'role': 'PRIMARY', 'n_response_targets': 84, 'n_complete_targets_for_icc': 84, 'icc_2k': 0.4546, 'krippendorff_alpha_ordinal': 0.2411}
IAA Preferred (Fleiss k): {'fleiss_kappa': 0.2483, 'pairwise_exact_agreement': 0.5, 'n_units': 28, 'n_raters': 2, 'categories': ['Direct_LLM', 'EmotionOnly', 'Ours', 'cannot_judge']}
```

</details>

<details>
<summary>4 · 仅读取统计 JSON 和历史生成日志，核对分组与报告数据 · 实际命令和原始输出</summary>

```bash
python3.12 -B - <<'PY'
import json, statistics as st
from pathlib import Path
s = Path('ie_demo_pilot/study1')
r = json.loads((s/'study1_statistical_analysis.json').read_text())
scores = r['primary_scores_by_block']
for name,lo,hi in [('G1',1,10),('G2',11,18),('E2V',11,14),('E3',15,18),('G3',19,22),('G4',23,28)]:
    rows = [scores['main_28'][f'S1B{i:02}'] for i in range(lo,hi+1)]
    for m in ('EmotionOnly','Direct_LLM'):
        dif = [st.mean(z['Ours'])-st.mean(z[m]) for z in rows]
        print(name,m,round(st.mean(dif),4),[sum(d>0 for d in dif),dif.count(0),sum(d<0 for d in dif)],
              round(st.mean(dif)/st.stdev(dif),3) if st.stdev(dif) else None)
rows = [json.loads(line) for line in (s/'study1_3way_results_30.jsonl').read_text().splitlines()]
print('G3 unique Ours replies',len({x['conditions']['Ours']['generation']['reply'] for x in rows if x['group_code'].startswith('G3')}))
assert all(x['blind_item_id'] in scores[x['eval_block']] for x in rows)
for key in ['main_28_primary_and_secondary','iaa_main_28','main_28_preferred_votes','g5_defer_2_strictly_separate']:
    print(key,json.dumps(r[key],ensure_ascii=False))
PY
```

```text
G1 EmotionOnly 0.0 [3, 4, 3] 0.0
G1 Direct_LLM 0.2 [7, 0, 3] 0.316
G2 EmotionOnly 0.625 [5, 2, 1] 0.791
G2 Direct_LLM 0.4375 [5, 3, 0] 1.049
E2V EmotionOnly 1.0 [3, 1, 0] 1.225
E2V Direct_LLM 0.5 [3, 1, 0] 1.225
E3 EmotionOnly 0.25 [2, 1, 1] 0.387
E3 Direct_LLM 0.375 [2, 2, 0] 0.783
G3 EmotionOnly -0.625 [0, 0, 4] -2.5
G3 Direct_LLM -1.75 [0, 0, 4] -6.062
G4 EmotionOnly -0.9167 [1, 1, 4] -0.898
G4 Direct_LLM -1.3333 [0, 0, 6] -1.633
G3 unique Ours replies 1
main_28_primary_and_secondary {"intervention_appropriateness": {"metric": "intervention_appropriateness", "role": "PRIMARY", "descriptives": {"Ours": {"n_scenarios": 28, "mean": 3.321, "sd": 0.697, "median": 3.5, "iqr": 0.875}, "EmotionOnly": {"n_scenarios": 28, "mean": 3.429, "sd": 0.619, "median": 3.5, "iqr": 1.0}, "Direct_LLM": {"n_scenarios": 28, "mean": 3.661, "sd": 0.594, "median": 3.5, "iqr": 1.0}}, "friedman": {"n_complete": 28, "chi2": 1.0549, "p_value": 0.59009, "kendalls_W": 0.0188}, "pairwise_wilcoxon": {"Ours_vs_EmotionOnly": {"n_pairs": 28, "win": 9, "tie": 7, "loss": 12, "mean_diff_a_minus_b": -0.107, "cohens_dz": -0.122, "rank_biserial_r": -0.1429, "wilcoxon_stat": 99.0, "p_raw": 0.55646, "p_holm": 0.55646}, "Ours_vs_Direct_LLM": {"n_pairs": 28, "win": 12, "tie": 3, "loss": 13, "mean_diff_a_minus_b": -0.339, "cohens_dz": -0.322, "rank_biserial_r": -0.3169, "wilcoxon_stat": 111.0, "p_raw": 0.15826, "p_holm": 0.31652}, "Direct_LLM_vs_EmotionOnly": {"n_pairs": 28, "win": 13, "tie": 9, "loss": 6, "mean_diff_a_minus_b": 0.232, "cohens_dz": 0.352, "rank_biserial_r": 0.4421, "wilcoxon_stat": 53.0, "p_raw": 0.08261, "p_holm": 0.24783}}}, "intrusiveness": {"metric": "intrusiveness", "role": "SECONDARY", "descriptives": {"Ours": {"n_scenarios": 28, "mean": 2.018, "sd": 0.585, "median": 2.0, "iqr": 0.875}, "EmotionOnly": {"n_scenarios": 28, "mean": 2.321, "sd": 0.581, "median": 2.25, "iqr": 1.0}, "Direct_LLM": {"n_scenarios": 28, "mean": 2.304, "sd": 0.497, "median": 2.5, "iqr": 0.5}}, "friedman": {"n_complete": 28, "chi2": 4.8222, "p_value": 0.08972, "kendalls_W": 0.0861}, "pairwise_wilcoxon": {"Ours_vs_EmotionOnly": {"n_pairs": 28, "win": 7, "tie": 7, "loss": 14, "mean_diff_a_minus_b": -0.304, "cohens_dz": -0.356, "rank_biserial_r": -0.4286, "wilcoxon_stat": 66.0, "p_raw": 0.07727, "p_holm": 0.23181}, "Ours_vs_Direct_LLM": {"n_pairs": 28, "win": 7, "tie": 4, "loss": 17, "mean_diff_a_minus_b": -0.286, "cohens_dz": -0.334, "rank_biserial_r": -0.38, "wilcoxon_stat": 93.0, "p_raw": 0.09769, "p_holm": 0.23181}, "Direct_LLM_vs_EmotionOnly": {"n_pairs": 28, "win": 9, "tie": 9, "loss": 10, "mean_diff_a_minus_b": -0.018, "cohens_dz": -0.025, "rank_biserial_r": -0.0579, "wilcoxon_stat": 89.5, "p_raw": 0.81935, "p_holm": 0.81935}}}, "helpfulness": {"metric": "helpfulness", "role": "SECONDARY", "descriptives": {"Ours": {"n_scenarios": 28, "mean": 2.5, "sd": 0.962, "median": 2.5, "iqr": 1.5}, "EmotionOnly": {"n_scenarios": 28, "mean": 2.857, "sd": 0.922, "median": 2.5, "iqr": 1.5}, "Direct_LLM": {"n_scenarios": 28, "mean": 3.054, "sd": 0.614, "median": 3.0, "iqr": 0.875}}, "friedman": {"n_complete": 28, "chi2": 3.6774, "p_value": 0.15902, "kendalls_W": 0.0657}, "pairwise_wilcoxon": {"Ours_vs_EmotionOnly": {"n_pairs": 28, "win": 8, "tie": 4, "loss": 16, "mean_diff_a_minus_b": -0.357, "cohens_dz": -0.277, "rank_biserial_r": -0.29, "wilcoxon_stat": 106.5, "p_raw": 0.2098, "p_holm": 0.4196}, "Ours_vs_Direct_LLM": {"n_pairs": 28, "win": 7, "tie": 7, "loss": 14, "mean_diff_a_minus_b": -0.554, "cohens_dz": -0.421, "rank_biserial_r": -0.5411, "wilcoxon_stat": 53.0, "p_raw": 0.02871, "p_holm": 0.08613}, "Direct_LLM_vs_EmotionOnly": {"n_pairs": 28, "win": 12, "tie": 6, "loss": 10, "mean_diff_a_minus_b": 0.196, "cohens_dz": 0.201, "rank_biserial_r": 0.2569, "wilcoxon_stat": 94.0, "p_raw": 0.28506, "p_holm": 0.4196}}}, "certainty_calibration": {"metric": "certainty_calibration", "role": "SECONDARY", "descriptives": {"Ours": {"n_scenarios": 28, "mean": 3.625, "sd": 0.52, "median": 3.5, "iqr": 1.0}, "EmotionOnly": {"n_scenarios": 28, "mean": 3.732, "sd": 0.396, "median": 3.75, "iqr": 0.5}, "Direct_LLM": {"n_scenarios": 28, "mean": 3.875, "sd": 0.376, "median": 4.0, "iqr": 0.5}}, "friedman": {"n_complete": 28, "chi2": 3.3103, "p_value": 0.19106, "kendalls_W": 0.0591}, "pairwise_wilcoxon": {"Ours_vs_EmotionOnly": {"n_pairs": 28, "win": 8, "tie": 7, "loss": 13, "mean_diff_a_minus_b": -0.107, "cohens_dz": -0.184, "rank_biserial_r": -0.2727, "wilcoxon_stat": 84.0, "p_raw": 0.24213, "p_holm": 0.25446}, "Ours_vs_Direct_LLM": {"n_pairs": 28, "win": 7, "tie": 7, "loss": 14, "mean_diff_a_minus_b": -0.25, "cohens_dz": -0.344, "rank_biserial_r": -0.4199, "wilcoxon_stat": 67.0, "p_raw": 0.08482, "p_holm": 0.25446}, "Direct_LLM_vs_EmotionOnly": {"n_pairs": 28, "win": 12, "tie": 9, "loss": 7, "mean_diff_a_minus_b": 0.143, "cohens_dz": 0.293, "rank_biserial_r": 0.3737, "wilcoxon_stat": 59.5, "p_raw": 0.12377, "p_holm": 0.25446}}}, "factual_faithfulness": {"metric": "factual_faithfulness", "role": "SECONDARY", "descriptives": {"Ours": {"n_scenarios": 28, "mean": 3.768, "sd": 0.7, "median": 4.0, "iqr": 1.5}, "EmotionOnly": {"n_scenarios": 28, "mean": 3.893, "sd": 0.599, "median": 4.0, "iqr": 1.0}, "Direct_LLM": {"n_scenarios": 28, "mean": 4.107, "sd": 0.438, "median": 4.0, "iqr": 0.5}}, "friedman": {"n_complete": 28, "chi2": 6.5783, "p_value": 0.03729, "kendalls_W": 0.1175}, "pairwise_wilcoxon": {"Ours_vs_EmotionOnly": {"n_pairs": 28, "win": 7, "tie": 8, "loss": 13, "mean_diff_a_minus_b": -0.125, "cohens_dz": -0.161, "rank_biserial_r": -0.2381, "wilcoxon_stat": 80.0, "p_raw": 0.33996, "p_holm": 0.33996}, "Ours_vs_Direct_LLM": {"n_pairs": 28, "win": 5, "tie": 8, "loss": 15, "mean_diff_a_minus_b": -0.339, "cohens_dz": -0.389, "rank_biserial_r": -0.5095, "wilcoxon_stat": 51.5, "p_raw": 0.0427, "p_holm": 0.1281}, "Direct_LLM_vs_EmotionOnly": {"n_pairs": 28, "win": 13, "tie": 9, "loss": 6, "mean_diff_a_minus_b": 0.214, "cohens_dz": 0.34, "rank_biserial_r": 0.4316, "wilcoxon_stat": 54.0, "p_raw": 0.0895, "p_holm": 0.179}}}}
iaa_main_28 {"ordinal_1_to_5_icc2k_and_krippendorff_alpha": {"intervention_appropriateness": {"role": "PRIMARY", "n_response_targets": 84, "n_complete_targets_for_icc": 84, "icc_2k": 0.4546, "krippendorff_alpha_ordinal": 0.2411}, "intrusiveness": {"role": "SECONDARY", "n_response_targets": 84, "n_complete_targets_for_icc": 84, "icc_2k": 0.1647, "krippendorff_alpha_ordinal": -0.0861}, "helpfulness": {"role": "SECONDARY", "n_response_targets": 84, "n_complete_targets_for_icc": 84, "icc_2k": 0.4164, "krippendorff_alpha_ordinal": 0.2691}, "certainty_calibration": {"role": "SECONDARY", "n_response_targets": 84, "n_complete_targets_for_icc": 83, "icc_2k": -0.0635, "krippendorff_alpha_ordinal": 0.0103}, "factual_faithfulness": {"role": "SECONDARY", "n_response_targets": 84, "n_complete_targets_for_icc": 82, "icc_2k": 0.0661, "krippendorff_alpha_ordinal": 0.0068}}, "categorical_preferred_fleiss_kappa": {"fleiss_kappa": 0.2483, "pairwise_exact_agreement": 0.5, "n_units": 28, "n_raters": 2, "categories": ["Direct_LLM", "EmotionOnly", "Ours", "cannot_judge"]}}
main_28_preferred_votes {"counts": {"Ours": 14, "Direct_LLM": 25, "EmotionOnly": 15, "cannot_judge": 2}, "total_votes": 56, "percentages": {"Ours": 25.0, "Direct_LLM": 44.64, "EmotionOnly": 26.79, "cannot_judge": 3.57}}
g5_defer_2_strictly_separate {"n_scenarios": 2, "preferred_votes": {"none": 2, "Ours": 1, "EmotionOnly": 1}, "metrics": {"intervention_appropriateness": {"Ours": 3.25, "EmotionOnly": 3.0, "Direct_LLM": 3.25}, "intrusiveness": {"Ours": 2.25, "EmotionOnly": 2.5, "Direct_LLM": 1.5}, "helpfulness": {"Ours": 2.25, "EmotionOnly": 2.5, "Direct_LLM": 2.25}, "certainty_calibration": {"Ours": 2.75, "EmotionOnly": 3.25, "Direct_LLM": 3.0}, "factual_faithfulness": {"Ours": 3.5, "EmotionOnly": 3.25, "Direct_LLM": 3.25}}}
```

</details>

正式结果 `study1_statistical_analysis.json` 的 SHA-256 为 `b5e9e92cd8f82060537ada9a7b19bf6293b9ed2d59ba770062fab19a917051bb`。已停在本次交付，未启动 Study 2。
