# Selection 2 研究价值判断：七字段标注矩阵

> 判断对象：15 篇情感/自适应交互相关论文，评估其是否已覆盖「短时交互中同时考虑用户情绪、需求、不确定性的可解释自适应策略选择机制」的七个关键字段。
>
> **标注规则**
> - **Direct**：论文明确实现并验证
> - **Indirect**：论文间接涉及，但未明确实现或验证
> - **Not Addressed**：论文没有涉及
> - **NR**：论文未提供足够信息判断
>
> 证据位置格式：`章节/页码`，页码以论文 PDF 印刷页为准。

---

## 七字段定义

| 字段 | 判断问题 |
|---|---|
| **U（Uncertainty）** | 是否真正建模了用户情感感知的不确定性？ |
| **C（Context）** | 是否考虑交互情境？ |
| **H（History/Trajectory）** | 是否使用交互历史？ |
| **E（Explicit Strategy Layer）** | 是否存在独立、明确的策略决策层？ |
| **M（State-to-Strategy Mapping）** | 是否明确建立用户状态到策略的映射？ |
| **F（Feedback Enters Next State）** | 用户反馈是否影响下一轮用户状态？ |
| **P（Policy Updated Online）** | 是否根据反馈动态更新决策策略？ |

---

## 15 篇论文逐篇标注(从上到下 相关度降低)

### 1. ESCA: An Emotional Support Conversation Agent (AAAI 2026) — `17843-AAAI26.LiJ-HUM.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 策略预测输出为 softmax 概率分布 `P(ôt)=softmax(...)`，但未建模情感感知本身的不确定性（§4 Strategy Planner / p.4，公式 3） |
| C | Direct | 显式引入对话行为、信任度、改变阶段作为情境状态（§3 / p.2–3，`st={s_emo, sb, str, ssc}`） |
| H | Direct | 基于对话历史 `Dt` 提取状态并选择策略（§3 Problem Formalization / p.4） |
| E | Direct | 独立的 plug-in strategy planner（轻量模型，非 LLM 内生）（§4 Strategy Planner / p.4） |
| M | Direct | 四维状态（情绪强度/信任/对话行为/改变阶段）→ 策略，注意力加权后 softmax（§4 / p.4，公式 1–3） |
| F | Direct | 交互循环 `u_sp→u_sk_{t+1}`，状态随轮次更新（情绪强度降、信任升），见 Case Study（§5.3 / p.8） |
| P | Indirect | 对 prompt generator 用 online RL(PPO) 在线优化，但策略 planner 本身在线更新有限（§4 Training / p.5–6） |

**小结**：策略层最接近"完整"，但**不确定性是缺失的一环**——只有 softmax 置信度，没有感知不确定性建模。

---

### 2. Towards Emotional Support Dialog Systems (ESConv, ACL 2021) — `2021.acl-long.269.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Not Addressed | 无不确定性建模（全文） |
| C | Indirect | 情境通过三阶段框架隐含（探索/安抚/行动），非显式建模（§3 ESC Framework / p.3471–3472） |
| H | Direct | 多轮对话历史是任务定义核心（§3 / p.3472） |
| E | Direct | 策略（support strategy）作为独立标注与子任务（§3 / p.3472） |
| M | Direct | Helping Skills Theory 定义策略与阶段对应（§3 / p.3472） |
| F | Direct | 数据集标注每轮用户反馈分数（1–5），用于评估策略效果（§4 / p.3475–3476） |
| P | Not Addressed | 仅评估，不涉及在线策略更新（§5–6） |

**小结**：这是整个领域的**地基**（任务定义+策略体系+数据集），但不确定性、在线更新都不在其范围。

---

### 3. MISC: A MIxed Strategy-Aware Model (ACL 2022) — `2022.acl-long.25.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 用混合策略分布（codebook mixture）而非硬标签，隐含策略层面的不确定（§3 / p.310–312） |
| C | Indirect | 通过 COMET 常识知识注入情境，非显式情境建模（§3 / p.310） |
| H | Direct | 基于对话历史推断用户细粒度情绪（§1 / p.309） |
| E | Indirect | 混合策略模块在生成前，但无独立决策层（§3 / p.310） |
| M | Indirect | 情绪状态→混合策略权重，软映射而非显式规则（§3 / p.311） |
| F | Indirect | 依赖 ESConv 反馈分数训练，但反馈不驱动显式状态更新（§4 / p.312） |
| P | Not Addressed | 静态训练，无在线更新 |

**小结**：提出"细粒度情绪+混合策略"的思想，是**情绪不确定性的软性萌芽**，但止步于生成侧。

---

### 4. MultiESC: Lookahead Strategy Planning (EMNLP 2022) — `2022.emnlp-main.195.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | lookahead 用 UFP 预测"未来反馈分数"的期望，是前瞻不确定性启发，非感知不确定性（§4.3 / p.3017） |
| C | Indirect | 情绪原因（emotion cause）作为情境线索（§1 / p.3014） |
| H | Direct | 动态建模用户状态 `Ut`，跨轮追踪（§4.2 / p.3016） |
| E | Direct | 独立 strategy planning module（§4.3 / p.3017） |
| M | Direct | 历史分数 g(st) + lookahead 分数 h(st) → 策略（§4.3 / p.3017，公式 2） |
| F | Direct | 显式预测未来用户反馈分数（UFP），反馈进入下一状态估计（§4.3 / p.3018） |
| P | Not Addressed | 训练时固定，无在线更新 |

**小结**：**A\* 式前瞻规划**是短时决策的强参考——它已经用"未来反馈"来做策略选择，但反馈是预测的，不是真实闭环更新。

---

### 5. TransESC: Turn-Level State Transition (ACL Findings 2023) — `2023.findings-acl.420.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Not Addressed | 无不确定性建模（全文） |
| C | Indirect | 语义转移捕获话题/情境变化，非显式情境（§1 / p.6726） |
| H | Direct | 显式建模 turn-level 历史转移（§1 / p.6725–6726） |
| E | Indirect | 状态转移图驱动生成，但策略是图中的一个状态而非独立决策层（§4.2 / p.6729–6730） |
| M | Direct | 语义/策略/情绪三类状态 + 七类边的状态转移图（§4.2 / p.6730） |
| F | Direct | 情绪状态跨轮更新（transit-then-interact），反馈影响情绪转移（§4.2 / p.6730） |
| P | Not Addressed | 静态训练，无在线更新 |

**小结**：把"情绪转移"显式建模成图，是**情绪轨迹**的强参考；但缺不确定性、缺在线策略更新。

---

### 6. Can LLMs be Good Emotional Supporter? Preference Bias (ACL 2024) — `2024.acl-long.813.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 用偏好分布方差 B 衡量策略偏置，是决策"可靠性"的代理，非感知不确定性（§3 / p.15234） |
| C | Indirect | 按三阶段（exploration/comfort/action）分情境分析（§4.2 / p.15235） |
| H | Direct | 基于 ESConv 多轮对话（§3 / p.15233） |
| E | Direct | 将策略预测作为独立步骤分析（§3 / p.15233） |
| M | Indirect | 分析 LLM 状态→策略的偏好偏置，但目标是纠偏而非建映射（§5 / p.15237） |
| F | Not Addressed | 不涉及反馈驱动的状态更新（全文） |
| P | Indirect | 提出 external-contact 等纠偏方法，非在线策略更新（§5.2 / p.15238） |

**小结**：诊断了 LLM 的**策略选择偏置**问题，间接支持"需要显式、校准的策略层"这一论点；但不做状态建模，也不做在线更新。

---

### 7. Asking the Right Question at the Right Time (EACL 2024) — `2024.eacl-long.16.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | **Direct** | 显式建模模型不确定性（熵、ensemble 方差、epistemic/aleatoric），并研究其与人类不确定性的关系（§4 / p.260–262） |
| C | Direct | 协作绘图 CoDraw 任务，情境即任务状态（§3 / p.258） |
| H | Direct | 多轮指令对话（§3 / p.258） |
| E | Direct | 独立的 uncertainty-based clarification module（§6 / p.263） |
| M | Direct | 不确定性 → 触发澄清问题（模板化），是明确的状态→动作映射（§6 / p.263） |
| F | Indirect | 澄清后获得答案更新状态，但非情感状态（§6 / p.263） |
| P | Not Addressed | 无在线策略更新（全文） |

**小结**：**七字段中"不确定性"这一环的最直接对标**。它证明"用自身不确定性驱动何时提问"可行，且发现模型不确定性与人类不一致——这对你"要不要用人类标注当监督"是关键警示。但它不是情感领域。

---

### 8. IntentionESC: Intention-Centered Framework (ACL Findings 2025) — `2025.findings-acl.1358.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Not Addressed | 未建模不确定性（全文） |
| C | Direct | 显式建模情境四方面：主要问题及成因、当前情绪感受、需求、关系动态（§3.2 / p.26496） |
| H | Direct | 基于对话历史分析情绪状态（§4.1 / p.26497） |
| E | Direct | 情绪状态分析→意图推断→策略选择三段式，意图是显式中间层（§3 / p.26495–26496） |
| M | Direct | 12 种意图 ↔ 策略的显式映射表（§3.3 / p.26497，Figure 2） |
| F | Indirect | 需求是状态一部分，但反馈驱动的动态更新未显式化（§3.2） |
| P | Not Addressed | 静态推理链，无在线更新 |

**小结**：**"需求"字段的直接对标**——它显式把"需求"作为情绪状态的一方面纳入推理，并用"意图"作为状态到策略的可解释桥梁。但它把需求当确定值，不建模需求的不确定性。

---

### 9. EmoDynamiX: Mixed Emotions & Discourse Dynamics (NAACL 2025) — `2025.naacl-long.81.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | **Direct** | 用 ERC 模型输出的**情绪分布**（label distribution）代替硬标签，显式降低错误传播风险（§4.2.1 / p.1684–1685） |
| C | Indirect | 异构图捕获话语结构（discourse），情境隐含于图结构（§4 / p.1684） |
| H | Direct | 对话历史 + 策略序列构成的异构图（§3 / p.1682） |
| E | Direct | 策略预测与语言生成**解耦**（§1 / p.1678） |
| M | Direct | 情绪节点分布 + 策略节点 → 异构图 → 下一策略分布（§4.3 / p.1685–1686） |
| F | Indirect | 图内情绪-策略交互，但反馈驱动的在线更新未显式化（§4.2） |
| P | Not Addressed | 训练时静态，无在线更新 |

**小结**：**"情绪不确定性"这一环的最佳对标**——它明确用情绪概率分布（而非标签）来建模用户状态，并强调这能减少错误传播。可回溯的异构图也提供了"可解释"的雏形。但仍缺需求维度、缺在线更新。

---

### 10. Emotion Trajectory-aware Retrieval + Markov Anticipation (ACL Findings 2026) — `2026.findings-acl.2127.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 马尔可夫转移概率矩阵 + 高斯分布建模情绪变化，是预测不确定性，非感知不确定性（§3.3 / p.42889–42890） |
| C | Indirect | 人格向量约束情绪转移，作为个体情境（§3.3.2 / p.42889） |
| H | Direct | 情绪轨迹动态记忆 + 层次检索（§3.1–3.2 / p.42889） |
| E | Direct | 独立 strategy planning via active online learning（§3.4 / p.42890） |
| M | Direct | 预期情绪 `En_{t+1}` → 候选策略 → planner 选择（§3.4 / p.42890） |
| F | Direct | 情绪转移随对话更新，预期情绪与实际对比后更新人格向量（§3.3.3 / p.42890） |
| P | **Direct** | active online learning 实时优化 planner（§3.4 / p.42890） |

**小结**：**"在线策略更新"这一环的最佳对标**——active online learning 让 planner 随对话在线优化，且用马尔可夫情绪轨迹做短时情绪预期。但它的"不确定性"是转移概率层面的，未显式区分感知噪声与真实模糊。

---

### 11. S3-ESC: Sequential Strategy Modeling (EMNLP Findings 2026) — `2026.findings-emnlp.1746.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 策略分布 pstr/pseq 的集成（ensemble），隐含决策不确定性（§3.6 / p.37369） |
| C | Not Addressed | 无情境建模（全文） |
| H | Direct | 策略序列历史（SASRec 建模转移）（§3.6 / p.37369） |
| E | Direct | 独立 Sequential strategy predictor + scheduled sampling（§3.5–3.6 / p.37368–37369） |
| M | Indirect | 策略序列 → 下一策略，但非用户状态→策略（§3.6 / p.37369） |
| F | Not Addressed | 无反馈驱动状态更新 |
| P | Not Addressed | 训练时静态 |

**小结**：聚焦策略**序列转移**和训练-推理一致性，工程性强，但几乎不涉及情绪/需求/不确定性/在线更新。

---

### 12. Affective Agent: On-Device Personalized Intervention Reasoning (IEEE, 2026) — `2609.12322v1.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | **Direct** | 明确"under uncertainty"推理，六层复杂度课程 T0–T5 含"multi-factor uncertainty"，报告 ECE 校准（§1 / p.2；Table 1 / p.5；§5.2.1 / p.7） |
| C | Direct | 生理信号 + 环境/日程/任务上下文联合推理（§3 Reasoning Layer / p.3–4） |
| H | Direct | 结构化记忆（短期+长期）演化（§3 Personalization / p.3） |
| E | Direct | 三层架构的独立 reasoning layer，两遍结构化推理（§3 / p.3） |
| M | Direct | 生理证据+上下文+历史 → 结构化决策契约（intervene/wait/abstain）（§3 / p.4） |
| F | Indirect | 记忆随干预历史更新，但非"情感反馈"驱动（§3 / p.3） |
| P | Indirect | 通过 host-managed memory 演化而非重训练实现个性化（§1 / p.2） |

**小结**：**"不确定性 + 可解释 + 策略层"三合一的架构级对标**——明确把置信度校准、结构化可解释决策契约、干预/等待/弃权三类动作做进了闭环。但它面向生理健康干预，不处理情感与需求，且是仿真评估。

---

### 13. Emotion-regulation Choice (Psychological Science, 2011) — `Emotion_regulation_choice.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Not Addressed | 无不确定性建模（全文） |
| C | **Direct** | 情绪强度（low/high intensity）作为情境变量直接决定策略选择（§Abstract / p.1391） |
| H | Not Addressed | 单次试次，无跨轮历史 |
| E | Direct | 明确的策略选择（reappraisal vs distraction）（§Method / p.1392） |
| M | **Direct** | 情绪强度→策略选择的因果映射（低强度→reappraisal，高强度→distraction）（§Results / p.1394，Figure 2） |
| F | Not Addressed | 无反馈驱动的状态更新 |
| P | Not Addressed | 无策略更新 |

**小结**：**"情绪状态→策略"映射的心理学实证基石**——证明策略选择应由情绪强度等情境变量决定。这为你的映射规则提供了可引证的行为学依据，但它是一次性选择，无历史、无不确定性、无在线学习。

---

### 14. JITAIs: Just-in-Time Adaptive Interventions (Annals of Behavioral Medicine, 2018) — `abm_52_6_446.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | Indirect | 提及个体状态"rapidly, unexpectedly"变化，但未形式化不确定性（§Motivation / p.447） |
| C | **Direct** | 情境（内部状态+外部情境）是 JITAI 核心（§Key Components / p.448–450） |
| H | Direct | 持续监测个体动态状态（§Adaptation / p.448） |
| E | Direct | 明确的 decision rules / decision points 组件（§Key Components / p.448） |
| M | Direct | tailoring variables + decision rules 显式定义状态→干预映射（§Key Components / p.448–449，Table 1） |
| F | Direct | 干预后状态持续监测，反馈进入下一决策点（§Key Components / p.448） |
| P | Indirect | 决策规则理论上可随时间调整，但本文是设计框架非实现（§Conclusion / p.458） |

**小结**：**"自适应干预"的概念总框架**——tailoring variables、decision rules、decision points 这套术语是你策略选择机制的理论坐标系。它是框架论文，不做不确定性建模。

---

### 15. Adapting Virtual Agent Interaction Style with RL (Frontiers in Digital Health, 2026) — `fdgth-7-1680605.pdf`

| 字段 | 标注 | 证据位置 |
|---|---|---|
| U | **Direct** | Thompson Sampling 用 Beta 分布维护对每个交互风格成功率的**信念**，显式建模选择不确定性（§2.2.2 / p.3，Equation 2–3） |
| C | Indirect | 情境通过面部表情情感推断隐含（§2.2.1 / p.3） |
| H | Direct | 跨交互轮次的奖励累计（a_i, b_i 计数）（§2.2.2 / p.3） |
| E | Direct | 独立 Interaction Style Selection 模块（multi-armed bandit）（§2.2.2 / p.3） |
| M | Indirect | 情感（valence）→ 风格选择，但映射是 RL 学出来的隐式，非显式规则（§2.2.2 / p.3） |
| F | Direct | 用户情感反应（正/负）更新 Beta 分布参数（§2.2.2 / p.3，Equation 2） |
| P | **Direct** | Thompson Sampling 在线贝叶斯更新策略（§2.2.2 / p.3–4） |

**小结**：**"反馈驱动在线策略更新"的工程级对标**——用 Thompson Sampling 显式建模每个策略的信念不确定性，并根据用户情感反馈在线更新。但它只区分两种交互风格、无需求维度、无可解释决策痕迹，情感只是二值正负反馈。

---

## 七字段覆盖总览

| 论文（缩写） | U | C | H | E | M | F | P |
|---|---|---|---|---|---|---|---|
| ESCA (AAAI26) | Ind | **D** | **D** | **D** | **D** | **D** | Ind |
| ESConv (ACL21) | NA | Ind | **D** | **D** | **D** | **D** | NA |
| MISC (ACL22) | Ind | Ind | **D** | Ind | Ind | Ind | NA |
| MultiESC (EMNLP22) | Ind | Ind | **D** | **D** | **D** | **D** | NA |
| TransESC (ACL23) | NA | Ind | **D** | Ind | **D** | **D** | NA |
| PreferenceBias (ACL24) | Ind | Ind | **D** | **D** | Ind | NA | Ind |
| ClarificationQ (EACL24) | **D** | **D** | **D** | **D** | **D** | Ind | NA |
| IntentionESC (ACL25) | NA | **D** | **D** | **D** | **D** | Ind | NA |
| EmoDynamiX (NAACL25) | **D** | Ind | **D** | **D** | **D** | Ind | NA |
| MarkovAnticipation (ACL26) | Ind | Ind | **D** | **D** | **D** | **D** | **D** |
| S3-ESC (EMNLP26) | Ind | NA | **D** | **D** | Ind | NA | NA |
| AffectiveAgent (IEEE26) | **D** | **D** | **D** | **D** | **D** | Ind | Ind |
| EmotionRegChoice (2011) | NA | **D** | NA | **D** | **D** | NA | NA |
| JITAI (2018) | Ind | **D** | **D** | **D** | **D** | **D** | Ind |
| RL-InteractionStyle (2026) | **D** | Ind | **D** | **D** | Ind | **D** | **D** |

> 图例：**D** = Direct，Ind = Indirect，NA = Not Addressed，NR = Not Reported（本批无 NR）。

---

## 关键结论：Selection 2 的研究空白

对照七字段，**没有一篇论文同时覆盖全部七个字段**。逐字段看：

1. **Uncertainty（不确定性）**：只有 4 篇 Direct（ClarificationQ、EmoDynamiX、AffectiveAgent、RL-InteractionStyle），且**无一在情感支持对话场景中同时建模情绪、需求与不确定性**。这是最硬的空白。

2. **Context（情境）**：多数 Direct/Indirect，已较成熟，非差异化点。

3. **History/Trajectory（历史）**：几乎全部 Direct，高度成熟，非差异化点。

4. **Explicit Strategy Layer（策略层）**：多数 Direct，说明"独立策略层"已是共识，但你论文的增量应是"策略层**吃进不确定性**"，而非策略层本身。

5. **State-to-Strategy Mapping（映射）**：多数 Direct，成熟。

6. **Feedback Enters Next State（反馈进入下一状态）**：约半数 Direct，中等成熟。

7. **Policy Updated Online（在线更新）**：仅 2 篇 Direct（MarkovAnticipation、RL-InteractionStyle），且都**不兼具"情绪+需求+不确定性+可解释"**。这是第二硬的空白。

**一句话定位**：现有工作分别在「不确定性驱动的策略选择」「需求感知的推理链」「情绪轨迹建模」「在线策略更新」四个象限各自有了点，但**没有任何一篇在"短时交互"这个尺度下，把"情绪 + 需求 + 不确定性"三者同时作为策略选择的输入，并给出可解释、可在线更新的闭环**。这就是 Selection 2 的独特研究价值。

---

## 附：证据位置索引（可回溯）

| 论文 | 关键证据章节 |
|---|---|
| ESCA | §4 Strategy Planner（p.4）、§5.3 Case Study（p.8） |
| ESConv | §3 ESC Framework（p.3471–3472）、§4 Dataset（p.3475） |
| MISC | §3 Mixed Strategy（p.310–311） |
| MultiESC | §4.3 Lookahead（p.3017–3018） |
| TransESC | §4.2 State Transition（p.6729–6730） |
| PreferenceBias | §3 Preference（p.15234）、§5.2（p.15238） |
| ClarificationQ | §4 Computing Uncertainty（p.260）、§6（p.263） |
| IntentionESC | §3.2 Aspects（p.26496）、§3.3 Mapping（p.26497） |
| EmoDynamiX | §4.2.1 Mixed Emotion（p.1684）、§4.3（p.1685） |
| MarkovAnticipation | §3.3 Markov（p.42889）、§3.4 Active Online Learning（p.42890） |
| S3-ESC | §3.5–3.6（p.37368–37369） |
| AffectiveAgent | §3 Reasoning Layer（p.3–4）、Table 1（p.5）、§5.2.1（p.7） |
| EmotionRegChoice | §Results（p.1394，Figure 2） |
| JITAI | Table 1 Key Terms（p.448–449） |
| RL-InteractionStyle | §2.2.2 Thompson Sampling（p.3，Equation 2–3） |
