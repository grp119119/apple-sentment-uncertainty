# International Journal of Human-Computer Interaction 文献调研笔记

## 1. 期刊方向与文献筛选范围

International Journal of Human-Computer Interaction（IJHCI）关注人类与交互式计算系统之间的关系，研究范围涵盖：

- Human-Computer Interaction
- Adaptive User Interfaces
- User Experience
- Cognitive and Ergonomic Aspects
- Social and Health Aspects of Interactive Computing

期刊接受实证研究、定量研究、定性研究以及交互系统设计与评价。

本次文献筛选围绕自适应情感智能体（Adaptive Affective Agent）的研究方向展开，重点关注以下四个领域：

1. **情感感知与自适应交互**：通过感知用户状态，动态调整系统的交互行为。
2. **情感智能体设计**：具有情感理解和共情能力的交互式智能体。
3. **交互策略与行为决策**：系统如何决定回应内容、介入时机和表达方式。
4. **用户实验与评价**：如何验证自适应交互策略对用户体验的影响。

当前研究方法的主要技术路线为：

Multimodal Affect Perception → Uncertainty Modeling → Adaptive Intervention Policy → Interaction Realization → User Feedback。

---

## 2. 高度相关的研究论文

### 2.1 Empathetic Conversational Agents: Utilizing Neural and Physiological Signals for Enhanced Empathetic Interactions

- **发表年份**：2026
- **卷期**：Volume 42, Issue 6
- **页码**：4555–4579
- **作者**：Nastaran Saffaryazdi, Tamil Selvan Gunasekaran, Kate Loveys, Elizabeth Broadbent, Mark Billinghurst
- **DOI**：[10.1080/10447318.2025.2540500](https://doi.org/10.1080/10447318.2025.2540500)

**研究内容**

研究将神经和生理信号引入 Conversational Agent 的感知模块，实现实时情绪检测，并将检测结果用于生成具有共情能力的回应。

**与当前研究的关联**

该研究与多模态情感感知驱动的自适应交互技术路线较为接近。

| 研究维度 | 论文方法 | 当前研究方法 |
|---|---|---|
| 输入信号 | Neural / Physiological Signals | Audio / Visual / Text |
| 情感分析 | Emotion Detection | Affect Estimation |
| 交互生成 | Empathetic Response | Adaptive Intervention |
| 系统形式 | Conversational Agent | Affective Agent |

**重点关注**

- 多模态信号如何接入智能体。
- 感知模块与回复生成模块如何衔接。
- 如何验证实时情感交互效果。

需要注意，该研究主要关注情感感知与共情交互，并不等同于显式的不确定性感知策略。

### 2.2 ZzzMate: Designing an Empathetic Chatbot for Addressing Self-Conscious Emotions for Sleep Adherence

- **发表年份**：2026
- **卷期**：Volume 42, Issue 14
- **页码**：11170–11195
- **作者**：Xiao Tang, Zhuying Li, Xin Sun, Xuhai Xu, Min-Ling Zhang
- **DOI**：[10.1080/10447318.2025.2589503](https://doi.org/10.1080/10447318.2025.2589503)

**研究内容**

研究设计了 ZzzMate，一种能够识别用户自我意识情绪（如羞愧、内疚、尴尬、自豪）的移动端聊天机器人。

系统将情绪识别结果、睡眠目标和共情策略交给 LLM，生成个性化信息。

实验采用三周实地研究，共 27 名参与者，对比 ZzzMate、Baseline LLM 和简单通知系统。

研究结果显示，ZzzMate 在用户参与度、动机、自我效能和睡眠依从性方面表现更好。

**与当前研究的关联**

其系统结构与当前研究存在明显相似性：

Emotion + Goal + Strategy → LLM

当前研究进一步考虑：

Affect + Need + Uncertainty + Context + History → Policy → LLM

**重点关注**

- 如何将情绪识别结果转化为交互策略。
- 如何约束 LLM 生成个性化回应。
- 如何设计真实环境下的系统对照实验。

该论文对自适应情感智能体的系统架构和实验设计具有较高参考价值。

### 2.3 ECG-Based AI Emotion Recognition for User Journey Mapping in UX Evaluation

- **发表年份**：2026
- **卷期**：Volume 42, Issue 20
- **页码**：17616–17639
- **作者**：Ming-Chuan Chiu, Hao Huang, Meng-Chun Kao
- **DOI**：[10.1080/10447318.2026.2626819](https://doi.org/10.1080/10447318.2026.2626819)

**研究内容**

研究提出一种基于 ECG 情绪识别的 UX 评价框架，将用户交互过程中的情绪变化映射到 User Journey Map。

研究使用 30 名参与者，对比两款移动端应用。研究报告指出，该方法识别出的 UX 痛点比传统回顾式 Journey Map 多 41%。

**与当前研究的关联**

该研究对情绪轨迹记录与设计学评价具有参考价值。

重点包括：

- 如何将连续情绪状态转化为用户旅程。
- 如何记录交互过程中的情绪变化。
- 如何将情绪数据转化为设计评价依据。

尤其值得关注其 User Journey Mapping 方法，可为当前研究的 History 和 User Journey 设计提供参考。

### 2.4 Inferring Goal-Directed Cognitive States from Everyday Smartphone Interaction for Adaptive Human–Computer Interaction

- **发表年份**：2026
- **发表时间**：June 15, 2026（Online）
- **作者**：Eunbi Kim, Daehee Park, John Lee, Jeong Min Kim, Serin Ko, Yongwook Kim, Sanghak Lee
- **DOI**：[10.1080/10447318.2026.2684306](https://doi.org/10.1080/10447318.2026.2684306)

**研究内容**

研究通过日常智能手机行为数据推断用户的认知生产力状态，提出 Digital Cognitive Productivity Index（DCPI）。

研究采用两周实地数据，涉及 100 名参与者，并将推断结果用于自适应交互系统，调整交互时间、模态和反馈策略。

**与当前研究的关联**

该研究涉及用户状态推断与自适应交互之间的映射关系。

核心问题是：如何将可观测的用户行为转化为能够驱动交互调整的状态变量？

与当前研究的技术逻辑相似：

User State → Adaptive Policy

**重点关注**

- 用户状态指标如何构建。
- 如何通过真实数据验证状态指标。
- 如何将状态指标接入 Adaptive HCI。

### 2.5 Voices that Care Differently: Understanding the Effectiveness of a Conversational Agent with an Alternative Empathy Orientation and Emotional Expressivity in Mitigating Verbal Abuse

- **发表年份**：2022
- **卷期**：Volume 38, Issue 12
- **页码**：1153–1167
- **作者**：HyoJin Chin, Mun Yong Yi
- **DOI**：[10.1080/10447318.2021.1987680](https://doi.org/10.1080/10447318.2021.1987680)

**研究内容**

研究比较了不同共情方向（Other-oriented / Self-oriented）以及不同情绪表达方式的语音智能体。

实验涉及 98 名参与者，研究发现用户对智能体的评价受到语言内容和声音特征的明显影响。

**与当前研究的关联**

该研究关注智能体应该采取何种共情姿态，以及不同表达策略如何影响用户体验。

与当前研究中的以下变量存在关联：

- Epistemic Style
- Support Action
- Intensity

尤其值得关注策略决策与语言表达之间的解耦设计。

---

## 3. 交互策略与用户评价相关研究

### 3.1 Understanding the Empathetic Reactivity of Conversational Agents: Measure Development and Validation

- **发表年份**：2024
- **卷期**：Volume 40, Issue 22
- **页码**：6845–6863
- **作者**：Bumho Lee, Mun Yong Yi
- **DOI**：[10.1080/10447318.2023.2270665](https://doi.org/10.1080/10447318.2023.2270665)

**研究内容**

研究提出并验证了 Agent Empathic Reactivity Index（AERI），用于评价对话智能体对用户情感需求的反应能力。

主要包括四个维度：

- Empathic Concern：共情关怀
- Perspective-Taking：观点采择
- Fantasy：想象能力
- Personal Distress：个人痛苦

研究通过多轮预测试和问卷调查验证量表的心理测量属性。

**与当前研究的关联**

该论文主要提供情感交互评价体系方面的参考。

当前研究可以进一步考虑：

- Perceived Understanding
- Interaction Appropriateness
- Perceived Intrusiveness
- Comfort
- User Autonomy

AERI 可以作为评价维度的参考，但不能直接替代上述全部指标。

### 3.2 Examining the Content and Form of Supportive Conversations with Chatbots

- **发表年份**：2025
- **卷期**：Volume 41, Issue 20
- **页码**：12999–13011
- **作者**：Jingbo Meng, Stephen A. Rains, Jiaqi Qin, Minjin Rheu
- **DOI**：[10.1080/10447318.2025.2467450](https://doi.org/10.1080/10447318.2025.2467450)

**研究内容**

研究分析了 114 段支持性对话，共 1,232 条话语。

实验比较了不同类型的聊天机器人：

- Expert vs. Novice
- High Contingent vs. Low Contingent
- Human Support Provider

研究识别了五种支持性对话序列，并分析不同聊天机器人如何影响用户的表达和互动过程。

**与当前研究的关联**

该研究可为多轮交互设计和 History 反馈机制提供参考。

重点包括：

- 对话应该如何分阶段。
- 不同交互策略如何影响用户表达。
- 如何评价完整对话，而不仅仅评价单条回复。

### 3.3 Can You Read Between the Lines?: A Comparison of Human and ChatGPT As Support Providers

- **发表年份**：2026
- **卷期**：Volume 42, Issue 13
- **页码**：10344–10364
- **作者**：Lisa Jihyun Hwang, Rachel McKenzie, Bo Feng, Wenjing Pan
- **DOI**：[10.1080/10447318.2025.2584724](https://doi.org/10.1080/10447318.2025.2584724)

**研究内容**

研究通过两项研究比较人类和 ChatGPT 提供支持性回应的能力。

研究改变用户表达中的自我披露程度、语言能动性和因果描述，观察支持质量如何变化。

研究发现，ChatGPT 能够提供一定质量的支持，但相较于人类，其对用户表达细微差异的适应能力较弱。

**与当前研究的关联**

该研究涉及 LLM 支持能力及其对用户表达差异的适应性。

其核心启示是：LLM 能够生成共情语言，并不代表其能够根据用户状态恰当地调整交互行为。

这为独立 Adaptive Policy 的设计提供了研究依据，也说明单纯依赖 LLM 自主决定回复策略可能存在局限。

### 3.4 Adopting Chatbots for Emotional Support: Empirical Evidence from Hong Kong

- **发表年份**：2026
- **卷期**：Volume 42, Issue 1
- **页码**：580–596
- **作者**：Yu-li Liu, Xiaofen Ma, Chuling Song, Dongpeng Huang, Luyan Huang
- **DOI**：[10.1080/10447318.2025.2508911](https://doi.org/10.1080/10447318.2025.2508911)

**研究内容**

研究采用混合研究设计：

- 两组焦点访谈，N=13。
- 问卷调查，N=1,041。

研究探讨用户使用聊天机器人获取情感支持的意愿及其影响因素。

研究发现，陪伴感、愉悦体验和安全感会影响用户使用意愿；隐私和非评判性环境也是重要因素。

**与当前研究的关联**

该研究可为用户实验的评价维度提供参考，包括：

- 用户是否感觉安全。
- 用户是否愿意继续交互。
- 用户是否认为 Agent 尊重自身边界。
- 公共与私密环境是否影响用户接受介入的意愿。

这些内容与当前研究中的 Privacy、Receptive 等 Context 变量存在关联。

### 3.5 How AI Alleviates Woes: The Impact of Chatbot Relational Cues on Emotional Interaction Experiences

- **发表年份**：2026
- **卷期**：Volume 42, Issue 16
- **作者**：Yibo Xiang, Ruolei Gu, Zhuo Chen, Tian Gan, Yan Zheng
- **DOI**：[10.1080/10447318.2025.2601286](https://doi.org/10.1080/10447318.2025.2601286)

**研究内容**

研究通过混合方法探讨聊天机器人中的关系线索（Relational Cues）如何影响情感交互体验。

第一项实验涉及 196 名参与者，发现关系线索能够影响：

- Emotional Arousal
- System Usability
- Emotional Attachment
- Human-AI Trust

研究还考察了 Mind Perception 的调节作用。

**与当前研究的关联**

该研究有助于理解 Agent 的表达方式与用户心理体验之间的关系。

尤其值得关注：在相同策略内容下，采用不同表达姿态是否会产生不同的交互体验。

---

### 4.1 优先精读论文

建议优先精读以下六篇：

1. Empathetic Conversational Agents
2. ZzzMate
3. Inferring Goal-Directed Cognitive States
4. Examining the Content and Form of Supportive Conversations with Chatbots
5. Can You Read Between the Lines?
6. Adopting Chatbots for Emotional Support

这六篇分别涉及多模态感知、情感策略设计、自适应机制、多轮交互、LLM 对照实验和用户评价，能够覆盖当前研究方法的主要组成部分。

---
