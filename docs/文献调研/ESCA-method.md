# ESCA: An Emotional Support Conversation Agent 论文阅读梳理：从方法、训练到实验评估

```text
这个文档用于解释这篇论文
```

---

## 1. 论文要解决的总体问题

Emotional Support Conversation（ESC）希望通过多轮对话缓解用户的负面情绪。

作者认为，一个 ESC 系统要做好两件连续的事：

1. **Strategy Planning：当前应采取哪种支持策略？**
2. **Response Generation：如何把该策略有效表达为自然语言回复？**

例如：

```text
用户：我失业了，不知道下一步该怎么办。

策略规划：
Providing Suggestions

回复生成：
你可以先联系职业咨询师或招聘顾问，了解近期适合的岗位；
同时更新简历，并把本周能完成的求职任务拆成几个小步骤。
```

如果系统只完成第一步，虽然预测出了 `Providing Suggestions`，最终回复却只是“希望你不要太担心”，那么策略没有真正落实到文本中。

作者的核心观点是：

> 情感支持系统的效果，取决于“策略是否选得合理”以及“回复是否充分表达该策略”两个环节。

作者提出 ESCA，用一个 Strategy Planner 改进策略选择，用一个 Prompt Generator 改进策略表达 [[cite:Q_1igljf4,Q_0zbou55]]。

---

## 2. ESCA 怎么理解？是方法的名字还是LLM的名字？

ESCA、PAL、CauESC、D2RCU、COOPER、DKPE 都是**方法名或系统名**，不是某个具体 LLM 的名称。

可以按层级区分：

```text
完整方法 / 系统
├─ ESCA
├─ PAL
├─ CauESC
├─ D2RCU
├─ COOPER
└─ DKPE

底座模型 / Backbone
├─ LLaMA2-7b-chat
├─ BlenderBot-small
├─ LLaMA-13b
├─ RoBERTa-large
└─ BART 等

他们都有具体功能模块
├─ Strategy Planner
├─ Prompt Generator
├─ Knowledge Retriever
├─ Persona Extractor
└─ Multi-Agent Coordinator
```

对于 ESCA：

```text
ESCA
├─ Base LLM：LLaMA2-7b-chat
│   └─ 负责状态抽取和最终自然语言回复生成
│
├─ Strategy Planner：基于 RoBERTa-large
│   └─ 负责预测当前应使用哪种 support strategy
│
└─ Prompt Generator
    └─ 负责产生 soft prompt，引导冻结的 Base LLM 更好表达策略
```

论文说明，ESCA 的 Strategy Planner 使用 RoBERTa-large；`LLaMA2-7b-chat` 用于状态抽取和回复生成 [[cite:Q_0jtulra]]。
```text
解释 RoBERTa-large
Strategy Planner 是一个策略分类器，其底座 RoBERTa-large 属于 BERT 系的编码器（Encoder-only）预训练语言模型（约 3.55 亿参数）
```
---

## 3. Strategy Planner：解决“此刻应该怎么支持用户”

### 3.1 support strategy 是什么

support strategy 可以理解为当前回合应采取的“沟通动作”。

例如：

| Support Strategy | 作用 |
|---|---|
| Affirmation and Reassurance | 确认用户感受、给予安慰和支持 |
| Question | 通过提问帮助用户展开表达或澄清情况 |
| Providing Suggestions | 提供具体、可执行的建议 |
| Reflection of Feeling | 反映和概括用户的情绪 |
| Information | 提供相关信息 |

### 3.2 为什么只看上下文不够

作者认为，合适的策略取决于用户的当前状态。

ESCA 建模了四类 seeker state：

1. `Emotion Intensity`：负面情绪强度，1 到 5 分；
2. `Trust Degree`：用户对支持者的信任程度；
3. `Dialogue Behavior`：用户当前话语行为，例如提问、情绪陈述、事实陈述；
4. `Stage of Change`：用户处于行为改变的哪个阶段，例如 contemplation、preparation。[[cite:Q_1b2lq73,Q_1v3cufl,Q_0q3abje]]

作者的直觉是：

```text
情绪高 + 信任低 + 对话早期
        ↓
先安慰、确认感受更合适

信任提高 + 用户开始询问行动方案 + 准备改变
        ↓
提供建议更合适
```

作者据此认为，策略选择应该综合用户状态，而不是只从对话文本中预测一个策略标签 [[cite:Q_16xr5f9,Q_0v8c7vr]]。

### 3.3 数据从哪里来-Dataset

原始 ESConv 数据集没有完整提供这些状态标签,所以要扩展标注字段。

作者通过多个 LLM 按统一规则给 ESConv 自动添加状态标签：

```text
原始 ESConv 对话
        ↓
LLM 自动标注 emotion / trust / behavior / stage
        ↓
多个 LLM 独立标注并投票
        ↓
得到 enriched ESConv
        ↓
训练 state-aware Strategy Planner
```

论文使用 Qwen2.5-72B、LLaMA3.3-70B 和 DeepSeek-distill-llama-70B 独立标注；结果不一致时引入 DeepSeek-R1 作最终判断 [[cite:Q_08wm5ma,Q_1ht8slv]]。

---

## 4. Prompt Generator：解决“怎样把策略真正说出来” (不理解的话，可以把它理解为prompt质量提高器)

### 4.1 它不等于一个完整 LLM

Prompt Generator（PG）不直接生成最终的自然语言回复。

它更接近一个可训练的 neural adapter，输入对话、策略 instruction 和外部知识，输出一组连续向量，即 **soft prompt**。

```text
Prompt Generator
输入：Dialogue + Instruction + Knowledge
输出：soft prompt 向量

Base LLM
输入：soft prompt + Dialogue
输出：最终的自然语言支持性回复
```

论文中的 PG 使用 learnable query embeddings、self-attention、cross-attention 和 FFN，从对话、知识与指令中提取信息，输出 instruction-related 和 knowledge-related soft prompt [[cite:Q_1g0yozj,Q_0ntxxml]]。

### 4.2 什么是 soft prompt

普通 prompt 是人可读的文字，例如：

```text
请使用 Providing Suggestions 策略，给用户提供具体建议。
```

soft prompt 是一段可学习的向量序列。

```text
普通 Prompt：
自然语言文本，可直接读写和修改

Soft Prompt：
连续向量，模型可学习，人通常无法直接解释
```

PG 的作用可以概括为：

> 根据当前用户、对话上下文、策略要求和检索知识，自动构造一个更能控制 LLM 输出行为的 soft prompt。

因此，把 PG 称为“提示词质量提高器”可以帮助理解，但更准确的说法是：

> PG 是一个 strategy-aware soft-prompt adapter。

### 4.3 为什么需要 PG

仅向 LLM 输入一条简短策略指令，可能出现“策略标签”和“实际回复”不一致的问题。

例如：

```text
预测策略：Providing Suggestions

弱策略表达：
我理解你的困难，希望一切都会好起来。

较强策略表达：
你可以先联系职业咨询机构，了解可申请的岗位；
再把简历更新和投递岗位拆分为本周可完成的任务。
```

前一句有安慰意味，但没有落实“提供建议”的策略；后一句才清楚地执行了策略。

作者认为，通用 LLM 没有专门学习 ESC 场景中各类支持策略的表达方式，简单 prompt 难以充分激发其能力 [[cite:Q_03l04e9,Q_0tf4a4d]]。

### 4.4 PG 使用什么知识

作者按策略类型使用不同的知识来源：

| 策略类型 | 例子 | 知识来源 |
|---|---|---|
| Information-related | Providing Suggestions、Information | PsyQA |
| Emotion-related | Affirmation and Reassurance、Reflection of Feeling | ER |
| Context-related | Question、Restatement | Base LLM 对当前话题的摘要 |

其中，PsyQA 和 ER 中的知识通过向量检索获得；系统根据 seeker 当前 utterance 与知识库条目的语义相似度取 Top-k 结果 [[cite:Q_1gn7vx6,Q_1hwizoh,Q_0gqksvf]]。

---

## 5. 为什么 Base LLM 冻结，仍然能够优化回复

ESCA 的 Base LLM 是冻结的。

这意味着训练过程中，作者不直接修改 LLaMA2-7b-chat 的模型参数；监督训练阶段更新的是 Prompt Generator 参数 [[cite:Q_1ouqcq2]]。

可以用软件工程类比理解：

```text
冻结的 Base LLM
≈ 一个不能修改源码的第三方服务

Prompt Generator
≈ 部署在服务输入端的、可训练的适配器

Soft Prompt
≈ 适配器构造的控制信号
```

完整链路如下：

```text
用户对话 + 当前策略 + 检索知识
                ↓
        Prompt Generator
                ↓
           Soft Prompt
                ↓
      冻结的 Base LLM
                ↓
         最终支持性回复
```

PG 虽然不改变 Base LLM 的参数，却能通过改变其输入表示，影响 Base LLM 的注意力计算与后续 token 生成分布。

---

## 6. Online RL：如何进一步训练 Prompt Generator

### 6.1 强化学习的直观理解

Supervised Fine-Tuning（SFT）主要学习“接近训练集的参考回复”。

```text
输入对话
    ↓
生成回复
    ↓
与 golden response 对齐
```

Reinforcement Learning（RL）通过“采取动作后得到奖励”来学习。

```text
当前状态
    ↓
采取动作
    ↓
观察结果
    ↓
获得 reward
    ↓
增加高 reward 动作出现的概率
```

### 6.2 ESCA 中 RL 的对象

ESCA 的 online RL 优化对象依然是 Prompt Generator。

| RL 概念 | 在 ESCA 中的含义 |
|---|---|
| State | 对话 $D_t$、知识 $K_t$、策略 instruction $I_t$ |
| Action | Prompt Generator 输出的 soft prompt |
| Policy | Prompt Generator |
| Environment | seeker 与 ESCA 的模拟多轮对话 |
| Reward | 回复对既定策略的表达质量 |
| Critic | 进行评分的 LLM |
| 更新对象 | Prompt Generator 与 value network |
| 冻结对象 | Base LLM |

作者让 LLM agent 模拟 seeker，与 ESCA 进行多轮交互；另一个 LLM critic 判断回复是否执行了策略。策略表达良好、较差、未遵循策略时，reward 分别是 1、0.5、0 [[cite:Q_0d2hrrw,Q_053mb1m]]。

### 6.3 “online” 在这里是什么意思

这里的 online 不表示系统部署后从真实用户身上持续学习。

论文中的 online 指训练时系统会动态产生新的模拟对话轨迹：

```text
从训练集抽取情境
        ↓
LLM 模拟 seeker
        ↓
ESCA 产生回复
        ↓
LLM critic 打分
        ↓
PPO 更新 Prompt Generator
        ↓
继续生成下一批交互轨迹
```

实验中，作者使用 LLaMA3.3-70b-instruct 模拟 seeker 回复并给出 critic 值 [[cite:Q_1knfj1v]]。

### 6.4 PPO 的作用

PPO 是一种常用 RL 算法。

直观作用：

> 当某类 soft prompt 更容易让 Base LLM 生成“正确执行策略”的回复时，PPO 会提高 PG 输出这类 soft prompt 的倾向；同时限制单次参数更新幅度，降低训练过程不稳定的风险。

论文用 PPO 优化 PG，并训练 value network 估计当前状态下未来可获得的累计 reward [[cite:Q_053mb1m,Q_0ydm1le]]。

---

## 7. ESCA 的端到端运行流程

```text
Dialogue History
        ↓
Base LLM 抽取 seeker state
        ↓
Strategy Planner
        ↓
预测 support strategy
        ↓
生成 strategy instruction + 检索相关知识
        ↓
Prompt Generator
        ↓
生成 soft prompt
        ↓
Frozen Base LLM
        ↓
输出最终支持性回复
```

论文将 ESCA 描述为 Strategy Planner、Prompt Generator 和 Base LLM 的组合系统 [[cite:Q_14q41p3]]。

---

## 8. 作者如何从宏观上验证方法有效

作者的实验结构可以概括为四层：

```text
整体性能：
ESCA 是否更好？

    ↓

子任务性能：
回复生成是否更好？
策略规划是否更好？

    ↓

消融实验：
state、knowledge、PG、online RL 是否分别有贡献？

    ↓

案例分析：
系统是否展示出 state → strategy → response 的过程？
```

---

## 9. 回复生成实验：Table 1 和 Table 2

### 9.1 自动指标：分别在测什么

| 指标 | 大致测量内容 | 指标高意味着什么 | 指标无法直接说明什么 |
|---|---|---|---|
| BLEU-3 / BLEU-4 | 与 golden response 的连续词组重合程度 | 更接近参考回复的措辞 | 真实帮助性、共情质量、事实正确性 |
| ROUGE-L | 最长公共子序列重合 | 更接近参考回复的词序和内容结构 | 是否真正给出有效建议 |
| Distinct-1 | 不重复单词比例 | 用词更不重复 | 内容一定相关或有帮助 |
| Distinct-2 | 不重复二元词组比例 | 短语模板更不重复 | 情绪支持一定更有效 |
| Distinct-3 | 不重复三元词组比例 | 更长表达片段更丰富 | 策略一定被正确执行 |

论文使用 BLEU-3、BLEU-4、ROUGE-L 衡量生成回复和 golden response 的相似性；使用 Distinct-1、2、3 衡量回复多样性 [[cite:Q_15njwis]]。

### 9.2 Distinct 怎么计算

常见计算方式：

$$
\text{Distinct-}n =
\frac{\text{不同的 }n\text{-gram 数}}
{\text{全部 }n\text{-gram 数}}
$$

例子：

```text
回复 1：I understand your feeling.
回复 2：I understand your problem.
```

对于 unigram：

```text
全部词：
I / understand / your / feeling / I / understand / your / problem

总数：8
不重复词：
I / understand / your / feeling / problem

不重复数：5
```

因此：

$$
\text{Distinct-1} = \frac{5}{8}=62.5\%
$$

直观理解：

```text
Distinct 高：
模型较少反复使用固定句式或词组

Distinct 低：
模型容易反复说“我理解你”“不要担心”等模板化内容
```

Distinct 高只能说明表达更不重复，不能单独证明回复更有帮助。

### 9.3 ESCA 的自动指标结果

Table 1 中，ESCA 的 Distinct-1、Distinct-2、Distinct-3 分别为 6.15、30.51、55.82，是表内最高；其 BLEU-3、BLEU-4、ROUGE-L 分别为 4.24、2.50、17.87 [[cite:Q_0mvg6cz]]。

作者将较高的 Distinct 分数解释为 ESCA 的回复更 content-rich [[cite:Q_1f0pvg2]]。

读这些结果时，更稳妥的结论是：

> 在该数据集和这些自动指标下，ESCA 的表达多样性较高，并与人工参考回复保持一定程度的词面相似性。

不应直接推导出：

```text
Distinct 更高
→ 系统一定更有共情
→ 系统一定更安全
→ 系统一定能改善真实用户心理状态
```

---

## 10. 人工偏好评估：Table 2 如何理解

### 10.1 评估流程

作者随机选取 100 个测试集对话，由三名标注者比较 ESCA 与基线模型的生成回复；评价维度包括：

- `Suggestion`：建议质量；
- `Identification`：对用户状态与感受的理解；
- `Comforting`：安慰能力；
- `Overall`：总体表现。

若三名标注者结果完全不一致，作者加入第四名标注者裁决 [[cite:Q_0m6exq7]]。

### 10.2 Win / Lose / Tie 是什么

以 ESCA 和 D2RCU 的 `Comforting` 比较为例：

```text
Win = 53%
Lose = 37%
Tie = 10%
```

表示在 100 个样本的比较中：

```text
53%：评估者认为 ESCA 更好
37%：评估者认为 D2RCU 更好
10%：评估者认为两者相当
```

ESCA 对 D2RCU 的 `Overall` 比较是 Win 50%、Lose 44%、Tie 6%；对 COOPER 的 `Overall` 比较是 Win 70%、Lose 18%、Tie 12% [[cite:Q_0mvg6cz]]。

### 10.3 人工评估是否意味着可能数据造假

人工评估存在主观性和复现难度，但“有人工评估”不能直接推断数据造假。

需要区分：

| 问题 | 含义 |
|---|---|
| 主观性 | 不同人对“更有共情”“更好建议”的判断可能不同 |
| 实验质量有限 | 标注说明不够细、样本太少、盲评不足、未公开原始记录 |
| 数据造假 | 虚构标注记录、篡改结果或故意删除不利数据 |

这篇论文报告 Fleiss’ kappa 为 0.42，作者将其解释为 fair agreement [[cite:Q_0o8br3h]]。

这意味着评估者存在一定共识，但分歧仍较明显。更适合的解读是：

> 人工评估为“ESCA 更受偏好”提供了补充证据；它无法单独严格证明 ESCA 在真实情感支持场景中更有效。

审查人工评估时，可以固定问：

1. 是否 blind evaluation？
2. 回复顺序是否随机化？
3. 标注者是谁，是否有相关专业背景？
4. 是否公开评价 rubric？
5. 是否公开逐样本标注结果？
6. 是否报告一致性与统计显著性？
7. 结果差距是否足够大？

---

## 11. 策略规划实验：Table 3 在验证什么

作者用两个指标评价多轮任务效果：

| 指标 | 含义 | 方向 |
|---|---|---|
| AT（Average Turn） | 达到目标平均需要多少轮对话 | 越低越好 |
| SR@10 | 最多 10 轮内达到目标的成功率 | 越高越好 |

论文中，ESCA 的 AT 为 8.96，SR 为 47.44%；DPDP(LLaMA-13b) 的 AT 为 9.58，SR 为 32.31% [[cite:Q_07ksgew]]。

作者以此支持：

```text
多维 seeker state
        ↓
更合理的 strategy planning
        ↓
更高的目标达成成功率
        ↓
更少的平均对话轮数
```

但还要注意：论文使用 LLaMA3.3-70b-instruct 在每回合判断对话目标是否达成 [[cite:Q_1cfi3vd]]。

因此，SR 反映的是：

> 在该 LLM judge、该 prompt 和该模拟交互设置下，系统更常被判定为成功。

它不直接等同于真实用户的情绪一定得到缓解。

---

## 12. 消融实验：Table 4 是机制证据

消融实验的核心思路：

```text
完整系统表现较好
        ↓
移除一个组件
        ↓
如果性能下降
        ↓
该组件可能确实带来了独立贡献
```

ESCA 的消融组件包括：

| 组件 | 希望验证什么 |
|---|---|
| State information | 多维用户状态是否有助于策略规划 |
| Knowledge | 外部知识是否有助于表达策略 |
| Prompt Generator | soft prompt 是否优于直接拼接知识 |
| Online RL | 策略表达 reward 是否能进一步优化 PG |

完整 ESCA 的 SR 是 47.44%、AT 是 8.96。

- 去掉 state information 后，SR 变为 37.31%，AT 变为 9.33；
- 去掉 Prompt Generator 后，SR 变为 32.31%，AT 变为 9.57；
- 去掉 online RL 后，SR 是 44.61%，低于完整模型的 47.44%。[[cite:Q_16pdsa6]]

作者解释：

- state information 有助于策略规划；
- external knowledge 对回复质量和任务目标有帮助；
- 直接把知识拼入普通 prompt 会导致回复更长但更缺乏聚焦，也增加推理时间；
- online RL 进一步提高 SR，并增强与 golden response 的一致性。[[cite:Q_04vys8i,Q_1h8wknp]]

---
