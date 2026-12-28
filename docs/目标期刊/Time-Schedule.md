# Apple 毕设｜Digital Garden 实验与投稿时间表

**规划期**　2026 年 12 月 19 日至 2027 年 8 月 31 日  
**当前进度**　已完成多模态感知、介入策略封板（Policy v1.0）、Study 1 离线盲评、实时原型与首次真机验证。IE 2027 Demo 已投稿，等待评审。  
**首要任务**　推进 Study 2，争取 **2027 年 4 月 10 日** 提交第一篇核心期刊论文。

| 研三开学前的目标 | 预期成果 |
|---|---|
| 基础 | 1 篇国际会议录用，完成 1 篇核心期刊投稿 |
| 理想 | 1 篇国际会议录用，1 篇 SCI/SSCI 原创论文录用 |
| 冲刺 | 2 篇具有独立贡献的国际会议成果，1 篇 SCI/SSCI 原创论文录用 |

以上是规划目标。录用、发表与检索分别记录。会议按官网日期列出，内部尽量提前两天完成。除特别标明外，1–8 月均指 2027 年。期刊数据沿用 2026 年 12 月调研记录，投稿前复核最新要求。

## 一、近期决策与优先级

1. **优先保证 Study 2 和 IJHCI。** 保持冻结策略（Policy v1.0）不动，先落地 12/14 真机小修补、实验审批准备、方案冻结和期刊前半稿。暂不开短综述，不更换底层模型，不扩大 Study 1。
2. **暂不投 HCII Poster；12 月 20 日前完成 DIS Pictorial 独立贡献评估。** 若不具备独立的设计研究贡献，直接停止 DIS，集中精力推进 Study 2 真人实验与核心期刊。
3. **保留后续机会。** 期刊将 **IEEE THMS** 列为第一梯队冲刺目标，**IEEE Access** 降为时间应急备选；会议将 **INTERACT Short Paper** 设为严格条件性备选（严禁与在审期刊重复），同时保留 **ACII Demo**，仅在研究内容独立且时间合适时启用。

### 12 月 20 日前决定是否投 DIS Pictorial

- [ ] 能用草图、版本对照或设计记录说明从 Meadow、Lily、Bouquet 到 Cluster 的关键取舍。
- [ ] 能解释天气色调、雾度、花朵姿态、生长阶段与交互状态的对应关系，区分独立美术预览和真实会话中运行的功能。
- [ ] 能提出独立于 IE Demo 的研究问题，并用视觉材料支持一个明确的设计结论。

三项均有证据时推进 DIS。若只有原型截图或同一系统的重复介绍，停止准备 DIS，不再为了凑数量转向 HCII Poster，直接全力推进 Study 2 与核心期刊。

**候选题目**　*Visualizing Uncertainty in Affective Human–AI Interaction: An Exploration of Ambient Visual Metaphors*  
**中文题目**　情感人机交互中的不确定性可视化：环境式视觉隐喻探索

| 成果 | 各自要回答的问题 |
|---|---|
| IE Demo | 系统如何完成从多模态感知、介入决策到花园反馈的实时交互？ |
| DIS Pictorial | 设计者如何选取、调整视觉隐喻来表达感知不确定性？哪些设计取舍有过程证据？ |
| IJHCI / IEEE THMS | 在真人多轮交互中，不确定性感知策略如何影响介入适当性、侵入感和用户体验？ |

## 二、四阶段执行计划

### 阶段一｜2026 年 12 月 19 日至 2027 年 1 月 31 日

**目标**　确定第二项成果路线，完成实验准备。1 月底前争取写完期刊初稿的 40%–50%，包括背景、相关工作、系统架构、方法和 Study 1。

- [x] 12/15 前　提交 IE 2027 Demo。
- [ ] 12/19–12/20　完成 DIS 独立贡献评估，记录推进或放弃的理由。
- [ ] 12/21–12/25　保持冻结策略（Policy v1.0）不动，落地 12/14 首次真机实测暴露的 4 项小修补（复合口头退让、表达防幻觉与反问控制、拦截兜底、句尾缓冲），并补齐前端真实 FPS 汇总落盘至会话导出 JSON。同步确认学院伦理审批流程、招募限制和预计周期，准备审批材料。
- [ ] 12/26–12/31　完成 Study 2 半结构化情绪对话任务脚本、主指标、量表、访谈提纲及知情同意书，并实测核对 Ours 与 EmotionOnly 的区分度。说明原始音视频的本地处理、发送至云端的文本与上下文、数据保存及退出方式。
- [ ] 1/01–1/05　核实学院及目标申博院校对期刊分区、预警名单、会议成果认定和开放获取费用报销的具体要求。
- [ ] 1/06–1/15　若投 DIS，1/11 前提交标题和摘要。若放弃 DIS，提前启动 IJHCI 前半稿撰写并跟进伦理审批。
- [ ] 1/16–1/22　若投 DIS，1/18 前交全文。同时完成 IJHCI 前半稿，写明与 IE 稿的关系和新增贡献。
- [ ] 1/23–1/31　完成系统稳定性与 FPS 落盘回归验收。按学院要求完成必要审批后，争取在寒假前开展 2–3 人预实验。

### 阶段二｜2 月 1 日至 3 月 31 日

**目标**　完成真人对照实验，获得第一批会议评审结果。若审批或招募延后，顺延实验与写作节点，保留完整实验。

- [ ] 2/01–2/15　结合寒假与 2/06 春节安排完成预实验收尾与被试招募预约。冻结 Ours 与 EmotionOnly 的被试内对照方案、顺序平衡、样本量依据、排除标准和分析计划。
- [ ] 2/16–3/20　开展 Study 2 真人多轮交互。目标 20–24 人，按事先论证的样本量与停止规则执行；采取当日采数、当日转录与日志核对的方式推进，避免后期积压。
- [ ] 2/22　查询 IE Demo 结果，保存通知与评审意见。
- [ ] 3/19　若投 DIS，查看评审结果与条件录用要求。
- [ ] 3/21–3/25　预留实验收尾时间。核查缺失、异常与排除情况，清洗并锁定数据。
- [ ] 3/26–3/31　完成主要统计分析和访谈编码。若 IE 录用，3/30 前交终稿。

**分析原则**　Study 1 保持冻结。Study 2 不根据显著性提前停止或临时增加样本。分别报告总体结果、预设场景差异和探索性发现。

### 阶段三｜4 月 1 日至 5 月 31 日

**目标**　提交核心期刊论文，推进学位论文主体。

- [ ] 4/01–4/05　整合 Study 1 离线诊断、Phase 1B 实机验证和 Study 2 真人实证，形成完整英文稿。
- [ ] 4/06–4/09　交叉审核统计结果、图表、原始记录、引用及英文表达，补齐伦理、数据可用性和相关会议稿披露。
- [ ] **4/10　目标单投 IJHCI。** 若系统闭环与工程评价足够充分，可直接评估冲刺 **IEEE THMS**；仅在极端时间受限时启用 **IEEE Access** 作为应急备选。同一研究结果只向一家期刊提交。
- [ ] 4/11–4/30　撰写学位论文主体。若 DIS 获条件录用，先按 4/16 准备终稿，以正式通知为准。
- [ ] 5/03　条件性备选：仅当存在实质独立于在审期刊稿的新增研究切片（不构成重复投稿），或 IE Demo 被拒需转投时，才考虑提交 INTERACT Short Paper 或 Demo，二选一。
- [ ] 5/25　若投 INTERACT，查询结果并准备终稿。
- [ ] 5 月底　检查期刊系统状态，完善学位论文和研究材料归档。

### 阶段四｜6 月 1 日至 8 月 31 日

**目标**　优先返修，争取正式录用，完成申博材料。

- [ ] 6 月上旬　整理统计输出、图表源文件和补充材料。若 INTERACT 录用，6/07 前交终稿。
- [ ] 6/15　复核期刊进度与备选方案。若准备 ACII Demo，完成演示视频和扩展摘要初稿。
- [ ] 6/21–6/24　若 IE 录用，按分配时段展示。若同时参加 DIS，核对线上展示是否冲突。
- [ ] 6/22　符合条件时提交 ACII Standard Demo。
- [ ] 6 月底　检查期刊状态。4/10 投稿后按 78 天推算，约 6/27 到达 IJHCI 首次外审后决定的参考节点，实际可能提前或延后。
- [ ] 7/01–7/15　优先返修。若正式拒稿，按原因完善后再转投。若投 ACII Demo，7/09 查结果，获录用后 7/15 前交终稿。
- [ ] 7/16–8/15　推进期刊返修，整理申博作品集、原型视频、作者贡献和补充材料。
- [ ] 8/16–8/31　核对录用信、论文链接与检索状态，更新简历和申请材料。

## 三、2027 年会议窗口

| 会议与赛道 | 投稿截止 | 评审结果 | 终稿或注册 | 选择依据 |
|---|---|---|---|---|
| [IE Demo](https://ie2027.mk/call-for-papers/) | 已投稿 | 2/22 | 3/30 终稿 | 首项原型成果 |
| [DIS Pictorial](https://dis.acm.org/2027/pictorials/) | 1/11 摘要，1/18 全文 | 3/19 | 暂按 4/16 | 有完整设计迭代和独立结论时冲刺 |
| [HCII Poster](https://2027.hci.international/posters.html) | 1/15 提案 | 2/05 | 3/05 短文及注册 | 暂放弃（申博含金量与注册成本不匹配） |
| [DIS Interactivity & Arts](https://dis.acm.org/2027/interactivity-arts/) | 2/19 | 3/19 | 4/16 终稿 | 交互装置、现场体验与艺术展示备选 |
| [ACII Full Paper](https://acii-conf.net/2027/index.php/important-dates/) | 3/01 摘要，3/07 全文 | 6/15 | 7/15 终稿 | 计划中早于 Study 2 收尾，默认不赶稿 |
| [HCII Late Breaking Paper](https://2027.hci.international/latebreakingpaper.html) | 4/02 提案 | 4/26 | 5/31 全文及注册 | 暂不优先，仅作远期独立备选 |
| [INTERACT Short Paper](https://interact2027.org/short-papers/) | 5/03 | 5/25 | 6/07 终稿 | 条件性备选（须独立于在审期刊，且不计入 CCF 正式长文） |
| [INTERACT Demo](https://interact2027.org/interactive-demonstrations/) | 5/03 | 5/25 | 6/07 终稿 | IE 拒稿后优先评估（不重复堆积 Demo） |
| [ACII Standard Demo](https://acii-conf.net/2027/index.php/call-for-demos/) | 6/22 | 7/09 | 7/15 终稿 | 情感计算原型的后续备选（不重复堆积 Demo） |

### 投稿形式与成本

- **CCF 会议认定规则**　[CCF 第七版目录（2026-03-31）](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)明确会议成果认定范围为 Full Paper 和 Regular Paper，Short Paper、Demo Paper 等不计入 CCF 正式长文。
- **DIS Pictorial**　正文最多 12 页，参考文献另计。双盲评审，采用与技术长文同等贡献标准并由 ACM 正式归档。官网预期录用率约 25%。官网日期表和正文分别列出 4/16、4/28，按较早日期准备。会议整体为 [CCF C](https://www.ccf.org.cn/Academic_Evaluation/HCIAndPC/) 和 [ICORE A](https://portal.core.edu.au/conf-ranks/422/)，Pictorial 的具体成果认定以学院规定为准。
- **HCII Poster（已暂放弃）**　首轮提交 300 个英文单词，通过后完成 4–11 页短文收入 Springer CCIS，[学生常规注册费](https://2027.hci.international/registration.html)为 595 美元。综合成本与申博贡献决定暂不投入。
- **INTERACT**　支持[混合参会](https://interact2027.org/)。短文正文最多 8 页，另有 2 页参考文献；Demo 需 4 页扩展摘要、1 页参考文献和 1 页不出版的技术说明，均由 Springer LNCS 出版。2025 年[论文集前言](https://www.scribd.com/document/1098708645/978-3-032-05008-3-pdf)记载长文和短文录用率各为 31%，不能用来估计 Demo 录用率。Short Paper 不计入 CCF 正式长文，且若 4/10 已将 Study 2 主结果送审 IJHCI，5/03 不得以相同核心结论重复投稿。
- **ACII Standard Demo**　提交 2 页扩展摘要、最多 1 页参考文献及系统演示视频链接，收入 ACIIW 2027 伴随论文集。9/01–9/04 开会。[2025 年主会录用率](https://acii-conf.net/2025/full-program-schedule/)为 38.7%，Demo 录用率未核实。

## 四、期刊选择与研究证据

| 梯队 | 期刊 | 收录或评价 | 审稿时间参考 | 公开录用率 | 适用定位 |
|---|---|---|---|---|---|
| 第一主投 | [IJHCI](https://www.tandfonline.com/journals/hihc20/about-this-journal) | CCF B，SCIE、SSCI，中科院 2025 三区，JCR Q1 | 投稿至首次外审后决定约 78 天 | 16% | 研究契合度最高（交互策略与用户体验） |
| 第一梯队冲刺 | [IEEE THMS](https://ieeexplore.ieee.org/xpl/RecentIssue.jsp?punumber=6221037) | CCF B，SCIE，中科院 2025 二区，JCR Q2 | 常规同行评审周期 | 未核实 | 系统机制与工程实证充分时优先冲刺 |
| 高契合冲刺（长周期） | [ACM TiiS](https://dl.acm.org/journal/tiis) | CCF C（AI），SCIE，中科院 2025 四区（IF 6.4） | 单篇实测约 436 天（周期偏长） | 未核实 | 智能交互系统与 AI × HCI 交叉申博高含金量冲刺（提前完稿或转投时启用） |
| 高契合专业备选（长周期） | [JMUI](https://link.springer.com/journal/12193) | SCIE，中科院 2025 三区（IF 2.6） | 单篇实测约 355 天（周期偏长） | 未核实 | 多模态用户界面高度对口，框架几乎无需大改，适合提前完稿或 IJHCI 备选 |
| 设计学专项冲刺（长周期） | [International Journal of Design](https://www.ijdesign.org/) | SCIE、SSCI、AHCI，中科院 2025 三区（IF 1.9） | 单篇实测约 501 天（周期偏长） | 未核实 | 突出视觉隐喻与设计过程证据时冲刺；录用后出版费 1,000 美元可申请减免 |
| 第二梯队 | [Interacting with Computers](https://academic.oup.com/iwc/pages/About) | CCF B，SCIE、SSCI，中科院 2025 四区，JCR Q3 | 可靠周期未核实 | 未核实 | 专业认可度备选，但分区偏低 |
| 第二梯队 | [Behaviour & Information Technology](https://www.tandfonline.com/journals/tbit20/about-this-journal) | CCF C，SCIE、SSCI | 投稿至首次外审后决定约 75 天 | 7% | 传统 HCI 期刊，选择性较高 |
| 时间应急 | [IEEE Access](https://ieeeaccess.ieee.org/about/rapid-peer-review/) | SCIE，JCR Q2 | 平均约 4 周给出接受或拒绝决定 | 20% | 仅作快速工程类时间应急备选 |
| 条件性备选 | [Behavioral Sciences](https://www.mdpi.com/journal/behavsci) | SSCI，JCR Q1 | 首次决定中位数 27.7 天 | 未核实 | 心理行为研究充分且学院认可时考虑 |
| 暂不优先 | [Sensors](https://www.mdpi.com/journal/sensors) / [Frontiers in Psychology](https://www.frontiersin.org/journals/psychology/about) | SCIE Q2 / SSCI Q1 | 17.8 天 / 未核实 | 未核实 | 暂时不投入专门精力（JAISE 仅作环境智能远期参考） |

录用率为期刊整体统计，IJHCI（16%）与 IEEE Access（20%）均不可视为保底期刊。首次决定可能包括直接拒稿，不能据此推算最终录用日。Behavioral Sciences 与 Sensors 的时间取自 2026 年上半年已发表论文；JMUI（355 天）、ACM TiiS（436 天）与 IJD（501 天）为单篇真实发表记录，不能代表期刊平均周期，但均不宜作为 2027 年 8 月 31 日前必然录用的保障，仅在提前完稿、不强卡研三前见刊或首轮分流转投时启用。期刊预警、版面费报销、毕业认定与申博评价属于四套不同规则，传统期刊与 OA 期刊均需在投稿前以目标学院及最新官方目录为准。

### 核心梯队与备选说明

**第一主投｜IJHCI（交互策略与用户体验）**

Study 1 的总体适当性差异未达到统计显著（Friedman 检验，p = 0.590）。将其作为探索性诊断，明确样本和评审限制。期刊稿重点补足真人多轮交互证据、策略与视觉表达之间的设计依据，并说明实际改善与代价。

**第一梯队冲刺｜IEEE THMS（人机系统设计与实证验证）**

中科院二区、JCR Q2、CCF B。若 Study 2 的实时系统稳定性、不确定性决策机制与多轮人机交互实验闭环足够充分，可作为与 IJHCI 互补的高含金量冲刺目标，强化工科与人机系统方向的申博竞争力。

**高契合度长周期专项池｜ACM TiiS、JMUI、IJD（提前完稿或按审稿反馈分流启用）**

- **ACM TiiS**（智能交互系统）：ACM Transactions 旗舰系刊物（IF 6.4，2025 中科院四区、CCF C），对口情感对话智能体与不确定性交互策略，适合面向计算机 × 设计交叉申博；不可因四区低估评审难度，且周期偏长。
- **JMUI**（多模态用户界面）：中科院三区 SCIE，涵盖多模态感知、不确定性、自适应交互与多模态反馈（如 Digital Garden），与当前论文框架几乎无缝衔接，适合提前完稿或作为 IJHCI 的直接专业备选。
- **International Journal of Design（IJD）**（设计学旗帜）：SCIE、SSCI、AHCI 三重收录，中科院三区，出版费 1,000 美元可申请减免。仅适合围绕视觉隐喻、设计迭代证据与用户体验重写设计研究主线时投稿，不直接平移纯策略对照稿。

**第二梯队与应急/条件性备选｜IwC、IEEE Access、Behavioral Sciences**

- **IwC / BIT**：均具传统 HCI 专业认可度，但 IwC 分区偏低（四区 / Q3）、BIT 录用率仅 7%，作为二梯队备选而不抢占首轮主投。
- **IEEE Access**：仅在极端时间受限时作应急工程备选。[2025 年影响因子](https://ieeeaccess.ieee.org/about/bibliometrics/)为 4.2，典型周期 4–6 周，[版面费](https://ieeeaccess.ieee.org/about/article-processing-charges/)为 2,160 美元（另计税费）。投稿前需核对[会议扩展稿要求](https://ieeeaccess.ieee.org/authors/preparing-your-article/)与学院报销政策。
- **Behavioral Sciences**：仅作条件性备选，适合侧重过度介入、侵入感、自主权与信任机制分析。2026 年上半年已发表论文录用至出版中位数 3.9 天，[版面费](https://www.mdpi.com/journal/behavsci/apc)为 2,400 瑞士法郎，须在核实学院认定、报销与预警规定后决定。相关对比文献：[How Consistent Friendlike Conversation with AI Companions Influences Our Attitudes and Perceptions Toward AI: An Exploratory Experiment](https://doi.org/10.3390/bs16020278)（52 人被试内实验，可用于对照研究问题与量表设计）。

## 五、结果处理与转投方案

| 情况 | 后续行动 |
|---|---|
| DIS 独立贡献不足 | 停止准备长篇视觉稿，不再转向 HCII Poster，集中精力推进 Study 2 与核心期刊 |
| IE Demo 被拒 | 按意见修改原型展示，优先评估 INTERACT Demo，不重复堆积多个 Demo |
| INTERACT 与期刊冲突 | 4/10 主结果已送审 IJHCI 时，5/03 不得以重叠结论另投 INTERACT Short Paper |
| INTERACT 被拒 | 仅在确有独立贡献与展示条件时评估 ACII Standard Demo |
| IJHCI 初审拒稿 | 区分范围不符、研究不成熟和表达问题，修改后按稿件侧重分流至 IEEE THMS / ACM TiiS / JMUI / IwC |
| IJHCI 外审大修 | 优先逐条回应，核实补充分析和改稿要求 |
| IJHCI 外审拒稿 | 保留有效意见，按系统验证（IEEE THMS / ACM TiiS）、多模态接口（JMUI）、设计研究（IJD）或应急时间需求转投 |
| Study 2 总体差异不显著 | 如实报告效应量、置信区间、预设场景差异和限制，按证据调整结论 |

**投稿边界**　同一稿件或实质重叠的研究结果不得同时送审（Taylor & Francis 与 Springer 均明确禁止重复投稿）。额外会议稿须具备实质独立的研究贡献，或在原稿审理结束后按规则转投。期刊扩展稿应引用已发表的相关会议论文，如实披露内容重合与新增贡献。
