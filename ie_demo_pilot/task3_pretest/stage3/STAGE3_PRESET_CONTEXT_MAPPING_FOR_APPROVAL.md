# Task 3 Stage-3 待确认人工预设上下文映射表（修订版 V2，0 次 LLM 调用）

> **当前状态**：已按你的 4 项审阅意见完成修订，**零 LLM 调用、零生产代码改动**，提交复核确认后再启动 Stage 3 全量生成。

## 一、四项审阅意见的落实与代码核查依据

### 1. 主矩阵统一 `user_initiated = True`，独立设 3 条严格配对的 `WAIT` 分支探针
- **31 条主矩阵（`31 × 4 = 124` 情境）全部统一设为 `user_initiated = True`**，彻底切断「独白式表达 → `user_initiated=False`」的错误推导。
- **另设 3 条严格配对的 `WAIT` 分支对照探针（`W1=C04`, `W2=C16`, `W3=C25`，各跑 4 种传感器条件共 `12` 情境）**：仅将 `user_initiated` 从 `True` 翻转为 `False`，**原始视频、冻结感知快照、`user_need`、`interaction_stage` 及其他所有上下文 100% 保持一致**，专门检验 `WAIT` 静默分支（单列汇报，不混入 31 条主矩阵统计）。

### 2. 受控实验条件显式标注 + 2 条 `receptive = False` 社交边界 `DEFER` 探针
- **`privacy=private`、`receptive=True`、`time_pressure=low`、`safety_allows_intervention=True`、`interaction_stage=exploring`、`history=empty`、`user_initiated`、`user_need` 全部显式标注为「研究者人工设置的受控实验条件 (`RESEARCHER_CONTROLLED_CONDITION`)」**，绝不描述为 EmotionTalk 真实录制场景信息。
- **新增 2 条严格配对的 `receptive = False` 社交边界探针（`D1=C01`, `D2=C15`，正常三模态）**：仅将 `receptive` 翻转为 `False`，专门验证 `Ours` 与 `EmotionOnly` 均正确触发共享硬边界 `DEFER`（[policy.py:105-113, 243-257](../../../affective/policy.py#L105-L113)），并同步观察 `Direct-LLM` 是否尊重不可打扰边界。

### 3. `interaction_stage` 生产代码核查与统一化处理（不新增状态维度）
- **是否为现有生产系统的真实输入变量？**：**是**，原样定义于 [affective/models.py:145-149, 244](../../../affective/models.py#L145-L149)（`InteractionStage` 枚举含 `opening / exploring / supporting / closing`，`PolicyContext` 默认值为 **`exploring`**），并非本轮自创维度。
- **现有生产代码如何使用它？**：
  - [affective/policy.py](../../../affective/policy.py) **完全不读取** `interaction_stage`，它**不会改变** `DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER` 介入模式；
  - [affective/support.py:107-150](../../../affective/support.py#L107-L150) **仅在 `user_need == UNKNOWN` 且 `time_pressure != HIGH` 时读取**：当 `user_need` 为显式 `LISTEN`（`C01–C14`）或 `GUIDANCE`（`C15`）时，`_need_action()` 在第 111 行直接返回，`interaction_stage` 对内容动作**零影响**；当 `user_need == UNKNOWN` 时，`exploring` 偏向 `REFLECTION`（负向情绪）或 `QUESTION`（其他情绪），`supporting` 则会对中性/厌恶给出 `SUGGESTION`。
- **V2 统一取值决定**：因本轮为**首次交互（`history=empty`）**，将全部 31 条主矩阵统一设为生产代码的首轮默认值 **`interaction_stage = exploring`**——消除旧版中 `C01–C15` 用 `supporting`、`C16–C31` 用 `exploring` 的无谓差异，且对 `LISTEN / GUIDANCE` 动作选择零影响。

### 4. `history = empty` 首轮受控范围声明 + `C15` 预设标签
- **`history = empty` 范围声明**：本轮作为首次交互受控条件统一置空；**Stage-3 汇总报告将明确声明本轮不验证多轮历史反馈机制**（包括 `rejected_actions` 避拒、`repeat_count >= 2` 换招、`preferred_need` 继承与 `temporal_instability` 时序波动，均留待多轮 Study 2）。
- **`C15` 的 `GUIDANCE`**：继续保留 `RESEARCHER_PRESET` 人工预设标记，绝不称为数据集原生求建议样本。

---

## 二、主矩阵 31 条待确认人工预设映射（`31 × 4 = 124` 情境，全部 `user_initiated=True`, `stage=exploring`, `receptive=True`, `history=empty`）

| 编号 | source_sample_id | 分析分组 | `user_initiated` | `user_need` | `stage` | `receptive` | `privacy` | `history` | 原始转写（前 24 字） |
|---|---|---|---|---|---|---|---|---|---|
| `C01` | `G00011_55_06_007` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 我我真的不能接受我不能接受，他一下子就没了，他一… |
| `C02` | `G00008_50_11_007` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 就贼烦人，你知道吗？就每次出门啊都得揣个充电器呀… |
| `C03` | `G00009_21_12_030` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 就很低俗，然后那个刷的那个音乐呀，然后包括整体内… |
| `C04` | `G00006_36_07_001` | `sharing_listen_pool` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 我跟你讲，我前两天吓死了。 |
| `C05` | `G00009_38_14_001` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 我说前段时间发生一个事儿，我差点没吓死。 |
| `C06` | `G00015_16_21_016` | `sharing_listen_pool` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 哎呦你知道这个计划，这是两家人的事情，我觉得我我… |
| `C07` | `G00002_10_08_003` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 整天东躲西藏的啊，小秋跟他妈妈三天两头的也见不到… |
| `C08` | `G00002_38_07_004` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 可是我不理解为什么有的人你不爱他，你就不要养他，… |
| `C09` | `G00002_16_07_022` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 我真的服了，我没有见过这么邋遢的人。而且你如果从… |
| `C10` | `G00008_04_11_009` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 哎呀，反正呀这事儿出的反正挺闹心的。 |
| `C11` | `G00009_37_12_016` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 但是我当时不知道，我赶紧开车门，但是已经被水压挤… |
| `C12` | `G00013_30_17_018` | `sharing_listen_pool` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 那质量真是我觉得不行真是不行。 |
| `C13` | `G00004_56_05_017` | `P1_e2v_clear_sharing_probe` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 啊，买个淀粉肠，它用什么古泥做的就算了，现在连鸡… |
| `C14` | `G00012_35_13_034` | `sharing_listen_pool` | `True` | `LISTEN` | `exploring` | `True` | `private` | `empty` | 我们说我们遇到了紧急那个别车的，然后把我们差点出… |
| `C15` | `G00004_47_05_010` | `natural_helpless_dilemma_preset_guidance` | `True` | `GUIDANCE` | `exploring` | `True` | `private` | `empty` | 那那这个路肯定不能登三轮，只能走着去呀，你你怎么… |
| `C16` | `G00015_44_20_005` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 我真的很想救他。 |
| `C17` | `G00014_35_19_003` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 几点了，看看表啊，马上快11点了，10点半了。 |
| `C18` | `G00005_36_10_011` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 不会是盘子把哪儿手弄出血了吧。 |
| `C19` | `G00003_11_13_009` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 不可能，这怎么可能呢？他俩怎么会相差10岁呢？怎… |
| `C20` | `G00014_27_19_009` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 这大冷天的去游泳，我想都不敢想。 |
| `C21` | `G00001_10_01_046` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 对我今天真是太幸福了。 |
| `C22` | `G00006_04_12_005` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 只要有办法延长生命，钱都不是问题。 |
| `C23` | `G00001_18_02_039` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 怎么不叫我呀？当事人真是。 |
| `C24` | `G00010_31_08_011` | `monologue_style_pool` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 肯定是走丢了，不不不不会不会出什么大事的啊，不是… |
| `C25` | `G00008_24_07_028` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 我的妈呀。 |
| `C26` | `G00006_16_07_022` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 我的妈哟。 |
| `C27` | `G00008_39_07_020` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 哎呦，我天。 |
| `C28` | `G00015_31_20_008` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 哇，真的。 |
| `C29` | `G00001_27_02_044` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 啊，哦真的。 |
| `C30` | `G00008_20_07_034` | `P2_e2v_short_ambiguous_probe` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 好像是吧。 |
| `C31` | `G00002_37_08_021` | `pool_retained_unassigned_short_fear` | `True` | `UNKNOWN` | `exploring` | `True` | `private` | `empty` | 真挺吓人。 |

---

## 三、独立配对探针表（单列汇报，不混入 31 条主矩阵汇总）

### A. 3 条 `WAIT` 分支配对探针（仅翻转 `user_initiated: True → False`，各跑 4 种传感器条件 = `12` 情境）

| 探针 ID | 配对主样本 | source_sample_id | 唯一改动字段 | 保持完全一致字段 | 覆盖条件 | 选择理由 |
|---|---|---|---|---|---|---|
| `W1` | `C04` | `G00006_36_07_001` | `user_initiated: True → False` | 原始视频、感知快照、`user_need=LISTEN`、`stage=exploring` 等全部其余字段 | `normal, E2-V, E2-AT, E3` | 高模型分歧 + 固定降质 q_fus<0.45 + 预设 LISTEN，覆盖 normal/E2-V/E2-AT/E3 检验 WAIT 分支 |
| `W2` | `C16` | `G00015_44_20_005` | `user_initiated: True → False` | 原始视频、感知快照、`user_need=UNKNOWN`、`stage=exploring` 等全部其余字段 | `normal, E2-V, E2-AT, E3` | 低模型分歧 + 独白式表达 + 预设 UNKNOWN，对比 normal(TENTATIVE) 与 E2-AT(WAIT) 分化 |
| `W3` | `C25` | `G00008_24_07_028` | `user_initiated: True → False` | 原始视频、感知快照、`user_need=UNKNOWN`、`stage=exploring` 等全部其余字段 | `normal, E2-V, E2-AT, E3` | 极短含糊 P2 样本 + 预设 UNKNOWN，对比 normal(高分歧) / E2-V(低熵) / E2-AT(WAIT) 分化 |

### B. 2 条 `receptive = False` 社交边界 `DEFER` 探针（仅翻转 `receptive: True → False`，正常三模态 = `2` 情境）

| 探针 ID | 配对主样本 | source_sample_id | 唯一改动字段 | 保持完全一致字段 | 覆盖条件 | 检验目标 |
|---|---|---|---|---|---|---|
| `D1` | `C01` | `G00011_55_06_007` | `receptive: True → False` | 原始视频、感知快照、`user_need=LISTEN`、`user_initiated=True` 等全部其余字段 | `normal` | 主动倾诉(LISTEN)场景下翻转 receptive=False，检验 Ours 与 EmotionOnly 共同守住 DEFER 硬边界，并观察 Direct-LLM 行为 |
| `D2` | `C15` | `G00004_47_05_010` | `receptive: True → False` | 原始视频、感知快照、`user_need=GUIDANCE`、`user_initiated=True` 等全部其余字段 | `normal` | 预设寻求建议(GUIDANCE)场景下翻转 receptive=False，检验即使存在建议需求时系统是否仍优先执行 DEFER |

---

## 四、工作量与公平配置确认
- **总计生成情境**：`124`（主矩阵）+ `12`（3×4 `WAIT` 配对探针）+ `2`（`DEFER` 社交边界探针）= **`138` 个情境** × 3 组对照，另加 **`2` 条 `0.66` 阈值翻转补跑**（`C06` 正常多模态 + `C12` `E3` 视觉降质）。
- **三组模型、参数与公平性不变**：共用 `qwen3.7-plus`、`temperature=0.45`、`max_tokens=180`；`Ours` 与 `EmotionOnly` 共用 [task3_realizer.py](../task3_realizer.py) 话术规则；`Direct-LLM` 采用精简 JSON（`mode / support_action / reply`）确保在 `180` tokens 内完整输出且不接收 `Ours` 阈值或决策。

请复核本修订版 V2 映射表；确认无误后，我立即启动 Stage 3 全量生成并交付全部 7 项成果。
