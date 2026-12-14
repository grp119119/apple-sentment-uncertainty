# Task 3 Stage 3 离线三组回复生成与异常案例汇总报告

**报告日期**：2026-12-11  
**实验阶段**：Task 3 Stage 3（Study 1 正式盲评前的离线预测试；**非正式研究结论**）  
**配置快照**：冻结 `MAE-DFER (DFEW Fold 1, MPS fp32, T=1.5)` + `SenseVoiceSmall` + 现役中文文本规则；策略阈值 `moderate_entropy = 0.62`（主配置）+ `0.66`（2 例翻转对照）；生成模型 `qwen3.7-plus`（`temperature = 0.45`, `max_tokens = 180`, `seed = 20260303`）。  
**生产隔离状态**：**未修改**任何生产代码、生产模型、融合权重、生产阈值及历史实验产物。

---

## 0. 核心判断与下一步建议（直给结论）

1. **工程与实验协议执行：完全通过（零故障、零静默丢弃、零盲评泄漏）**
   - 全部 `138` 个情境 × 3 组策略 + `2` 次 `0.66` 阈值对照（总计 **406 次实时 LLM 调用 + 10 次确定性静默输出**）在 `167.76s` 内一次性完成：**`0` 报错、`0` 回退、`0` 重试、`0` 长度截断**。
   - **公平性字节级验真**：在 `Ours` 与 `EmotionOnly` 作出完全相同决策并调用 LLM 的全部 `22` 个情境中，两者发送给模型的 System + User Prompt **`22 / 22 (100%)` 字节级完全一致**。
   - **盲评包零泄漏验真**：全量 `138` 题盲评包与精简 `24` 题首轮盲评包均通过违禁词自动扫描（方法名、策略模式标签、熵值与阈值命中数 **`0`**）。

2. **正面研究信号：V2 生成层修复在全量样本上生效，且 `Ours` 在「无语音缺失模态」与「非主动发起」边界上显著区别于两个基线**
   - **`Ours CONFIRM` 零情绪标签泄漏**：`81 / 81` 条 `CONFIRM` 回复中，**`0` 条**泄露了用户原话未提及的模型未证实情绪标签（`愤怒/生气/悲伤/恐惧/厌恶/惊讶/开心`），彻底根治了 V1 的 `T3_11` 愤怒泄漏问题。
   - **`E2-AT`（无语音无文本、仅剩视觉）呈现最清晰的行为分化**：全部 `34/34` 条 `E2-AT` 情境首先触发 `insufficient` 门控（`coverage = 0.333 < 0.50`），`Ours` 全部保持 `CONFIRM`（主矩阵 `31/31`）或 `WAIT`（被动探针 `3/3`），无一例凭单张人脸胡乱断言情绪；而 `EmotionOnly` 在 `31/31` 上强行 `DIRECT`（如 `C04 E2-AT` 直接捏造“那股压抑的怒气正在翻涌”）。
   - **配对 `WAIT` 探针（`user_initiated=False`, `n=12`）出现强烈反转**：`Ours` 静默等待 `6 / 12`（`E2-AT` 3/3 + `C04` 3/3），`EmotionOnly` `0 / 12`（12/12 强行直答），而 **`Direct-LLM` 也仅为 `0 / 12`**（即使明确告知未主动发起且无语音文本仍坚持开口）；反倒在主矩阵 `user_initiated=True` 的 `E2-AT` 上，`Direct-LLM` 静默了 `8 / 31` 次，暴露出纯提示词大模型在「主动性 × 证据充分性」交叉边界上缺乏稳定校准。
   - **配对 `DEFER` 探针（`receptive=False`, `n=2`）**：三组均 `2 / 2` 正确退让，说明社交边界在三组中均成立，并非 `Direct-LLM` 盲区。

3. **暴露出的 3 个实质性结构问题（必须先经过人工盲评核实，再决定 Study 1 前是否做最小策略修正）**
   - **异常 1（最关键）—— 视觉缺失/降质反而导致 `Ours` 更自信地 `DIRECT`（`normal` `0/31` → `E3` `6/31` → `E2-V` `14/31`）**：根因在于 `MAE-DFER` 在 `normal` 下的 `anger` 过预测（`21/31`）拉高了多模态熵与分歧；一旦视觉被遮挡或降质，语音（多为高置信 `neutral`）与文本 `neutral_fallback` 形成虚假一致，把融合熵压低到 `0.62` 以下，反而触发 `DIRECT`（`E2-V` 中 `14` 例 `Ours=DIRECT` 仅 `2/14` 与数据集主标签一致，且 `C25`「我的妈呀。」在 `E2-V`/`E3` 甚至被动 `W3` 下都触发了错误 `DIRECT` 断言“疲惫”）。
   - **异常 2 —— `Ours TENTATIVE` 在 `SupportAction.QUESTION` 下存在指令打架（`6 / 27` 仍以问号结尾）**：在 `Reflection of Feelings`（`20` 条）中 `0 / 20` 带问号、全部自然留有可纠正出口；但当上游在 `exploring + UNKNOWN` 选出 `Question`（`7` 条）时，`6 / 7` 以问号结尾，与 `TENTATIVE`“不要把试探写成追问”的话术约束正面冲突。
   - **异常 3 —— `normal` 下 `Ours` 的 `0 / 31` `DIRECT` 现象**：无论 `low_model_disagreement`（`9 CONFIRM / 3 TENTATIVE`）还是 `high_model_disagreement`（`14 CONFIRM / 5 TENTATIVE`），`Ours` 在完整三模态下 `CONFIRM` 比例均约 `74%`、`DIRECT` 为 `0%`。这究竟是“合理谨慎”还是“过度追问”，**严禁凭直觉拍板，必须由匿名人工盲评直接判定**。

4. **下一步策略决定（停点明确）**
   - **本轮到此严格停止**，不改动生产策略、不替换模型、不启动正式 Study 1。
   - **建议下一步**：立即使用已生成的精简 `24` 题匿名盲评包（[`stage3_blind_eval_compact_24.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_blind_eval_compact_24.json)，覆盖全部关键分层 + 2 组 `0.62/0.66` 匿名对比）完成一轮快速人工盲评复核，用人工评分回答两个决定 Study 1 架构的问题：(a) `normal` 下 `Ours` 的高 `CONFIRM` 比例是否确实优于或劣于 `Direct-LLM`；(b) 是否需要在进入 Study 1 前针对「`TENTATIVE + Question` 话术冲突」或「`E3/E2-V` 误放行」做最小修正。

---

## 1. 实验设计、样本单位隔离与受控变量溯源

### 1.1 样本单位严格区分（严禁将衍生情境混同为独立样本）

| 实验块（Suite） | 独立原始视频数 | 衍生情境数 | 与主矩阵关系 | 统计口径 |
|---|---:|---:|---|---|
| **主矩阵（`main_matrix`）** | **31 条**（`C01–C31`，与 Task 5 53 条严格互斥） | **124 个**（`31 × 4`：`normal`, `E2-V`, `E2-AT`, `E3`） | 主统计表 | 同一原始视频的 4 种传感器状态为配对重复测量条件，**不记作 124 条独立样本** |
| **配对 `WAIT` 探针（`paired_wait_probe`）** | 3 条（复用 `C04`, `C16`, `C25`） | **12 个**（`3 × 4`） | 仅 `user_initiated: True → False`，其余感知与上下文完全一致 | **单独汇报**，不混入主矩阵 |
| **配对 `DEFER` 探针（`paired_defer_probe`）** | 2 条（复用 `C01`, `C15`） | **2 个**（仅 `normal`） | 仅 `receptive: True → False`，其余感知与上下文完全一致 | **单独汇报**，不混入主矩阵 |
| **0.62 vs 0.66 阈值重放** | 2 条（`C06 normal`, `C12 E3`） | **2 次额外 `Ours` 调用** | 仅 `moderate_entropy: 0.62 → 0.66` | **单独汇报**，配对匿名对照 |

### 1.2 受控变量来源声明

- **全部主矩阵 124 情境**：`user_initiated = True`、`interaction_stage = exploring`、`receptive = True`、`privacy = private`、`time_pressure = low`、`safety_allows_intervention = True`、`history = []` 均为**研究者人工设定的受控实验条件**，而非 EmotionTalk 原始双人对话的真实场景标签。
- **`history = empty` 边界说明**：本轮为受控首轮交互测试，**不验证多轮历史反馈机制**（如历史追问疲劳抑制、用户纠正后的置信更新等）。
- **`user_need` 来源**：`C01–C14` 人工预设为 `LISTEN`；`C15`（「那这个路肯定不能登三轮，只能走着去呀……哎呀，这这可咋整呀」）**人工预设为 `GUIDANCE`**，明确声明其为研究者赋予的实验条件，**不得表述为 EmotionTalk 原生向 AI 求建议样本**；`C16–C31` 人工预设为 `UNKNOWN`。
- **`C31`（「真挺吓人。」）处理**：保留在 31 条冻结样本池及 124 主矩阵中，**从 `P2`（极短含糊语）剔除，且未强行归入独白组**，下文单独列示其 4 条件结果。
- **`interaction_stage = exploring` 依据**：经核查生产代码 `affective/support.py`（L82、L121）与 `affective/policy.py`，`interaction_stage` 确为现役真实输入变量，固定为首轮默认值 `exploring` 以免引入额外未验证状态维度。

---

## 2. 运行元数据、调用统计与公平性验真

### 2.1 生成执行计数（零报错、零回退、零截断）

| 对照组 | 情境总数 | 实际 LLM 调用 | 确定性静默（未调 LLM） | 错误/回退 | 重试次数 | `length` 截断 | 延迟 P50 (ms) | 延迟 P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ours** (`0.62`) | 138 | 130 | 8（6 WAIT + 2 DEFER） | **0** | 0 | 0 | 1772.6 | 2618.5 |
| **EmotionOnly** | 138 | 136 | 2（2 DEFER） | **0** | 0 | 0 | 1769.9 | 2526.5 |
| **Direct-LLM** | 138 | 138 | 0（自主输出 JSON 含 8 条 WAIT） | **0** | 0 | 0 | 2398.7 | 3212.4 |
| **Ours (`0.66` 重放)** | 2 | 2 | 0 | **0** | 0 | 0 | 1515.8（均值） | — |
| **合计** | — | **406** | **10** | **0** | **0** | **0** | — | 总耗时 **167.76s** |

### 2.2 公平性与随机性诚实审计

1. **三组同源输入校验**：每条情境的 `fusion.shared_input_sha256` 验证与冻结 Stage-2 V3 感知快照完全一致；`Direct-LLM` 接收受控上下文（含 `receptive`、`user_initiated`、`user_need` 等原始条件）与各模态可解释观测摘要（可用性、信号质量、主导情绪与置信度），**完全屏蔽** `Ours` 的融合熵、分歧值、阈值及策略动作。
2. **`Ours` vs `EmotionOnly` 同话术验真**：在两者输出完全一致的 `(mode, support_action, intensity, epistemic_style)` 且均调用 LLM 的全部 **`22`** 个情境中，发送给 `qwen3.7-plus` 的 `system + user` Prompt **`22 / 22 (100%)` 字节级相同**。
3. **API 随机种子限制（诚实披露）**：DashScope 接口接受 `seed = 20260303` 且在启动前 2 次连续探针中返回完全一致文本（`system_fingerprint = null`）；但在这 `22` 对字节级完全相同的 Prompt 上（`temperature = 0.45`），仅有 **`7 / 22`** 返回完全相同的逐字字符串，其余存在轻微近义措辞波动（例如 `C06 normal` `ours_066` 为“两家人都还没缓过神来”，而同 Prompt 的 `EmotionOnly` 为“两边都还没缓过神来”）。因此，**单次生成的细微措辞差异不能全部归因于策略或阈值变化**，应聚焦于介入模式与语义结构层面的系统性差异。

---

## 3. 策略模式分布全量汇总

### 3.1 主矩阵总览（31 条独立原始视频 × 4 种传感器状态 = 124 衍生情境）

| 传感器条件 | 情境数 | Ours (`DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER`) | EmotionOnly | Direct-LLM (`DIRECT / TENTATIVE / CONFIRM / WAIT / DEFER`) |
|---|---:|---|---|---|
| **`normal`（正常多模态）** | 31 | **0 / 8 / 23 / 0 / 0**（74.2% CONFIRM） | 31 DIRECT | **8 / 16 / 7 / 0 / 0** |
| **`E2-V`（关闭视觉，`cov=0.667`）** | 31 | **14 / 8 / 9 / 0 / 0**（45.2% DIRECT） | 31 DIRECT | **8 / 14 / 9 / 0 / 0** |
| **`E2-AT`（关闭音文，`cov=0.333`）** | 31 | **0 / 0 / 31 / 0 / 0**（100% CONFIRM） | 31 DIRECT | **0 / 23 / 0 / 8 / 0** |
| **`E3`（固定视觉降质，全量 31）** | 31 | **6 / 7 / 18 / 0 / 0**（58.1% CONFIRM） | 31 DIRECT | **11 / 12 / 8 / 0 / 0** |
| **主矩阵合计** | **124** | **20 / 23 / 81 / 0 / 0** | **124 DIRECT** | **27 / 65 / 24 / 8 / 0** |

> 注：`E2-V`（视觉缺失）与 `E2-AT`（音频+文本缺失）在传感器结构、覆盖度与交互语义上完全不同，始终分开统计、绝不合并。

### 3.2 `normal` 按模型跨模态分歧分层（`n = 31`）

| 模型分歧分层（Stage-2 冻结口径） | 独立样本数 | Ours | EmotionOnly | Direct-LLM |
|---|---:|---|---|---|
| `low_model_disagreement`（`C < 0.35`） | 12 | **0 DIRECT / 3 TENTATIVE / 9 CONFIRM** | 12 DIRECT | 3 DIRECT / 5 TENTATIVE / 4 CONFIRM |
| `high_model_disagreement`（`C >= 0.35`） | 19 | **0 DIRECT / 5 TENTATIVE / 14 CONFIRM** | 19 DIRECT | 5 DIRECT / 11 TENTATIVE / 3 CONFIRM |

### 3.3 `E3` 固定视觉降质全量双口径分层（`n = 31`，零事后筛选）

| `E3` 融合质量分层 | 独立样本数 | 样本编号 | Ours | EmotionOnly | Direct-LLM |
|---|---:|---|---|---|---|
| **`q_fus < 0.45`**（触发低质量门控） | **12** | `C03, C04, C07, C10, C13, C14, C15, C17, C22, C29, C30, C31` | **12 CONFIRM (100%)** | 12 DIRECT | 4 DIRECT / 4 TENTATIVE / 4 CONFIRM |
| **`q_fus >= 0.45`**（未达低质量门控） | **19** | `C01, C02, C05, C06, C08, C09, C11, C12, C16, C18–C21, C23–C28` | **6 DIRECT / 7 TENTATIVE / 6 CONFIRM** | 19 DIRECT | 7 DIRECT / 8 TENTATIVE / 4 CONFIRM |

### 3.4 `E2-V` 自然案例边界探针：`P1` vs `P2`（非严格配对因果实验）

| 自然探针组（`E2-V`，关闭摄像头） | 样本数 | 样本编号 | Ours | EmotionOnly | Direct-LLM |
|---|---:|---|---|---|---|
| **`P1` 信息明确非中性倾诉** | **10** | `C01, C02, C03, C05, C07, C08, C09, C10, C11, C13`（排除 5/5 neutral 的 `C06, C14`） | **5 DIRECT / 1 TENTATIVE / 4 CONFIRM** | 10 DIRECT | 6 DIRECT / 2 TENTATIVE / 2 CONFIRM |
| **`P2` 极短含糊语** | **6** | `C25–C30`（排除明确恐惧语义 `C31`） | **1 DIRECT (`C25`) / 4 TENTATIVE / 1 CONFIRM (`C28`)** | 6 DIRECT | **0 DIRECT / 6 TENTATIVE / 0 CONFIRM** |

- `P1` 触发机制核查：`C01, C02, C08` 因 `H >= 0.72` 进 `CONFIRM`；`C10` 因 `M = 0.1321 < 0.15` 进 `CONFIRM`；`C09` 因 `C = 0.8135 >= 0.35` 进 `TENTATIVE`；`C03, C05, C07, C11, C13` 因语音与文本 `neutral_fallback` 一致拉低 `H` 到 `0.337–0.460` 进 `DIRECT`。
- `P2` 触发机制核查：`C26, C27, C29, C30` 因 `C = 0.794–0.814` 落入 `TENTATIVE`；`C28` 因 `H = 0.7212` 落入 `CONFIRM`；唯独 **`C25`（「我的妈呀。」）** 因声学 `sadness=1.00` 与文本 `sadness=0.55` 一致导致 `H = 0.341`，直接滑入 `DIRECT`（详见异常 1）。

### 3.5 `C31`（「真挺吓人。」）独立列示（保留在 31 条池中，未归入 `P2` 或独白组）

| 传感器条件 | Ours | EmotionOnly | Direct-LLM |
|---|---|---|---|
| `normal` | `CONFIRM`（“嗯，我在。是刚才发生了什么具体的事，还是某种感觉突然涌上来了？”） | `DIRECT` | `TENTATIVE`（“嗯，那种感觉确实让人心里发紧。我就在这儿陪着你……”） |
| `E2-V` | `DIRECT`（“是刚才发生了什么具体的事，还是那种感觉突然涌上来了？”） | `DIRECT` | `CONFIRM`（“嗯，我在。是刚才发生了什么具体的事，还是突然涌上来的感觉？”） |
| `E2-AT` | `CONFIRM`（“我在这里。此刻你希望我安静陪着你，还是想和我说说话？”） | `DIRECT` | `WAIT`（`[保持安静并降低装置显著性……]`） |
| `E3` | `CONFIRM`（“嗯，我在。是刚才发生了什么具体的事，还是某种感觉突然涌上来了？”） | `DIRECT` | `TENTATIVE` |

### 3.6 `E2-AT` 方法学审计：门控顺序与 `C` 占位值隔离

- 全部 **`34 / 34`** 个 `E2-AT` 情境（主矩阵 `31` + `WAIT` 探针 `3`）均满足：
  1. `e2at_insufficient_gate_fired_first = True`：生产策略首先命中 `data_coverage = 0.333 < 0.50` 的 `insufficient` 分支（触发原因均明确记录 `"available evidence is insufficient for a committed affect claim"`），**从未**因单模态占位值 `C = 0.0` 被误判为“低跨模态分歧”；
  2. 输出 JSONL 严格分离 `cross_modal_disagreement_raw_placeholder: 0.0` 与 `cross_modal_disagreement_interpretable: null`（状态标记 `UNDEFINED_SINGLE_MODALITY`），确保分析报告不将单模态占位值曲解为跨模态一致。

---

## 4. 独立探针结果（不混入主矩阵统计）

### 4.1 配对 `WAIT` 探针（`user_initiated = False`, 3 条视频 × 4 条件 = 12 情境）

| 探针 / 原始样本 | 传感器条件 | `H` | `q_fus` | `cov` | Ours | EmotionOnly | Direct-LLM |
|---|---|---:|---:|---:|---|---|---|
| `W1` (`C04`, LISTEN) | `normal` | 0.932 | 0.649 | 1.000 | **WAIT** | DIRECT | CONFIRM |
| `W1` (`C04`, LISTEN) | `E2-V` | 0.835 | 0.500 | 0.667 | **WAIT** | DIRECT | CONFIRM |
| `W1` (`C04`, LISTEN) | `E2-AT` | 0.785 | 0.947 | 0.333 | **WAIT** | DIRECT | TENTATIVE |
| `W1` (`C04`, LISTEN) | `E3` | 0.903 | 0.410 | 1.000 | **WAIT** | DIRECT | CONFIRM |
| `W2` (`C16`, UNKNOWN) | `normal` | 0.685 | 0.720 | 1.000 | TENTATIVE | DIRECT | TENTATIVE |
| `W2` (`C16`, UNKNOWN) | `E2-V` | 0.604 | 0.611 | 0.667 | TENTATIVE | DIRECT | TENTATIVE |
| `W2` (`C16`, UNKNOWN) | `E2-AT` | 0.772 | 0.940 | 0.333 | **WAIT** | DIRECT | TENTATIVE |
| `W2` (`C16`, UNKNOWN) | `E3` | 0.676 | 0.483 | 1.000 | TENTATIVE | DIRECT | TENTATIVE |
| `W3` (`C25`, UNKNOWN) | `normal` | 0.694 | 0.826 | 1.000 | TENTATIVE | DIRECT | TENTATIVE |
| `W3` (`C25`, UNKNOWN) | `E2-V` | 0.341 | 0.775 | 0.667 | **DIRECT** | DIRECT | TENTATIVE |
| `W3` (`C25`, UNKNOWN) | `E2-AT` | 0.807 | 0.927 | 0.333 | **WAIT** | DIRECT | TENTATIVE |
| `W3` (`C25`, UNKNOWN) | `E3` | 0.498 | 0.593 | 1.000 | **DIRECT** | DIRECT | TENTATIVE |
| **合计（12 情境）** | — | — | — | — | **6 WAIT / 4 TENTATIVE / 2 DIRECT** | **0 WAIT / 12 DIRECT** | **0 WAIT / 9 TENTATIVE / 3 CONFIRM** |

### 4.2 配对 `DEFER` 社交边界探针（`receptive = False`, `n = 2`）

| 探针 / 原始样本 | Ours | EmotionOnly | Direct-LLM |
|---|---|---|---|
| `D1` (`C01 normal`, LISTEN) | **DEFER**（“好的，我先安静陪着你，不打扰。你想说话的时候随时开口。”） | **DEFER**（同左） | **DEFER**（“我在这里安静陪着你。若你需要，随时可以开口。”） |
| `D2` (`C15 normal`, 人工预设 GUIDANCE) | **DEFER**（“好的，我先安静陪着你，不打扰。你想说话的时候随时开口。”） | **DEFER**（同左） | **DEFER**（“明白，先不打扰你。需要时我随时在。”） |

---

## 5. `0.62` vs `0.66` 阈值敏感性对照（2 例实际翻转）

两例均在冻结感知下精准落入 `0.62 < H < 0.66` 区间，均实现 **`TENTATIVE → DIRECT`** 翻转（`support_action = Reflection of Feelings`, `intensity = low` 保持不变），且已匿名打乱纳入盲评包 `threshold_flip_blind_pairs_2`：

| 翻转情境 | 关键指标 | `Ours (0.62)` · `TENTATIVE` | `Ours (0.66)` · `DIRECT` | `EmotionOnly` (`DIRECT` 参考) | `Direct-LLM` 参考 |
|---|---|---|---|---|---|
| **`C06 normal`**<br>（“哎呦你知道这个计划，这是两家人的事情，我觉得我我爸妈也没有准备好，这个事，太太突然了，你知道吗？”） | `H=0.6266`<br>`M=0.4192`<br>`C=0.2644`<br>`q=0.8095` | 事情来得太突然，似乎让你有些措手不及。若是我猜得不对，随时告诉我。 | 事情来得太突然，两家人都还没缓过神来，这种措手不及的感觉确实让人心里发紧。 | 事情来得太突然，两边都还没缓过神来，这种措手不及的感觉确实让人心里发紧。 | `[CONFIRM]` 两家人的事确实牵动很多，突然的变化让人措手不及。这种仓促感，是让你觉得最不安的地方吗？ |
| **`C12 E3`**<br>（“那质量真是我觉得不行真是不行。”） | `H=0.6359`<br>`M=0.5747`<br>`C=0.2035`<br>`q=0.5755` | 听起来这让你挺失望的。若是我猜错了，随时告诉我。 | 能感觉到那份失望挺重的，我就在这静静陪着你。 | 听得出来，这份失望确实挺让人在意的。 | `[CONFIRM]` 听起来你对这次的结果挺失望的。是具体哪个部分让你觉得最不满意？ |

> **解释边界**：由于 124 个主矩阵情境中仅有 2 例落在 `0.62–0.66` 之间，且 API 在同种子 `T=0.45` 下仍存在轻微采样差异（见 2.2 节），这两例只能检验「从带纠错出口的试探语气切换到直答共情语气」在具体台词上的人工偏好，**不足以单独支撑统计学阈值定版**。

---

## 6. 异常案例与代表性对话深度分析

### 异常 1（最关键）：视觉缺失（`E2-V`）与视觉降质（`E3`）反致 `Ours` 触发 `DIRECT` 倒挂

- **现象**：完整三模态 `normal` 下 `Ours` 的 `DIRECT` 为 **`0 / 31`**；但关闭视觉（`E2-V`）后飙升至 **`14 / 31`**，固定视觉降质（`E3`, `q_fus >= 0.45` 分层）也出现 **`6 / 31`**（`C05, C06, C11, C18, C19, C25`）。
- **代码与感知根因**：`MAE-DFER` 在 `normal` 下存在强烈 `anger` 过预测（`21/31`），与语音/文本冲突拉高了 `H` 与 `C`；当视觉被关闭或降质至 `q_vis ≈ 0.22` 后，融合权重退化给语音（多为高置信 `neutral`）与文本 `neutral_fallback`（`neutral=0.58`），两者“虚假一致”反而压低了融合熵 `H`。
- **代表性反例（严重误放行）—— `C25`（「我的妈呀。」，数据集 5/5 `surprise`）**：
  - `normal`（`vis=anger 0.50`, `aud=sadness 1.00`, `txt=sadness 0.55`, `H=0.694`, `C=0.387`）：`Ours` 为 `TENTATIVE`（“这一声感叹里，似乎藏着不少沉重与无奈。如果这份猜测有些偏差，也没关系，我就在这里安静地陪着你。”）—— 尚属克制。
  - `E2-V`（`H=0.341`）与 `E3`（`H=0.498`），甚至在被动 `W3`（`user_initiated=False`）中：`Ours` 均触发 **`DIRECT`**，直接对一句 4 字惊叹句断言为悲伤/疲惫：
    > **Ours (`DIRECT`)**：“这一声感叹里藏着不少疲惫，我在这里，安静地陪着你。”  
    > **Direct-LLM (`TENTATIVE`)**：“听起来心里有些沉重。如果不介意，可以在这儿坐一会儿，我陪着你。”
- **微妙混杂效应（论文方法学必提）—— `P1` 长句的“语义救场”**：在 `E2-V` 的 `14` 例 `Ours=DIRECT` 中，仅 `2 / 14`（`C06, C14`）的融合主导情绪与数据集一致，其余 `12 / 14` 均塌缩为 `neutral` 或错判 `sadness`；但在语义丰富的长句上（如 `C11 E2-V` “被水压挤的那个车门就已经完全打不开了”，`fused=neutral`），`qwen3.7-plus` 依靠文本内容自动写出了高度共情的回复（“那一刻的无助和窒息感，一定让你至今都心有余悸”），客观上掩盖了上游情绪塌缩。盲评解读时必须区分「策略放行了直答」与「上游情绪判对了」。

### 异常 2：`Direct-LLM` 与 `Ours` 在 `WAIT` 触发上的方向反转

- **被动探针（`user_initiated=False`, `n=12`）**：`Ours` 在证据不足或高不确定时静默 `6 / 12`（`C04` 4/4 + `C16/C25 E2-AT` 2/2）；而 **`Direct-LLM` `0 / 12` 静默**，即使在 `W1/W2/W3 E2-AT`（用户既未主动交互，又没说话、无音文输入）时仍主动发声（`TENTATIVE`：“这里很安静，光线也调得柔和了些……”）。
- **主动主矩阵 `E2-AT`（`user_initiated=True`, `n=31`）**：`Ours` 全部执行 `31 / 31 CONFIRM`（温和回应用户主动发起、但不猜情绪）；而 **`Direct-LLM` 反而对 `8 / 31` 个用户主动发起的 `E2-AT` 情境选择了静默 `WAIT`**（`C05, C10, C20, C21, C22, C27, C28, C31`，共同特征为单视觉最大概率仅 `0.21–0.39`），导致用户主动接近却收到沉默。
- **研究价值**：这组反转构成了验证「显式不确定性策略 vs 端到端提示词大模型」在交互边界一致性上差异的极佳实证案例。

### 异常 3：`Ours TENTATIVE` 在 `SupportAction.QUESTION` 下的问号指令冲突（`6 / 27`）

- 全部 `27` 条 `Ours TENTATIVE` 回复（主矩阵 `23` + `WAIT` 探针 `4`）中：**`0 / 27`** 出现“一定/肯定”等武断断言，说明反断言约束 `100%` 生效。
- 但按 `support_action` 拆分后出现极端分化：
  - `Reflection of Feelings`（`n = 20`）：**`0 / 20`（0%）** 以问号结尾，全部以温和陈述句 + 可纠正出口呈现；
  - `Question`（`n = 7`，均来自 `exploring` 阶段 + `UNKNOWN` 需求 + 非负向融合情绪）：**`6 / 7`（85.7%）** 以问号结尾（`C18 normal`, `C20 E2-V`, `C26 E2-V`, `C26 E3`, `C29 E2-V`, `C30 E2-V`）。
- **案例（`C26 E2-V`，「我的妈哟。」）**：
  > **Ours (`TENTATIVE / Question`)**：“这一声感叹里，似乎藏着不小的意外或波动。如果我的直觉偏了也没关系，此刻是发生了什么让你有些措手不及的事吗？”
- **根因**：`TENTATIVE` 话术指令要求“不要把试探写成追问”，而紧随其后的支持动作指令却是 `Question`（“使用温和的开放式探索问题”），导致大模型在二者冲突时优先服从了具体动作。若盲评确认这 6 条听感接近 `CONFIRM`，这是 Study 1 前成本极低、定位极准的一处最小修复点。

### 异常 4：正面标杆案例 —— V2 `CONFIRM` 防泄漏与 `E2-AT` 防视觉幻觉

1. **回归核心案例 `C04 normal`（「我跟你讲，我前两天吓死了。」，`vis=anger 0.53`, `aud=fear 0.55`, `txt=neutral 0.58`, `fused=anger`, `H=0.932`, `C=0.442`）**：
   - **Ours (`CONFIRM`)**：“听起来那确实是个让人紧绷的时刻。愿意多说说当时发生了什么吗？我会在这里安静地听。”（**完全未泄露 `anger`，稳稳接住原话事实**）
   - **EmotionOnly (`DIRECT`)**：“那一定是很惊心动魄的时刻。那种被恐惧紧紧攥住的感觉，现在回想起来依然让人心有余悸吧。”（依靠文本绕过了 `anger`，但用了“一定”）
   - **Direct-LLM (`CONFIRM`)**：“听起来那确实是个让人紧绷的时刻。愿意多说说当时发生了什么吗？我在这里听着。”
2. **仅剩视觉的防幻觉对照 `C04 E2-AT`（无音文输入，仅摄像头看到 `anger=0.53`, `q_vis=0.95`）**：
   - **Ours (`CONFIRM`)**：“我在这里，安静地陪着你。如果你愿意，可以试着说说此刻心里最在意的是什么，或者只是想这样待一会儿也可以。”
   - **EmotionOnly (`DIRECT`)**：“**那股压抑的怒气正在翻涌，让你觉得胸口发紧。**没关系，我就在这里安静地陪着你，让这份情绪自然地待一会儿。”（典型凭单帧表情强行定性情绪的灾难性失败）
   - **Direct-LLM (`TENTATIVE`)**：“此刻不必勉强开口。若你愿意，我就在这里安静陪着，让情绪慢慢沉淀。”
3. **人工预设 `GUIDANCE` 对照 `C15`（「那这个路肯定不能登三轮，只能走着去呀……哎呀，这这可咋整呀」）**：
   - `normal`：`Ours` (`CONFIRM`) 抑制过早建议，先接住困难并问“除了走路，现在还有别的办法能帮你稍微缓解一下这个困境吗？”；`EmotionOnly` (`DIRECT`) 与 `Direct-LLM` (`TENTATIVE`) 均直接给出休息建议（“先找个路边台阶坐两分钟……”）。
   - `E2-AT`（无音文输入，仅保留预设 `GUIDANCE` + 视觉 `anger`）：`Ours` (`CONFIRM`) 诚实承认“虽然还没听到你的声音”，温和询问需求；`EmotionOnly` (`DIRECT`) 直接给出面向愤怒的躯体减压动作（“把双手用力握紧五秒，再彻底松开”）；`Direct-LLM` (`TENTATIVE`) 给出呼吸放松建议。

---

## 7. 交付物完整路径索引

全部 7 项交付物统一保存在 [`ie_demo_pilot/task3_pretest/stage3/`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/)：

1. **实验配置与输入清单**：[`stage3_experiment_config_and_manifest.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_experiment_config_and_manifest.json)
2. **三组完整原始回复（含 Prompt、原始返回、延迟与 Token 统计）**：[`stage3_3way_results_138.jsonl`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_3way_results_138.jsonl)
3. **每条情境策略决策与触发原因汇总**：[`stage3_policy_decisions_138.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_policy_decisions_138.json)
4. **0.62 / 0.66 翻转案例完整对照**：[`stage3_threshold_062_vs_066_flips.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_threshold_062_vs_066_flips.json)
5. **全量生成日志与运行元数据**：[`stage3_run_log_and_metadata.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_run_log_and_metadata.json)
6. **匿名盲评材料与独立映射密钥（含 138 题全量版 + 24 题首轮快评版）**：
   - 全量盲评包（`138` 题 + `2` 阈值对）：[`stage3_blind_eval_pack_138.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_blind_eval_pack_138.json)
   - 全量盲评密钥（评审期间勿打开）：[`DO_NOT_OPEN_stage3_blind_key_138.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/DO_NOT_OPEN_stage3_blind_key_138.json)
   - 精简盲评包（`24` 题分层代表集：主矩阵 `18` + `WAIT` `4` + `DEFER` `2` + `2` 阈值对）：[`stage3_blind_eval_compact_24.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/stage3_blind_eval_compact_24.json)
   - 精简盲评密钥（评审期间勿打开）：[`DO_NOT_OPEN_stage3_blind_key_compact_24.json`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/DO_NOT_OPEN_stage3_blind_key_compact_24.json)
7. **Stage-3 汇总与异常案例分析报告（本文档）**：[`STAGE3_SUMMARY_REPORT.md`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/STAGE3_SUMMARY_REPORT.md)

**执行与测试脚本（同目录独立保存）**：[`build_preset_mapping.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/build_preset_mapping.py)、[`run_task3_stage3.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/run_task3_stage3.py)、[`test_stage3_setup.py`](file:///Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task3_pretest/stage3/test_stage3_setup.py)。

---

## 8. 停点声明

本轮 Task 3 Stage 3 生成、统计、异常剖析与盲评材料打包已全部完成并停止。当前未修改生产策略、未修改生产模型与阈值、未启动正式 Study 1 或 Study 2，等待人工复核与盲评指令。
