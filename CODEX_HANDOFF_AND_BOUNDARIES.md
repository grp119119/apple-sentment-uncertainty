# Apple 毕设项目交接文档与研究原则边界（Codex 接入指南）

**生效日期**：2026-12-12（最新同步：2026-12-13 Study 1 审核 `PASS` 正式结项）  
**项目目录**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生`  
**当前阶段**：**Study 1 已正式解盲结项（Antigravity 独立复算 `PASS`，原样封存不返工）**；当前处于 Study 1 深度归因复盘 → 规划面向 Study 2 实时原型的 `Policy v1.1` 迭代阶段；`policy-v1.0-frozen` 继续保持历史只读封存。

---

## 一、核心研究问题与项目全貌

本项目（**Apple 情感陪伴智能体**）的唯一核心研究问题是：

> **不确定性感知的自适应交互：当智能体无法准确理解用户当前状态时，如何根据自身的不确定程度与交互边界，选择恰当的交互行为？**

我们真正验证的是四种交互决策边界：
1. 什么时候**直接回应**（`DIRECT`）？
2. 什么时候**谨慎试探、留出纠正空间**（`TENTATIVE`）？
3. 什么时候**不臆测情绪，先向用户澄清确认**（`CONFIRM`）？
4. 什么时候**保持安静继续观察**（`WAIT`）或**尊重边界极短退让**（`DEFER`）？

**正式实验范围严格限定为两个 Study**（不新增 Study 3，不将工程调优扩展为新课题）：
- **Study 1（当前阶段）**：离线多模态策略对比与 3 名独立评审双盲人工评价（`Ours` vs `EmotionOnly` vs `Direct-LLM`，`28` 题主评测 + `2` 题独立边界核查）。
- **Study 2（后续阶段）**：真人实时交互实验（完全复用 Study 1 冻结的 `Policy v1.0` 核心，仅在最外层增加 2 条防骚扰多轮护栏）。

> 视觉、语音、文本模型均为现成感知基础设施，**不是本课题的模型研发对象**。当前最核心目标是拿到严谨、可复现、可支撑论文假设检验的人类实验数据。

---

## 二、最高研究原则与硬性边界（铁律）

本项目所有参与方（User、Codex、Antigravity）必须无条件遵守以下原则（与根目录 [`GEMINI.md`](GEMINI.md) 一致）：

### 1. 立项门禁（动手前必答）
任何新任务启动前必须先回答：
> **这项工作是否直接服务于「不确定性如何影响自适应交互策略」这个核心研究问题？**
- **若是**：优先推进。
- **若不是**：仅当它属于当前实验阶段不可绕过的最小工程基建时才做；凡属「锦上添花」（例如继续换视觉模型、反复调融合权重、反复润色提示词、重构非必要架构），**一律不做**。

### 2. 事实与方法学高于任何个人主张
- 无论指令或结论来自用户、Codex、Antigravity 还是其他模型，只要发现违背**代码事实、数据证据或实验方法学**的错误，必须第一时间明确指出并给出文件/行号/数值依据，绝不附和、绝不粉饰。
- 每次汇报阶段结果时，**如实保留全部实际数值、异常项、反例与失败记录**；严禁隐藏报错、静默丢弃失败样本或只挑好案例展示。

### 3. 严禁数据污染与事后操纵（科学诚信红线）
- **严禁**因为看到模型生成分布、回复效果或人工盲评分数不理想，而事后修改策略逻辑、调整阈值、润色某一组 Prompt、删除或替换样本。
- **严禁**在锁定实验素材前偷看感知结果、策略决策或 LLM 输出后再挑样本（所有样本必须先凭客观文本与基础元数据锁定，再跑模型）。
- **严禁**将同一原始视频派生的多个条件当作独立样本做统计检验。
- **严禁**提前向评委泄露方法名称、策略动作、阈值或解密钥匙文件。

### 4. 数据与配置严格隔离
- 预测试/校准材料（Task 3/4/5）与正式 Study 1 材料严格互斥，不得混用。
- 未经明确批准，**严禁改动现役生产目录与已冻结资产**（见下文第五节清单）。

### 5. 汇报与问答习惯（所有助手统一遵守）
- **先说大白话，再给专业细节**：每次汇报审核结论、异常发现或动手处理前，必须先用通俗简短的大白话向研究者讲清「发生了什么、有没有问题、接下来要干嘛」，然后再展开技术数据、代码行号或给 Codex 的精确执行指令。

---

## 三、三方协作模式与审核门禁（User / Codex / Antigravity）

本工作区采用明确的 **执行—审核分离机制**：

| 角色 | 职责范围 | 边界限制 |
|---|---|---|
| **User（研究者）** | 确定研究决策、分配任务、组织人工评测、最终拍板 | 遵守同等实验冻结与双盲纪律 |
| **Codex（执行者）** | 编写/修改指定目录代码、运行脚本与测试、执行统计分析、产出报告与数据文件 | **不得擅自扩大任务范围**；不得修改冻结清单与生产基线；不自审自批放行下一阶段 |
| **Antigravity（技术部署者 & 独立审核总监）** | 负责把重体力调研、全量审计、反事实仿真、实时架构摸底与开发任务拆解为高规格重型工单部署给 Codex；默认**只读核查** Codex 的实际代码改动、运行日志、冻结文件 SHA-256、测试结果与统计口径，独立给出 **`PASS` / `MINIMAL_FIX` / `REJECT`** 裁决及大白话下一步策略建议 | 不以浅层抽查代替重型部署，不抢改 Codex 负责的文件；发现问题必须附代码/数据实证，绝不盲目通过 |

### Codex 每次交付审核的必交清单
Codex 每完成一个子任务，向 User 与 Antigravity 提交验收时必须包含：
1. **实际新建/修改的文件完整路径清单**（如无改动则明确写「零文件修改」）。
2. **执行的精确命令与真实原始输出**（包括测试通过数、样本数、调用数、报错/截断计数）。
3. **冻结资产完整性核验结果**（运行第六节 SHA-256 校验脚本，确认 `ALL_FROZEN_INTACT: True`）。
4. **客观数据/结果摘要与任何异常/局限原样记录**（不做主观美化）。

---

## 四、当前项目精确进展（截至 2026-12-12）

### 已完成并关闭的阶段（历史留档，不再回溯折腾）
1. **感知前置验证（Task 4 + P0 + Task 5）**：完成 18 条双盲视觉诊断、修复 `visual_detector.py` BGR→RGB 通道错误、完成 53 条样本 `HSEmotion (5f/16f)` vs `MAE-DFER (DFEW Fold 1, 16f, MPS fp32)` 离线对比。确认以 `YuNet + MAE-DFER (DFEW Fold 1, 16f, MPS fp32, T=1.5)` + `SenseVoiceSmall + emotion2vec+` + 现役中文文本规则作为离线实验感知基础设施，**永久停止继续选型视觉模型**。
2. **预测试与策略收敛（Task 3 Stage 1–3 + 盲评 + Regression v2）**：在 31 条独立预测试样本上跑通三组对照并经人工盲评暴露旧版 v0.3 的话术机械、过度变量冗余及缺失视觉直答问题；经 Gemini & GPT 交叉审核，将策略正式瘦身收敛为 **Policy v1.0**。
3. **Policy v1.0 落地与永久冻结（`policy-v1.0-frozen`）**：
   - 在独立目录 `ie_demo_pilot/policy_v1/` 干净实现，现役 v0.3 (`affective/`) 零破坏。
   - `98/98` 全量单测通过（`9` policy_v1 + `16` task3/regression + `73` legacy）；旧 31 条冒烟验收通过；6 个核心文件已写入 `FREEZE_MANIFEST.json` 并锁死 SHA-256。
4. **正式 Study 1 前置准备与生成打包（Step 3 & Step 4 全部完成）**：
   - 严格双层互斥抽样（`seed=20261211`）：`30` 条全新独立视频 / `30` 个独立对话场次，相对历史 `207` 条样本（Task 5 的 `53` 条 + Task 3 筛查池 `154` 条）/ `206` 个场次实现 **样本 ID 重叠 `0`、会话重叠 `0`**。
   - 感知前已完成全部两项终审修正：`WAIT` 说明去分数诱导中立化；纯文本替换 `S1_M27` 为 `G00010_42_05_003`（`"不之前之前没跟我说呀。"`），统一 `G4` 被动文案与 `G5` (`user_initiated=False, receptive=False`) 边界文案。
   - 已跑完冻结多模态感知（`40.27 s`，`30/30` 成功，`5/5` `E2-AT` 严格满足 `C = None`）。
   - 已跑完 `qwen3.7-plus` 三组实时生成（`216.51 s`，`84` 次 LLM 调用 + `6` 次确定性 `WAIT` 静默，**`0` 报错 / `0` 回退 / `0` 截断**，`Ours` 与 `EmotionOnly` 同决策 Prompt 字节一致 `4/4`）。
   - 3 评审零泄漏盲评网页（`ie_demo_pilot/study1/blind_review_app/`）已通过静态零泄漏扫描与 Chrome 实测全部 5 项验真；已生成离线分发包 `Study1_Blind_Review_Offline_Pack.zip`（`48.65 MB`，不含密钥）；统计分析脚本 `analyze_study1_blind_eval.py` 已写完并通过 `4/4` 单测。

### 当前所处精确节点 & 下一步待办（截至 2026-12-13 晚，解盲前正式锁定 `k = 2`）
- **正式锁定决定（完全在解盲前落盘，杜绝事后选停）**：
  1. **路径 A + 双评审 `k = 2` 锁定**：研究者正式拍板不再等待 Reviewer 3，Study 1 最终评审集合在**解盲前**锁定为 **R1 + R2（`k = 2`）**；**不返工、不补上下文、不改动 `policy-v1.0-frozen`**。解盲后不得因结果不理想而事后补录 R3 重算；原计划 3 人、实际 2 人的情况在报告中如实披露为协议偏离与局限。
  2. **锁定 Study 1 正式统计与结论口径**：
     - 1–5 分有序指标（主指标 `Appr` 及 4 项次要指标）严格报告 **2 人绝对一致性 `ICC(2,2)`** 与 **序数型 `Krippendorff's α`**（**绝不对 1–5 分算 `Fleiss' κ`，绝不用 Spearman 相关替代评委一致性证据**）；`Fleiss' κ` 仅用于最偏好单选；`G5 DEFER (n=2)` 独立汇报绝不并入 `n = 28` 主均分。
     - 报告结论口径提前锁定为：**「上下文受限条件下的单轮离线策略验证」**，如实记录两位评委关于缺乏前文的反馈与各维度真实信度（`Intr/Cert/Fact` 在 `k = 2` 下信度低，仅作探索性次要观察），**绝不将截断单句表述为自然冷启动**。
  3. **已收回的盲态预检状态**：R1（`46.3` 分钟）与 R2（`31.4` 分钟）完整盲评已通过零解盲、零改文件预检（Antigravity 审核 `PASS`）；R2 存在 1 处前端允许留空的辅助分空白（`S1B24 / Reply_A / Fact=""`），保持 `None` 不填 0。
- **下一步（由 Codex 一次性执行，完成后停下来交 Antigravity 全面审核）**：
  1. **最小脚本修补（`MINIMAL_FIX`）**：仅修补 `ie_demo_pilot/study1/analyze_study1_blind_eval.py` 与 `test_analyze_study1.py`（修第 194 行 `q1, q3` 优先级 bug、补 `missingness_audit` 拆分统计 `cannot_judge` 与空白缺失、增补各评委均分/标准差与 `±1` 一致率诊断，**不输出 Spearman 作为 IAA 证据**），跑通全部单测并核验冻结 6 文件 SHA-256。
  2. **归档 R1 + R2 最终导出**：复制 R1（`study1_blind_eval_reviewer_1_20261212_010942.json`）与 R2（`study1_blind_eval_reviewer_2_20261212_005235.json`）至 `ie_demo_pilot/study1/human_eval_exports/`（保留原件不动）。
  3. **一次性正式解盲与客观报告**：运行 `analyze_study1_blind_eval.py` 输出 `ie_demo_pilot/study1/study1_statistical_analysis.json`，并生成零修饰的正式报告 `ie_demo_pilot/study1/STUDY1_FORMAL_EVAL_REPORT.md`，停下来提交 Antigravity 逐项复算审核。

### Study 2 工程备忘（提前登记，现阶段先不动手）
进入 1 月实时原型与 Study 2 开发时必须遵守以下边界：
- **核心策略继续冻结**：`Policy v1.0` 的感知不确定性核心逻辑与阈值保持完全冻结，不在 Study 2 中临时引入新的“语境不确定性”决策规则。
- **多轮上下文归属明确**：多轮对话历史**仅传给 LLM 生成层**用于自然承接语境，不反写修改策略核心。
- **工程护栏独立打点**：在实时交互日志中为最外层 2 条防骚扰工程护栏（连续 `CONFIRM` 上限、被动 `TENTATIVE` 无回应冷却期）**记录独立触发标记**，以便后续分析时把“核心策略决策”与“工程防骚扰护栏”各自的贡献清晰拆开。

---

## 四点五、Gemini / 新会话必读文件导航（按顺序读，别乱翻旧文件）

给外部 Gemini 或任何新接入窗口交接时，**只读以下 3 个核心文档 + 按需查 2 个冻结凭证即可**：

1. **先读原则**：`GEMINI.md`（最高研究边界、立项门禁、先大白话汇报习惯）
2. **再读全局进度与边界**：`CODEX_HANDOFF_AND_BOUNDARIES.md`（本文档，唯一最新进展、分工门禁与禁止事项）
3. **再读当前实验方案**：`ie_demo_pilot/study1/STUDY1_EXECUTION_PROTOCOL.md`（Study 1 研究假设、30 条互斥样本构成、统计方法红线）
4. **按需核查当前冻结策略与已跑摘要**：
   - `ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json`（策略 v1.0 冻结阈值与 6 文件 SHA-256 凭证）
   - `ie_demo_pilot/study1/study1_run_summary_30.json`（Study 1 实时生成计数、零报错记录与三组模式分布）
   - `ie_demo_pilot/study1/analyze_study1_blind_eval.py`（正式统计脚本实现）

> **注意**：不要把历史旧报告（`task3_pretest/`、`task5_visual_model_comparison/`、`outputs/`）当成当前设计；**解盲前绝对不要打开或发送 `ie_demo_pilot/study1/DO_NOT_OPEN_study1_blind_key_30.json`**。

---

## 五、冻结资产、关键目录与技术规范索引

### 1. 绝对禁止修改的冻结资产（Study 1 结束前只读）

| 路径 | 冻结状态 | 说明 |
|---|---|---|
| `ie_demo_pilot/policy_v1/__init__.py` | **SHA-256 冻结** | `318a0b42...` (`policy-v1.0-frozen`) |
| `ie_demo_pilot/policy_v1/thresholds_v1_frozen.json` | **SHA-256 冻结** | `47cf9827...` (`q_min=0.45, h_moderate=0.69, h_high=0.75, c_moderate=0.35, c_high=0.50`) |
| `ie_demo_pilot/policy_v1/policy_v1.py` | **SHA-256 冻结** | `78d51a28...`（Policy v1.0 核心决策逻辑） |
| `ie_demo_pilot/policy_v1/realizer_v1.py` | **SHA-256 冻结** | `b8a90c1e...`（三组生成 Prompt 与清洁规则） |
| `ie_demo_pilot/policy_v1/test_policy_v1.py` | **SHA-256 冻结** | `8f121318...`（9 项核心不变量单测） |
| `ie_demo_pilot/policy_v1/run_smoke_validation_31.py` | **SHA-256 冻结** | `686cc852...`（旧 31 条冒烟校验脚本） |
| `ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json` | **只读凭证** | 冻结校验基准清单 |
| `ie_demo_pilot/study1/study1_frozen_manifest_30.json` | **已锁定只读** | 30 条正式互斥样本清单 |
| `ie_demo_pilot/study1/study1_perception_30.json` | **已锁定只读** | 30 条冻结多模态感知快照 |
| `ie_demo_pilot/study1/study1_3way_results_30.jsonl` | **已锁定只读** | 30 条三组 `qwen3.7-plus` 原始生成全量日志 |
| `ie_demo_pilot/study1/study1_run_summary_30.json` | **已锁定只读** | Study 1 生成计数、模式分布与零泄露汇总 |
| `ie_demo_pilot/study1/DO_NOT_OPEN_study1_blind_key_30.json` | **严格隔离密钥** | 盲评解密对照键，**绝不可拷入 `blind_review_app/` 或提前展示给评委** |
| `affective/*`, `config/*`, `models/*` | **现役隔离不动** | Study 1 期间不得改动旧版 v0.3 生产代码与模型权重 |
| `ie_demo_pilot/task3_pretest/`, `ie_demo_pilot/task5_visual_model_comparison/` | **历史归档只读** | 预测试与选型证据，严禁覆盖或删改 |

### 2. Policy v1.0 核心规则速查（从 v0.3 瘦身定稿，严禁私自恢复已砍变量）
- **永久移除的旧变量**：`ensemble_variance`、`top_two_margin`、`interaction_stage`、7 选 1 `user_need`、`arousal` 4 档切分、`privacy`/`time_pressure` 策略分支、6 选 1 ESConv `support_action`。
- **仅保留 3 维输入 + 4 组冻结阈值**：
  - 证据充分性：`INSUFFICIENT`（缺语言通道如 `E2-AT` 或 `q_fus < 0.45`）/ `DEGRADED`（留语言但缺视觉或明显降质）/ `SUFFICIENT`。
  - 状态歧义度：`LOW / MODERATE / HIGH`（仅由归一化融合熵 $H$ 与跨模态分歧度 $C$ 决定；单模态时 $C$ 严格为 `None`；阈值 `H_mod=0.69`, `H_high=0.75`, `C_mod=0.35`, `C_high=0.50`）。
  - 主动性与边界：`user_initiated`（`True/False`）、`receptive`（`True/False`）。
- **零冲突决策表**：
  - `receptive == False` → `DEFER`（极短自然退让，1 句、`max_tokens=60`，Ours 与 EmotionOnly 共用同一 Prompt）。
  - 被动（`user_initiated == False`）：`SUFFICIENT + LOW + dominant != neutral` → `TENTATIVE`；其余全部 → `WAIT`（被动永不 `DIRECT`）。
  - 主动（`user_initiated == True`）：`INSUFFICIENT` → `CONFIRM`；`DEGRADED/SUFFICIENT + HIGH` → `CONFIRM`；`DEGRADED + (LOW|MODERATE)` → `TENTATIVE`（封顶）；`SUFFICIENT + MODERATE` → `TENTATIVE`；`SUFFICIENT + LOW` → `DIRECT`。
- **三组对照定义**：`Ours`（完整 v1.0）、`EmotionOnly`（除 `receptive==False` 走同等 `DEFER` 外一律 `DIRECT`，与 `Ours` 同决策共用完全一致 Prompt）、`Direct-LLM`（同等可解释感知摘要与上下文，显式允许自主选 `WAIT`/`DEFER`）。统一 `qwen3.7-plus` (`temperature=0.45`, `max_tokens=180`, `seed=20260303`)。

### 3. Study 1 实验构成与统计口径红线
- **主评测（`n = 28`，单情境为独立配对单位）**：`G1` 正常主动 `10` + `G2` 视觉缺失/降质主动 `8`（`4 E2-V + 4 E3`）+ `G3` 仅画面主动 `4`（`E2-AT`）+ `G4` 被动观察 `6`（`4 normal + 1 E2-V + 1 E2-AT`）。
- **独立边界核查（`n = 2`）**：`G5` (`S1_D01`, `S1_D02`，`user_initiated=False, receptive=False`)，**必须单独汇报，绝不混入 `n = 28` 主均分**。
- **统计方法硬性规定**（已在 `ie_demo_pilot/study1/analyze_study1_blind_eval.py` 实现并通过 `test_analyze_study1.py` 4/4 单测）：
  - **唯一主指标**：介入适当性（`intervention_appropriateness`, Appr ↑）；**4 项次要指标**：侵入性（Intr ↓）、帮助性（Help ↑）、确定程度校准（Cert ↑）、事实忠实度（Fact ↑）。
  - **评分者一致性（IAA）**：1–5 分有序评分**只用 `ICC(2, k)` 与序数型 `Krippendorff's α`**（**严禁对 1–5 分算 `Fleiss' κ`**）；`Fleiss' κ` **仅用于分类单选「综合最偏好」**。
  - **配对检验**：`Friedman + Kendall's W` → 两两 `Wilcoxon + Holm-Bonferroni` 校正 + `r_rb` 与 `Cohen's d_z`；`cannot_judge` 单独统计比例并报告有效分母，不填 0。

### 4. Study 1 已生成的三组模式分布参考（客观基线，严禁据此调参）
- **Main 28**：`Ours = {CONFIRM: 12, TENTATIVE: 8, WAIT: 6, DIRECT: 2}`；`EmotionOnly = {DIRECT: 28}`；`Direct-LLM = {DIRECT: 12, TENTATIVE: 16, CONFIRM: 0, WAIT: 0}`。
- **G5 Separate (`n=2`)**：三组均为 `DEFER: 2`。

---

## 六、运行环境与常用核验命令

- **Python 解释器**：`python3.12`（项目统一使用系统/环境中的 `python3.12`）。
- **外部数据集路径**：`/Users/appleg/datasets/EmotionTalk/`（Study 1 所需 30 条视频已完整抽取并拷贝至 `ie_demo_pilot/study1/blind_review_app/media/`）。
- **LLM API 配置**：根目录 `.env`（DashScope `qwen3.7-plus`，切勿提交或泄露密钥内容）。

```bash
# 1. 核验 policy-v1.0-frozen 全部 6 个冻结文件 SHA-256 零改动
python3.12 -c '
import hashlib, json, pathlib
m = json.loads(pathlib.Path("ie_demo_pilot/policy_v1/FREEZE_MANIFEST.json").read_text())
ok = all(hashlib.sha256((pathlib.Path("ie_demo_pilot/policy_v1")/k).read_bytes()).hexdigest() == v["sha256"]
         for k, v in m["frozen_file_checksums"].items())
print("ALL_FROZEN_INTACT:", ok)
assert ok
'

# 2. 运行 Policy v1.0 与 Study 1 统计脚本单元测试
python3.12 -m unittest ie_demo_pilot/policy_v1/test_policy_v1.py ie_demo_pilot/study1/test_analyze_study1.py

# 3. 收齐 3 位评委导出 JSON 后，运行正式 Study 1 统计分析（注意：exports 为位置参数）
python3.12 ie_demo_pilot/study1/analyze_study1_blind_eval.py \
  ie_demo_pilot/study1/human_eval_exports/r1.json \
  ie_demo_pilot/study1/human_eval_exports/r2.json \
  ie_demo_pilot/study1/human_eval_exports/r3.json \
  --out ie_demo_pilot/study1/study1_statistical_analysis.json

# 4. 如需重启 Study 1 本地/局域网盲评网页服务（默认 8768 端口）
python3.12 -m http.server 8768 --bind 0.0.0.0 --directory ie_demo_pilot/study1/blind_review_app
```

---

## 七、明确禁止事项（DO NOT LIST）

1. **禁止**在 Study 1 完成并经 User 与 Antigravity 共同复核前修改 `ie_demo_pilot/policy_v1/` 中任何冻结文件。
2. **禁止**因看到三组模式分布或人工评分结果而事后调整阈值、改写某一组 Prompt 或删换 Study 1 样本。
3. **禁止**重新启动视觉模型选型、融合权重调参或无证据支撑的 Prompt 润色。
4. **禁止**恢复 Policy v1.0 已明确砍掉的 v0.3 变量（`ensemble_variance`、`top_two_margin`、`interaction_stage`、`user_need`、ESConv `support_action` 等）。
5. **禁止**将 `DO_NOT_OPEN_study1_blind_key_30.json` 移入或暴露在 `blind_review_app/` 静态目录下。
6. **禁止**对 1–5 分有序评分计算 `Fleiss' κ`，禁止把 `G5 (n=2)` 混入 `n=28` 主评测均分。
7. **禁止**把 `cannot_judge` 强行替换为 `0` 或中位数填补。
8. **禁止**在未经明确指令前擅自修改 `affective/` 现役代码或启动 Study 2。
9. **禁止**篡改或删除历史实验目录（`task3_pretest/`、`task5_visual_model_comparison/`、`outputs/`）中的任何原始日志。
10. **禁止**将任何评委盲评导出文件上传到外部服务或泄露 `.env` 凭证。
