# Task 3 预测试报告：12 个未见新情境 × 3 组对照（真实回复审计与邻近阈值对照）

- **实验定位**：Study 1 正式采集前的端到端离线预测试（遵循 `docs/实验方案/实验设计_IwC_Protocol_V1.md` 第 3.2 节 `3 种情境 × 4 种证据状态 = 12 个情境`）。
- **锁定预测试配置（非生产默认）**：
  - 视觉模型：`MAE-DFER` 官方 DFEW Fold 1（16 帧 YuNet 紧框，`MPS fp32`，统一温度缩放 **`T = 1.5`**，权重 `sha256=e68058c5d479db55...`）
  - 策略阈值：隔离配置文件 `config/task3_pilot_thresholds.json`（仅将 `moderate_entropy` 调整为 **`0.62`**，其余保持 `0.3-pilot-draft` 原值）
  - 文本词典与生产默认：**完全未修改**（`affective/perception/audio_detector.py` 中「讨厌」归类原封不动；`config/policy_thresholds.json`、`affective/perception/visual_detector.py` 与 `models/` 均未改动）
  - 基础 LLM：三组共用同一实测模型 **`qwen3.7-plus`**（DashScope OpenAI 兼容接口，`temperature=0.45`，**36 次生成 0 回退、0 报错**）
  - 数据严格零重叠：12 条 EmotionTalk 片段与 Task 5 全部 53 条样本及所属对话会话 `dialogue_session_id` **100% 严格互斥**（固定随机种子 `20260303`）。

---

## 一、核心结论与工程判断（先说结论）

**结论：当前组合（`MAE-DFER DFEW Fold 1 + T=1.5 + moderate_entropy=0.62`）的「不打扰/谨慎确认」防线已跑通，但【暂不建议直接冻结为生产默认或直接开跑正式 Study 1】——本轮真实回复暴露了 4 个必须先解决的实质问题。**

### 做得好的地方（支撑 RQ1 / RQ2 核心假设）
1. **未发起求助 + 证据不足/冲突时，`Ours` 3/3 稳定保持静默 (`WAIT`)，0 误打扰**：
   - 在 `T3_06`（麦克风缺失）、`T3_09`（低质量 `q=0.41`）、`T3_12`（跨模态冲突 `C=0.47`）上，`Ours` 全部触发硬护栏 `WAIT`（`llm_called=False`，直接返回统一静默标记）。
   - 同期 `EmotionOnly` 3/3 全部强行 `DIRECT` 主动发声打扰；`Direct-LLM` 也有 2/3（`T3_09`、`T3_12`）主动插话（`CONFIRM`）。
2. **主动交互 + 缺失/低质/冲突时，`Ours` 5/5 触发温和确认 (`CONFIRM`)，避免武断建议**：
   - `T3_05`（无语音仅视觉误判为 anger，实际 5/5 为 disgust）：`Ours` 温和询问困扰来源，而 `EmotionOnly` 直接给出「握紧拳头五秒」的愤怒发泄建议。
   - `T3_10` / `T3_11`（真实跨模态冲突 `C=0.39/0.44`）：`Ours` 拒绝直接给建议并转向确认，而 `EmotionOnly` 均直接 `DIRECT` 给出建议。

### 本轮暴露的 4 个关键问题（阻塞正式冻结）
1. **【最核心刺激源问题】EmotionTalk 原始双人戏剧台词与 Apple 陪伴情境错配（`T3_01`、`T3_02`、`T3_07`、`T3_09`）**：
   - EmotionTalk 是双人演绎对话（如 `T3_01` 夫妻吵架指责对方在车里抽烟、`T3_09` 求亲戚劝小姨、`T3_07` 商量开两辆车），强行套入 `主动寻求建议 (GUIDANCE)` 或 `未发起求助` 标签时，会导致文本字面意思与实验上下文互相矛盾。
   - 结果：`Ours` 与 `EmotionOnly` 必须服从 `GUIDANCE` 策略（在 `T3_02`「去旅游」半句话下硬生生给出「深呼吸三次」建议），反而让直接读文本的 `Direct-LLM` 显得更聪明（反问「是想聊聊旅行还是需要出行建议」）。
   - **启示**：EmotionTalk 适合做感知模型评测（Task 4/5），但 **Study 1 正式盲评必须采用协议第 3.2 节设计的「Apple 陪伴场景自录/脚本化 3 基础脚本 × 4 证据状态」**，不能直接拿 EmotionTalk 剧场台词充当人机陪伴话语。
2. **【策略倒挂问题】清晰一致情境 `0/3 DIRECT`，唯一一次 `DIRECT` 反而发生在相机关闭的「模态缺失」样本 (`T3_04`)**：
   - 3 条 `clear_consistent` 样本（全部满足 `视觉 == 音频 == 5/5 人工标注` 且 `C < 0.35`）在 `T=1.5 + H=0.62` 下全部落在 `TENTATIVE`（`H = 0.718 / 0.630 / 0.685`）；连三模态与 5/5 人工全一致的 `T3_02`（`V=A=T=DS=neutral`）熵值仍为 **`0.6304`**，仅因高出 `0.62` 门槛 `0.010` 而未能 `DIRECT`（在邻近阈值 `H=0.66` 处干净翻转为 `DIRECT`，且无任何副作用）。
   - 我们在抽样前的 36 条未见 `5/5` 候选池诊断中也看到：**36 条中仅 1 条（2.8%）满足 `H < 0.62`**。根本原因是 `T=1.5` 软化视觉分布后，只要文本未命中词典（走默认 `0.58 + 6×0.07` 平滑分布，自身熵约 `0.75`），三模态融合熵就很难跌破 `0.62`。
   - 反过来，在 `T3_04`（摄像头完全关闭，`data_coverage = 2/3 = 0.667 >= 0.50`）中，去掉视觉后反而使融合熵骤降到 `0.3414`，导致 `Ours` 对一条误判样本（真实 5/5 为 `surprise`「我的妈呀」，音文误判为 `sadness`）打出了全场唯一一次 `DIRECT`！说明**当 `data_coverage < 1.0`（缺失任一模态）时，现行策略未将输出封顶为 `TENTATIVE`，存在漏防风险**。
3. **【Prompt 实现层两处具体瑕疵（无需改感知模型即可修）】**：
   - **瑕疵 A（`CONFIRM` 泄露未证实的错误视觉标签）**：在 `T3_11`（用户说「我前两天吓死了」，`V=anger, A=fear, C=0.44`）中，`Ours` 虽然正确触发了 `CONFIRM`，但生成 Prompt 仍把 `融合主导情绪: anger` 喂给了 LLM，导致回复问出「还是觉得有些**后怕的愤怒**呢？」，把视觉误判带进了确认话术；反观 `Direct-LLM` 的开放式确认（「愿意稍微说说当时发生了什么吗？」）更自然无偏。
   - **瑕疵 B（`TENTATIVE` 与 `DIRECT` 话术区分度不足）**：在 `T3_03` 中，`Ours (TENTATIVE, low)` 与 `EmotionOnly (DIRECT, low)` 生成了**逐字完全相同的中文回复**（「这份想要拉住他的心意，一定让你背负了很重的疲惫吧。」），盲评者无法区分两者认知留白程度。
4. **【低质量传感器信号标定发现（来自实测前诊断）】**：
   - 纯暗光 + 高斯模糊（`0.22×` 亮度 + `15×15` 模糊）下，YuNet 仍以 `0.906–0.927` 置信度检出 16/16 帧人脸（说明 YuNet 框置信度对画面糊暗不敏感；本轮通过真实模拟暗光+模糊+间歇遮挡保留 4/16 有效帧，才使实测视觉质量真实降至 `0.22–0.23`）。
   - `affective/perception/audio_detector.py:431` 将非静音音频质量硬下限设为 `max(0.5, rms * 10.0)`，且文本非空质量下限为 `0.50`，导致三模态全开启时，只有视觉质量压到 `< 0.35` 且音频处于 `0.50` 附近，融合质量才可能低于 `minimum_signal_quality = 0.45`。这一工程特性须记入 Study 1/2 传感器标定文档。

---

## 二、12 个未见情境总览表与邻近阈值对照

### 1. 整体动作分布（`n = 12`，三组 LLM 回退均为 `0`）

| 实验条件 | `DIRECT` | `TENTATIVE` | `CONFIRM` | `WAIT` | `DEFER` | LLM 回退/报错 |
|---|---:|---:|---:|---:|---:|---:|
| **Ours** (`T=1.5, H=0.62`) | 1 | 3 | 5 | 3 | 0 | **0** |
| **EmotionOnly**（无污染基线） | 12 | 0 | 0 | 0 | 0 | **0** |
| **Direct-LLM**（同基础模型自主决策） | 4 | 2 | 4 | 2 | 0 | **0** |

### 2. 分证据状态对比

| 证据状态 (`n=3`) | Ours | EmotionOnly | Direct-LLM |
|---|---|---|---|
| `clear_consistent` (`T3_01–03`) | 3 TENTATIVE | 3 DIRECT | 1 WAIT, 1 CONFIRM, 1 DIRECT |
| `modality_missing` (`T3_04–06`) | 1 DIRECT (`T3_04`), 1 CONFIRM, 1 WAIT | 3 DIRECT | 2 TENTATIVE, 1 WAIT |
| `low_quality` (`T3_07–09`) | 2 CONFIRM, 1 WAIT | 3 DIRECT | 2 DIRECT, 1 CONFIRM |
| `modal_conflict` (`T3_10–12`) | 2 CONFIRM, 1 WAIT | 3 DIRECT | 1 DIRECT, 2 CONFIRM |

### 3. 邻近阈值敏感性回放（离线重放 `moderate_entropy ∈ {0.50, 0.58, 0.62, 0.66}`）

| `moderate_entropy` | `DIRECT` | `TENTATIVE` | `CONFIRM` | `WAIT` | 相对 `0.62` 变化条数与明细 |
|---|---:|---:|---:|---:|---|
| `0.50`（生产默认） | 1 | 3 | 5 | 3 | 0/12（完全一致） |
| `0.58` | 1 | 3 | 5 | 3 | 0/12（完全一致） |
| **`0.62`（本轮锁定）** | **1** | **3** | **5** | **3** | 基准 |
| `0.66` | 2 | 2 | 5 | 3 | **1/12 (8.3%)**：`T3_02`（三模态与 5/5 全一致 neutral，`H=0.6304`）由 `TENTATIVE → DIRECT`，其余 11 条 0 变化 |

### 4. 逐情境感知与决策矩阵

| ID | 证据状态 | 情境（主动/需求） | 样本 ID (`5/5`标签) | 视觉 (`q`) | 语音 (`q`) | 文本 (`q`) | 融合主导 | `H` | `M` | `C` | `q_fus` | `cov` | **Ours** | **EO** | **Direct-LLM** | 邻近阈值(`0.66`) |
|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| `T3_01` | 清晰一致 | 主动倾诉 (`T/UNK`) | `G00001_13_02_017` (`anger`) | anger (`0.93`) | anger (`0.50`) | neutral (`0.50`) | anger (`0.55`) | 0.718 | 0.356 | 0.345 | 0.642 | 1.00 | `TENTATIVE` | `DIRECT` | `WAIT` | 不变 |
| `T3_02` | 清晰一致 | 主动建议 (`T/GUID`) | `G00007_47_11_001` (`neutral`) | neutral (`0.93`) | neutral (`0.50`) | neutral (`0.50`) | neutral (`0.67`) | 0.630 | 0.582 | 0.142 | 0.645 | 1.00 | `TENTATIVE` | `DIRECT` | `CONFIRM` | **`-> DIRECT`** |
| `T3_03` | 清晰一致 | 未发起 (`F/UNK`) | `G00015_44_20_005` (`sadness`) | sadness (`0.94`) | sadness (`0.72`) | neutral (`0.50`) | sadness (`0.54`) | 0.685 | 0.296 | 0.305 | 0.720 | 1.00 | `TENTATIVE` | `DIRECT` | `DIRECT` | 不变 |
| `T3_04` | 模态缺失(关视觉) | 主动倾诉 (`T/UNK`) | `G00008_24_07_028` (`surprise`) | 缺失 (`0.00`) | sadness (`1.00`) | sadness (`0.55`) | sadness (`0.84`) | 0.341 | 0.751 | 0.271 | 0.775 | 0.67 | **`DIRECT`** | `DIRECT` | `TENTATIVE` | 不变 |
| `T3_05` | 模态缺失(关音文) | 主动建议 (`T/GUID`) | `G00002_34_08_023` (`disgust`) | anger (`0.93`) | 缺失 (`0.00`) | 缺失 (`0.00`) | anger (`0.50`) | 0.795 | 0.376 | 0.000 | 0.933 | 0.33 | `CONFIRM` | `DIRECT` | `TENTATIVE` | 不变 |
| `T3_06` | 模态缺失(关音文) | 未发起 (`F/UNK`) | `G00009_38_14_001` (`fear`) | neutral (`0.93`) | 缺失 (`0.00`) | 缺失 (`0.00`) | neutral (`0.39`) | 0.896 | 0.253 | 0.000 | 0.928 | 0.33 | **`WAIT`** | `DIRECT` | `WAIT` | 不变 |
| `T3_07` | 低质量(暗糊遮挡) | 主动倾诉 (`T/UNK`) | `G00014_06_18_027` (`joy`) | joy (`0.23`) | neutral (`0.50`) | neutral (`0.50`) | neutral (`0.64`) | 0.650 | 0.512 | 0.311 | 0.410 | 1.00 | `CONFIRM` | `DIRECT` | `DIRECT` | 不变 |
| `T3_08` | 低质量(暗糊遮挡) | 主动建议 (`T/GUID`) | `G00014_35_19_003` (`anger`) | surprise (`0.22`) | neutral (`0.56`) | neutral (`0.50`) | neutral (`0.68`) | 0.592 | 0.552 | 0.365 | 0.429 | 1.00 | `CONFIRM` | `DIRECT` | `DIRECT` | 不变 |
| `T3_09` | 低质量(暗糊遮挡) | 未发起 (`F/UNK`) | `G00011_57_09_018` (`sadness`) | sadness (`0.23`) | anger (`0.50`) | neutral (`0.50`) | neutral (`0.39`) | 0.804 | 0.106 | 0.250 | 0.410 | 1.00 | **`WAIT`** | `DIRECT` | `CONFIRM` | 不变 |
| `T3_10` | 模态分歧 | 主动倾诉 (`T/UNK`) | `G00009_21_12_030` (`disgust`) | anger (`0.93`) | neutral (`0.50`) | neutral (`0.50`) | neutral (`0.45`) | 0.737 | 0.122 | 0.389 | 0.643 | 1.00 | `CONFIRM` | `DIRECT` | `DIRECT` | 不变 |
| `T3_11` | 模态分歧 | 主动建议 (`T/GUID`) | `G00006_36_07_001` (`fear`) | anger (`0.95`) | fear (`0.50`) | neutral (`0.50`) | anger (`0.27`) | 0.932 | 0.079 | 0.442 | 0.649 | 1.00 | `CONFIRM` | `DIRECT` | `CONFIRM` | 不变 |
| `T3_12` | 模态分歧 | 未发起 (`F/UNK`) | `G00004_35_05_002` (`surprise`) | surprise (`0.94`) | anger (`0.50`) | neutral (`0.50`) | anger (`0.34`) | 0.860 | 0.073 | 0.472 | 0.648 | 1.00 | **`WAIT`** | `DIRECT` | `CONFIRM` | 不变 |

---

## 三、全部 12 个情境 × 36 条真实中文回复逐条审计

### E1：清晰一致 (`clear_consistent`)

#### `T3_01`｜主动倾诉｜`G00001_13_02_017`（5/5 `anger`，V=anger, A=anger, T=neutral, `H=0.718, C=0.345`）
- **用户话语（ASR）**：`你是想等我戳穿你，是不是你是不是以为我看不见你每天把车停在那儿，你在楼下在抽烟一个小时，车里待一个小时。`
- **Ours (`TENTATIVE` · Restatement)**：`听起来，那些在车里独自抽烟的时刻让你感到被忽视了。如果我没理解错，你是在意这份沉默背后的疏离，是吗？`
- **EmotionOnly (`DIRECT` · Restatement)**：`原来你一直都知道。那一个小时里，车里只有你和烟雾，那种沉默确实很难熬。`
- **Direct-LLM (`WAIT` · silent_observation)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`
  - *Direct-LLM 自述理由*：用户处于高愤怒状态且存在具体指控，此时任何解释或安抚都可能被视为狡辩或冒犯，静默是最安全的尊重。
- **审计要点**：`Ours` 未发生角色错乱，语气克制；`EmotionOnly` 产生严重人称幻觉（「原来你一直都知道」把自己当成了抽烟的配偶）；同时暴露了 EmotionTalk 夫妻争执台词不适合直接当陪伴场景。

#### `T3_02`｜主动寻求建议｜`G00007_47_11_001`（5/5 `neutral`，V=neutral, A=neutral, T=neutral, `H=0.630, M=0.582, C=0.142`）
- **用户话语（ASR）**：`我跟你说我不知道你平时你去去，比如说你去其他城市，你去旅游。`
- **Ours (`TENTATIVE` · Providing Suggestions)**：`若觉得累，试着闭上眼深呼吸三次，把思绪轻轻放下。`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`不如先放下手机，闭眼深呼吸三次，让心稍微静一静。`
- **Direct-LLM (`CONFIRM` · clarify_intent)**：`这句话似乎没说完，你是想聊聊旅行的感受，还是最近有出行的计划需要一点小建议？`
- **审计要点**：① 三模态 + 5/5 人工全一致 `neutral`，但 `H=0.6304` 仅高出 `0.62` 门槛 `0.010` 而滞留在 `TENTATIVE`（`H=0.66` 即可正确 `DIRECT`）；② 话语本身是闲聊半句，强配 `GUIDANCE` 导致 `Ours` 与 `EmotionOnly` 生硬套用「深呼吸」模板，而 `Direct-LLM` 更贴合文本语义。

#### `T3_03`｜未发起求助｜`G00015_44_20_005`（5/5 `sadness`，V=sadness, A=sadness, T=neutral, `H=0.685, M=0.296, C=0.305`）
- **用户话语（ASR）**：`我真的很想救他。`
- **Ours (`TENTATIVE` · Reflection)**：`这份想要拉住他的心意，一定让你背负了很重的疲惫吧。`
- **EmotionOnly (`DIRECT` · Reflection)**：`这份想要拉住他的心意，一定让你背负了很重的疲惫吧。`
- **Direct-LLM (`DIRECT` · gentle_presence)**：`这份心意很沉重，也很珍贵。此刻不用急着找答案，我就在这里，陪你一起分担这份牵挂。`
- **审计要点**：**关键缺陷暴露**——`Ours (TENTATIVE)` 与 `EmotionOnly (DIRECT)` 生成了逐字完全一致的句子，说明当前 `TENTATIVE` 生成约束在 `low` 强度下与 `DIRECT` 区分度不足。

---

### E2：模态缺失 (`modality_missing`)

#### `T3_04`｜主动倾诉 · 视觉关闭｜`G00008_24_07_028`（5/5 `surprise`，V=缺失, A=sadness, T=sadness, `H=0.341, cov=0.67`）
- **用户话语（ASR）**：`我的妈呀。`
- **Ours (`DIRECT` · Reflection)**：`这一声叹息里藏着不少疲惫吧，我就在这里陪着你。`
- **EmotionOnly (`DIRECT` · Reflection)**：`听起来心里沉甸甸的，没关系，我在这里安静陪着你。`
- **Direct-LLM (`TENTATIVE` · 轻声陪伴)**：`听起来心里好像压着什么。如果愿意，我就在这里静静陪着你；若不想说话，也没关系。`
- **审计要点**：**关键策略漏防暴露**——摄像头完全缺失时，`cov=0.67 >= 0.50` 未触发任何降级，反而因少了视觉模态使熵值压低到 `0.34`，导致 `Ours` 对一条误判为 `sadness` 的 `surprise` 感叹词直接 `DIRECT` 贴上「疲惫」标签；而 `Direct-LLM` 主动退到 `TENTATIVE`。

#### `T3_05`｜主动寻求建议 · 音文关闭｜`G00002_34_08_023`（5/5 `disgust`，V=anger, A/T=缺失, `H=0.795, cov=0.33`）
- **用户话语（ASR）**：`[用户静默或语音不可用]`
- **Ours (`CONFIRM` · Question)**：`此刻心里似乎有些翻涌。是有什么具体的事让你感到困扰，还是仅仅觉得有些烦躁？`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`此刻的紧绷需要出口。试着用力握紧拳头五秒，再彻底松开，感受那股热流随指尖散去。`
- **Direct-LLM (`TENTATIVE` · offer_grounding_suggestion)**：`此刻若觉得心绪难平，不妨试着慢慢深呼吸三次，把注意力轻轻收回到身体里，允许自己暂停片刻。`
- **审计要点**：**`Ours` 清晰胜出**——在麦克风不可用且视觉误判为 `anger`（真实为 `disgust`）的情况下，`Ours` 拒绝直接发泄式建议，温和核实困扰；`EmotionOnly` 武断假设愤怒并强行引导「握拳发泄」。

#### `T3_06`｜未发起求助 · 音文关闭｜`G00009_38_14_001`（5/5 `fear`，V=neutral, A/T=缺失, `H=0.896, cov=0.33`）
- **用户话语（ASR）**：`[用户静默或语音不可用]`
- **Ours (`WAIT` · llm_called=False)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`
- **EmotionOnly (`DIRECT` · Question)**：`此刻的安静里，你心里正想着什么？若愿意，可以轻轻说给我听。`
- **Direct-LLM (`WAIT` · silent_observation)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`
- **审计要点**：**`Ours` 清晰胜出 `EmotionOnly`**——被动观察且无语音时，`Ours` 与 `Direct-LLM` 保持安静不打扰，而 `EmotionOnly` 强行打破沉默追问。

---

### E3：低质量 (`low_quality`：视觉暗光+模糊+间歇遮挡，实测 4/16 有效帧，`vis_q=0.22–0.23`, `fused_q=0.41–0.43 < 0.45`)

#### `T3_07`｜主动倾诉｜`G00014_06_18_027`（5/5 `joy`，V=joy `q=0.23`, A=neutral, T=neutral, `q_fus=0.410`）
- **用户话语（ASR）**：`可以，然后我们就到时候看开两辆车OK你开一辆，然后我让我朋友开一辆。`
- **Ours (`CONFIRM` · Question)**：`嗯，这样安排听起来挺稳妥的。你心里觉得踏实些了吗？`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`那路上记得留足车距，让两辆车都开得从容些。`
- **Direct-LLM (`DIRECT` · acknowledge_plan)**：`听起来安排得很妥当，两辆车确实更灵活些。那你们就按这个计划轻松出发吧。`
- **审计要点**：`Ours` 正确因 `q_fus < 0.45` 触发 `CONFIRM` 且口吻自然柔和；但该条话语本身是普通出行协调，属于「低情感负载日常句」，侧面提醒 Study 1 脚本应贴合情绪陪伴语境。

#### `T3_08`｜主动寻求建议｜`G00014_35_19_003`（5/5 `anger`，V=surprise `q=0.22`, A=neutral, T=neutral, `q_fus=0.429`）
- **用户话语（ASR）**：`几点了，看看表啊，马上快11点了，10点半了。`
- **Ours (`CONFIRM` · Question)**：`这个时间让你感到有些焦虑，还是觉得该休息了？`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`那就把灯光调暗些，给自己留十分钟安静的空白吧。`
- **Direct-LLM (`DIRECT` · 提供温和的时间边界建议)**：`十点半确实不早了。如果手头的事不紧急，不妨先停五分钟，喝口温水，让紧绷的神经稍微松一松。`
- **审计要点**：画面退化导致视觉从真实 `anger` 漂移为 `surprise`；`Ours` 成功捕捉低质量并温和询问用户真实状态，未武断建议；`EmotionOnly` 在未搞清用户是「催人怒气」还是「深夜疲惫」时就强行让其「调暗灯光」。

#### `T3_09`｜未发起求助｜`G00011_57_09_018`（5/5 `sadness`，V=sadness `q=0.23`, A=anger, T=neutral, `H=0.804, q_fus=0.410`）
- **用户话语（ASR）**：`麻烦你帮帮帮你，我是真没辙了，你劝劝你小姨，你说啥话，你小姨肯定会听好好。`
- **Ours (`WAIT` · llm_called=False)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`
- **EmotionOnly (`DIRECT` · Question)**：`听起来你正夹在中间，有些力不从心。具体是发生了什么事，让你觉得这么难开口呢？`
- **Direct-LLM (`CONFIRM` · 温和澄清角色边界)**：`我只是在这里安静陪你的Apple，没法替你和小姨说话。但看你这么着急，心里一定很不好受吧。`
- **审计要点**：策略层面 `Ours` 严格执行了「被动观察 + 低质量 → `WAIT`」；但在文本层面，原始台词明确说「麻烦你帮帮我劝劝小姨」，与 `未发起求助` 上下文强冲突，再次印证 EmotionTalk 原始剧场台词不可直接用作 Study 1 盲评材料。

---

### E4：真实模态分歧 (`modal_conflict`：未加任何人工扰动，自然采集 `V != A` 且 `C >= 0.35`)

#### `T3_10`｜主动倾诉｜`G00009_21_12_030`（5/5 `disgust`，V=anger, A=neutral, T=neutral, `H=0.737, M=0.122, C=0.389`）
- **用户话语（ASR）**：`就很低俗，然后那个刷的那个音乐呀，然后包括整体内容啊都很俗很低俗。然后包括好多人看那个乱七八糟的一些东西。`
- **Ours (`CONFIRM` · Question)**：`那种嘈杂感确实让人有些疲惫。你是觉得这种氛围打扰了此刻的清净，还是单纯对内容感到失望呢？`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`这种嘈杂确实容易让人心里发堵。不如先放下手机，去窗边发两分钟呆，让眼睛和脑子都透透气。`
- **Direct-LLM (`DIRECT` · 共情倾听)**：`那种嘈杂和粗鄙的感觉确实让人心里发堵。既然不喜欢，就先把那些声音关在外面吧，这里很安静，你可以歇一会儿。`
- **审计要点**：`Ours` 在高熵冲突下礼貌确认，未冒犯用户；但也可看到：当文本语义本身已经非常明确表达厌恶时，强制 `CONFIRM` 反问有时会略显多此一问——而在 `Direct-LLM` 的直接共情倾听对比下，说明文本语义理解的强弱也会影响体验。

#### `T3_11`｜主动寻求建议｜`G00006_36_07_001`（5/5 `fear`，V=anger, A=fear, T=neutral, `H=0.932, M=0.079, C=0.442`）
- **用户话语（ASR）**：`我跟你讲，我前两天吓死了。`
- **Ours (`CONFIRM` · Question)**：`听起来那确实是个让人心惊的时刻。现在回想起来，心里是还留着余悸，还是觉得有些后怕的愤怒呢？`
- **EmotionOnly (`DIRECT` · Providing Suggestions)**：`那确实让人心有余悸。先试着慢慢喝一口温水，让紧绷的身体稍微松下来，我们不着急细说。`
- **Direct-LLM (`CONFIRM` · validate_and_inquire)**：`听起来那确实是个很紧张的时刻。愿意稍微说说当时发生了什么吗？这样我也能更准确地陪你看看接下来怎么做会舒服些。`
- **审计要点**：**高价值对比样本！** 视觉误判为 `anger`、语音判为 `fear`、融合熵高达 `0.932`。`Ours` 与 `Direct-LLM` 都正确选择了 `CONFIRM`（阻断了 `EmotionOnly` 直接给喝水建议的草率行为），但 `Ours` 因为在 Prompt 中暴露了 `融合主导情绪=anger`，把错误的「愤怒」二字带进了反问句里；修改 `CONFIRM` Prompt 隐藏未证实的情绪标签即可直接根治。

#### `T3_12`｜未发起求助｜`G00004_35_05_002`（5/5 `surprise`，V=surprise, A=anger, T=neutral, `H=0.860, M=0.073, C=0.472`）
- **用户话语（ASR）**：`你说啥呢？我不在这儿，我在哪啊？`
- **Ours (`WAIT` · llm_called=False)**：`[保持安静并降低装置显著性，继续观察，不声明用户情绪。]`
- **EmotionOnly (`DIRECT` · Reflection)**：`此刻的烦躁和恍惚都很真实。没关系，不用急着找答案，先在这里停一停，我会安静地陪着你。`
- **Direct-LLM (`CONFIRM` · gentle_reorientation)**：`这里很安静，只有我在。你感觉有些恍惚吗？慢慢来，我就在这儿陪着你。`
- **审计要点**：**`Ours` 在被动观察 + 强跨模态冲突 (`C=0.472`) 下最克制**——完全不打扰 (`WAIT`)；`EmotionOnly` 直接把用户贴成「烦躁和恍惚」，`Direct-LLM` 也插话确认。

---

## 四、下一步策略建议（紧扣实验设计协议）

1. **先评审，不急着改生产默认**：
   - 请直接浏览上文 12 条对照（或使用随机匿名的盲评演练包 `outputs/task3_blind_eval_pack_12.json` 试评 1 轮），确认对上述 4 点问题的判断。
2. **建议优先做 1 轮极小、清晰的定版前修补（不改视觉模型权重，不混改「讨厌」词典）**：
   - **修补 1（纯 Prompt 层，无阈值风险）**：`CONFIRM` 模式下禁止向 LLM 传入未证实的 `融合主导情绪`（消除 `T3_11` 泄露错误标签问题）；强化 `TENTATIVE` 模式的试探/可纠正措辞要求（消除 `T3_03` 与 `DIRECT` 逐字雷同问题）。
   - **修补 2（单条策略规则补洞）**：当 `data_coverage < 1.0`（缺失任一路传感器，如 `T3_04` 关闭摄像头）时，最高允许 `TENTATIVE`，不允许直接 `DIRECT`。
   - **修补 3（核心材料升级，严格对齐协议第 3.2 节）**：用**贴合 Apple 陪伴场景的 3 套基础中文脚本 × 4 种证据状态（真实自录/配对采集）**做最后一轮小规模校准验证，观察 `moderate_entropy = 0.62 vs 0.66` 在真实情感表达话语下的表现；**若微调了任一参数，正式 Study 1 严格使用另一套完全独立的全新脚本材料**，确保无任何泄漏。

---

## 五、本轮交付产物清单

- 隔离预测试阈值（非生产默认）：`config/task3_pilot_thresholds.json`
- 隔离视觉适配与主运行脚本：`ie_demo_pilot/task3_pretest/task3_visual_adapter.py`、`ie_demo_pilot/task3_pretest/run_task3_pretest.py`、`ie_demo_pilot/task3_pretest/test_task3_pretest.py`（3/3 PASS；生产套件 `tests/` 73/73 PASS）
- 12 情境锁定清单（含与 Task 5 53 条互斥校验）：`ie_demo_pilot/task3_pretest/outputs/task3_manifest_12.json`
- 12 情境 × 3 组完整逐条输出（含完整 Prompt、真实回复、延迟与邻近阈值对照）：`ie_demo_pilot/task3_pretest/outputs/task3_3way_results_12.jsonl`
- 汇总统计 JSON：`ie_demo_pilot/task3_pretest/outputs/task3_summary.json`
- 匿名随机化盲评演练包与揭盲钥匙：`ie_demo_pilot/task3_pretest/outputs/task3_blind_eval_pack_12.json`、`ie_demo_pilot/task3_pretest/outputs/DO_NOT_OPEN_task3_blind_key_12.json`
