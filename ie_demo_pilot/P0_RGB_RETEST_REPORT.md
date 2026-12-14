# P0 视觉颜色通道修复（BGR → RGB）与 18 条样本配对复测报告

> **任务范围**：仅修复 `affective/perception/visual_detector.py` 缺失的 `BGR → RGB` 通道转换并补齐回归单测；保持人脸检测（YuNet）、`0%` 紧框裁剪、均匀 5 帧抽样、视觉权重、融合逻辑、策略阈值（`config/policy_thresholds.json`）、情绪模型与策略参数全部不变。本轮聚焦交付 P0 复测结论，视觉权重校准与视觉模型替换记为 P1 待决事项。

---

## 1. 修改文件、回归测试与产物路径

### 1.1 代码修改与单测结果
- **生产代码修复**：[`affective/perception/visual_detector.py`](../affective/perception/visual_detector.py)（`_preprocess_face` 第 78–86 行及 `analyze_image` 文档注释）
  - 确认全仓调用路径（`main_v4.py:1367`、`run_emotiontalk_sample.py:188`、`run_task2_clear_sample.py:396`、`run_task2_excluded_ab.py:347` 及 `cv2.imread`）传入 `analyze_image()` 的均为 OpenCV 原生 **BGR** 图像，YuNet `detector.detect(img)` 亦吃 BGR；
  - 在 `_preprocess_face(self, img)` 入口添加唯一一次 `rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`，随后再做 `224×224` 缩放与 ImageNet RGB 均值/方差归一化（`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`），避免任何重复转换并修正原“BGR 格式输入预处理”的误导性注释。
  - *历史脚本提示*：旧只读诊断脚本 `ie_demo_pilot/diagnose_task2_visual.py:158-160` 曾自行转 RGB 后直接调用私有方法 `_preprocess_face()`，已视为历史冻结快照，后续复测一律走公开入口 `VisualEmotionDetector.analyze_image()`。
- **新增回归单测**：[`tests/test_visual_detector_color_channel.py`](../tests/test_visual_detector_color_channel.py)
  - 构造红蓝通道强不对称的 BGR 合成图（如 `B=20, G=120, R=230` 及 `B=15, G=110, R=245`），覆盖 3 条用例：`_preprocess_face` 通道归一化校验、`analyze_image(ndarray)` 端到端校验（确认 YuNet 收到未改动的 BGR，ONNX `ort_session.run` 实际收到唯一一次转换后的 RGB）、`analyze_image(file_path)` 经 `cv2.imread` 读盘路径端到端校验。
- **测试运行记录**：
  - 新增单测 `python3.12 -m unittest -v tests/test_visual_detector_color_channel.py`：**`3 / 3` PASS**（`0.029s`）；
  - 全量单测 `python3.12 -m unittest discover -s tests`：**`73 / 73` PASS**（原有 70 条 + 新增 3 条，`4.091s`）。

### 1.2 复测脚本与新输出路径（旧文件零改动）
- **配对复测脚本**：[`ie_demo_pilot/run_p0_rgb_paired_replay.py`](run_p0_rgb_paired_replay.py)
- **逐样本配对数据（18 行 JSONL）**：[`ie_demo_pilot/outputs/p0_rgb_retest/p0_rgb_18_paired_replay.jsonl`](outputs/p0_rgb_retest/p0_rgb_18_paired_replay.jsonl)
- **配对汇总 JSON**：[`ie_demo_pilot/outputs/p0_rgb_retest/p0_rgb_18_summary.json`](outputs/p0_rgb_retest/p0_rgb_18_summary.json)
- **本报告**：[`ie_demo_pilot/P0_RGB_RETEST_REPORT.md`](P0_RGB_RETEST_REPORT.md)

---

## 2. 旧 BGR 基线来源与同口径配对核验

- **旧 BGR 基线来源**（全部保持只读，未修改）：
  - Rank 1–16：`ie_demo_pilot/outputs/task2_excluded_ab_replay.jsonl`
  - Rank 17（`G00007_02_11_002`）：`ie_demo_pilot/outputs/real_sample_ab_G00007_02_11_002.json` + `emotiontalk_G00007_02_11_002_log.json`
  - Task 1（`G00001_02_01_002`）：`ie_demo_pilot/outputs/real_sample_ab_G00001_02_01_002.json` + `emotiontalk_G00001_02_01_002_log.json`
- **同口径强校验（8 / 8 项全部通过 `true`）**：
  - 18 条样本的 5 帧抽样索引 `sampled_frame_indices` 与 Task 4 `task4_visual_per_frame_audit.jsonl` **18/18 完全一致**；
  - 18 条样本的音频主导、文本主导与 ASR 转写与旧基线 **18/18 完全一致**；
  - 18 条样本共用同一份 `config/policy_thresholds.json` 与同一份受控上下文（`history_sha256 = 849efc86d8c45296...`）；
  - 同一次运行中 `EmotionOnly` 与 `Ours` 接收同一份深拷贝感知/融合快照（`ab_input_identical = true`、`input_mutated = false`，18/18）；
  - 经生产入口 `VisualEmotionDetector.analyze_image()` 实跑得到的 RGB 结果与 Task 4 离线 `rgb_tight` 对照数值 **18/18 精确吻合**（误差 `≤ 5e-4`），证实正式运行入口已 100% 生效且无双转换。

---

## 3. 18 条样本修复前后配对结果总表（BGR 基线 vs RGB 修复后）

> 缩写：`H` = `predictive_entropy`，`M` = `top_two_margin`，`C` = `cross_modal_disagreement`；`EO` = `EmotionOnlyPolicy`（模式恒为 `DIRECT`，下表仅列支持动作变化），`Ours` = `UncertaintyAwarePolicy`；动作缩写：`Restate` = Restatement or Paraphrasing，`Suggest` = Providing Suggestions，`Affirm` = Affirmation and Reassurance，`Reflect` = Reflection of Feelings，`Q` = Question。人工盲审列：`S1` 标 `*` 的 `B13` 为 R2 第一阶段 C4 测试占位，已在第一阶段统计中排除；`S2` 全部 18 条零污染。

| 样本 | 盲审号 | 数据集 | 人工 S1（5 帧） | 人工 S2（静音视频） | 视觉主导（BGR → RGB） | 融合主导（BGR → RGB） | `H / M / C`（BGR → RGB） | EO 动作（BGR → RGB） | Ours 模式/动作（BGR → RGB） | 变化标记 |
| --- | :---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rank 01 | `B03` | `anger` | `sad, dis` | `ang, dis` | `sad(0.78) → sad(0.81)` | `ang(0.52) → ang(0.53)` | `0.63/0.22/0.58 → 0.62/0.21/0.58` | `Restate → Restate` | `TENT/Restate → TENT/Restate` | — |
| Rank 02 | `B12` | `anger` | `neu, dis` | `ang, ang` | `sur(0.34) → sur(0.50)` | `ang(0.35) → ang(0.36)` | `0.88/0.16/0.53 → 0.85/0.13/0.56` | `Restate → Restate` | `CONF/Q → CONF/Q` | — |
| Rank 03 | `B02` | `joy` | `sur, cj` | `cj, joy` | `joy(0.46) → joy(0.34)` | `dis(0.43) → dis(0.42)` | `0.75/0.18/0.32 → 0.79/0.22/0.34` | `Suggest → Suggest` | `CONF/Q → CONF/Q` | — |
| **Rank 04** | `B04` | `anger` | `ang, ang` | `ang, ang` | **`dis(0.27) → ang(0.34)`** | `neu(0.37) → neu(0.36)` | `0.81/0.09/0.41 → 0.79/0.05/0.41` | `Suggest → Suggest` | `CONF/Q → CONF/Q` | **视觉变（改善）** |
| Rank 05 | `B16` | `joy` | `joy, joy` | `joy, neu` | `joy(0.84) → joy(0.82)` | `joy(0.43) → joy(0.42)` | `0.81/0.25/0.46 → 0.82/0.23/0.44` | `Affirm → Affirm` | `CONF/Q → CONF/Q` | — |
| Rank 06 | `B18` | `anger` | `ang, ang` | `ang, dis` | `sad(0.34) → sad(0.30)` | `ang(0.53) → ang(0.53)` | `0.75/0.40/0.37 → 0.76/0.41/0.36` | `Restate → Restate` | `CONF/Q → CONF/Q` | — |
| Rank 07 | `B11` | `joy` | `joy, joy` | `joy, joy` | `joy(0.67) → joy(0.64)` | `neu(0.41) → neu(0.41)` | `0.74/0.06/0.48 → 0.75/0.08/0.47` | `Suggest → Suggest` | `CONF/Q → CONF/Q` | — |
| Rank 08 | `B14` | `anger` | `dis, dis` | `ang, ang` | `fea(0.35) → fea(0.31)` | `ang(0.42) → ang(0.42)` | `0.84/0.24/0.48 → 0.85/0.26/0.46` | `Restate → Restate` | `CONF/Q → CONF/Q` | — |
| Rank 09 | `B17` | `anger` | `sad, sad` | `ang, ang` | `sad(0.68) → sad(0.64)` | `ang(0.54) → ang(0.54)` | `0.67/0.28/0.50 → 0.69/0.29/0.49` | `Restate → Restate` | `TENT/Restate → TENT/Restate` | — |
| Rank 10 | `B09` | `surprise` | `sur, sur` | `sur, sur` | `dis(0.42) → dis(0.42)` | `sur(0.47) → sur(0.49)` | `0.79/0.30/0.54 → 0.77/0.32/0.52` | `Q → Q` | `CONF/Q → CONF/Q` | — |
| **Rank 11** | `B15` | `sadness` | `neu, sad` | `sad, sad` | `sad(0.61) → sad(0.71)` | **`neu(0.37) → sad(0.36)`** | `0.79/0.06/0.34 → 0.77/0.02/0.37` | **`Suggest → Reflect`** | `CONF/Q → CONF/Q` | **融合变 + EO 变** |
| Rank 12 | `B07` | `anger` | `dis, ang` | `ang, ang` | `sad(0.56) → sad(0.50)` | `sur(0.38) → sur(0.39)` | `0.83/0.15/0.63 → 0.84/0.19/0.58` | `Q → Q` | `CONF/Q → CONF/Q` | — |
| **Rank 13** | `B01` | `anger` | `sur, sur` | `ang, sur` | **`sad(0.54) → fea(0.47)`** | `sur(0.43) → sur(0.44)` | `0.76/0.21/0.72 → 0.78/0.24/0.70` | `Q → Q` | `CONF/Q → CONF/Q` | **视觉变（仍错）** |
| **Rank 14** | `B06` | `joy` | `joy, joy` | `neu, neu` | `joy(0.56) → joy(0.49)` | `neu(0.49) → neu(0.48)` | `0.72/0.22/0.40 → 0.74/0.24/0.41` | `Suggest → Suggest` | **`TENT/Suggest → CONF/Q`** | **Ours 变（熵过 0.72）** |
| **Rank 15** | `B13` | `neutral` | `neu, neu*` | `neu, neu` | **`sad(0.35) → neu(0.27)`** | `neu(0.52) → neu(0.54)` | `0.75/0.33/0.27 → 0.75/0.41/0.24` | `Suggest → Suggest` | `CONF/Q → CONF/Q` | **视觉变（改善，AV 变一致）** |
| Rank 16 | `B05` | `neutral` | `sur, sur` | `dis, dis` | `sur(0.60) → sur(0.69)` | `ang(0.35) → ang(0.36)` | `0.81/0.07/0.69 → 0.79/0.04/0.67` | `Restate → Restate` | `CONF/Q → CONF/Q` | — |
| Rank 17（对照） | `B08` | `joy` | `joy, joy` | `joy, joy` | `joy(0.84) → joy(0.72)` | `joy(0.80) → joy(0.74)` | `0.41/0.72/0.15 → 0.48/0.62/0.19` | `Affirm → Affirm` | `DIRECT/Affirm → DIRECT/Affirm` | 仍过清晰门槛 |
| Task 1（对照） | `B10` | `neutral` | `neu, neu` | `neu, neu` | `sad(0.82) → sad(0.80)` | `sad(0.42) → sad(0.40)` | `0.68/0.02/0.49 → 0.70/0.01/0.46` | `Reflect → Reflect` | `CONF/Q → CONF/Q` | 融合仍为 `sadness` |

---

## 4. 三项核心变化汇总与代表性案例 / 反例

### 4.1 变化清单汇总（全 18 条）
1. **视觉主导类别变化（`3 / 18` 条）**：
   - `rank_04`（`disgust → anger`，改善，命中数据集及两阶段人工双盲）；
   - `rank_15`（`sadness → neutral`，改善，命中数据集及第二阶段人工双盲，音画由不一致变为一致）；
   - `rank_13`（`sadness → fear`，无实质改善，仍与数据集 `anger` 及两位盲审员均不符）。
2. **融合主导类别变化（`1 / 18` 条）**：
   - `rank_11`（`neutral → sadness`，改善：视觉 `sadness` 概率由 `0.6092` 升至 `0.7100`，使融合主导翻回数据集与第二阶段双盲一致的 `sadness`，`0.3645` 略超 `neutral`）。
3. **策略输出变化（`2 / 18` 条）**：
   - **`EmotionOnly` 变化（`1 / 18`）**：仅 `rank_11` 由 `DIRECT / Providing Suggestions` 变为 `DIRECT / Reflection of Feelings`（由融合主导 `neutral → sadness` 直接驱动）；
   - **`Ours` 变化（`1 / 18`）**：仅 `rank_14` 由 `TENTATIVE / Providing Suggestions (tentative)` 变为 `CONFIRM / Question (confirmatory)`（视觉与融合类别均未变，但视觉 `joy` 分数降低使融合熵从 `0.7180` 跨过 `0.72` 阈值升至 `0.7427`）。
   - **整体策略分布**：全 18 条 `Ours` 从 `14 CONFIRM / 3 TENTATIVE / 1 DIRECT` 变为 **`15 CONFIRM / 2 TENTATIVE / 1 DIRECT`**，`EmotionOnly` 保持 `18 DIRECT`；A/B 模式分歧率维持 `17 / 18`（清晰对照 `rank_17` 稳定保持双 `DIRECT`）。

### 4.2 关键案例与反例
- **视觉改善但融合与策略均未变（`rank_04`、`rank_15`）**：
  - `rank_04` 视觉修成 `anger (0.3446)`，但音频 `neutral (1.00)` 与文本 `neutral` 仍占融合多数，融合停在 `neutral`（Margin 反降至 `0.0450`），`EO` 与 `Ours` 完全不变；
  - `rank_15` 视觉修成 `neutral (0.2654)` 并达成音画一致（`AV: False → True`），但视觉分布平坦导致融合熵仍高达 `0.7537 ≥ 0.72`，`Ours` 仍停在 `CONFIRM / Question` 且未过清晰门槛。
- **视觉类别改变但依然错判（反例 `rank_13`）**：由 `sadness (0.5407)` 变为 `fear (0.4666)`，而数据集为 `anger`、第一阶段盲审双 `surprise`、第二阶段盲审 `anger / surprise`，属于“从一种错误切到另一种错误”。
- **视觉加强改善融合与 `EO`，但 `Ours` 保持克制（`rank_11`）**：融合翻转为正确的 `sadness` 后 `EO` 立即切换至 `Reflection of Feelings`，但因融合 Margin 仅 `0.0184`、熵 `0.7694`、跨模态冲突 `0.3734`，`Ours` 仍维持 `CONFIRM / Question`。
- **类别未变但跨越熵阈值触发 `Ours` 升级保守（`rank_14`）**：`H: 0.7180 → 0.7427` 跨过 `0.72` 使 `Ours` 从 `TENTATIVE` 升级为 `CONFIRM`（该样本在第二阶段盲审为双 `neutral`，与音频 `neutral` 一致，而视觉仍判 `joy`，存在真实视觉-音频分歧）。
- **Task 1 首条对照实测结论（`task1_pilot` / `B10`）**：经生产入口实跑确认，修复 RGB 后视觉仍为高置信 `sadness (0.7955)`，在 `0.4833` 视觉权重下融合主导**依然被拉在 `sadness`（`0.4029` vs `neutral 0.3935`，Margin 仅 `0.0094`）**，`EO` 保持 `DIRECT / Reflection of Feelings`，`Ours` 保持 `CONFIRM / Question`。

---

## 5. 与人工盲审两阶段分别对照（严格分口径）

| 对照基准 | 条件 | 样本数 | 视觉命中 R1 | 视觉命中 R2 | 视觉同时命中双人 | 视觉命中双人共识子集 | 融合命中双人共识子集 | 视觉命中数据集 | 融合命中数据集 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **第一阶段：静态五帧（排除 `B13` 占位）** | BGR 基线 | `17` | `7 / 17` | `7 / 17` | `6 / 17` | `6 / 12` (`50.0%`) | `5 / 12` (`41.7%`) | `6 / 17` | `8 / 17` |
| **第一阶段：静态五帧（排除 `B13` 占位）** | **RGB 修复后** | `17` | **`8 / 17`** | **`8 / 17`** | **`7 / 17`** | **`7 / 12` (`58.3%`)** | `5 / 12` (`41.7%`) | **`7 / 17`** | **`9 / 17`** |
| **第二阶段：静音视频（主诊断，全 18 条）** | BGR 基线 | `18` | `4 / 18` | `4 / 18` | `3 / 18` | `3 / 13` (`23.1%`) | `7 / 13` (`53.8%`) | `6 / 18` | `9 / 18` |
| **第二阶段：静音视频（主诊断，全 18 条）** | **RGB 修复后** | `18` | **`6 / 18`** | **`6 / 18`** | **`5 / 18`** | **`5 / 13` (`38.5%`)** | **`8 / 13` (`61.5%`)** | **`8 / 18`** | **`10 / 18`** |

---

## 6. 三个核心问题的明确回答

### 问题 1：颜色通道错误是否已修复，正常运行入口是否用上了修复？
**是，已彻底修复并经正常运行入口验证生效。**
- 在 `VisualEmotionDetector._preprocess_face()` 内完成唯一一次 `BGR → RGB` 转换，新增 3 条红蓝通道回归单测确认 `analyze_image(ndarray)` 与 `analyze_image(file_path)` 均向 YuNet 传 BGR、向 HSEmotion ONNX 传 RGB（全量 73/73 单测通过）；
- 18 条真实视频经正式生产入口 `VisualEmotionDetector.analyze_image()` 实跑结果与 Task 4 离线 `rgb_tight` 基准 18/18 精确吻合（误差 `≤ 5e-4`）。

### 问题 2：单改颜色对视觉、融合和两种策略分别产生了什么影响？还有哪些代表性问题？
- **影响面小且高度局部**：
  - **视觉**：`3 / 18` 类别改变（2 正向：`rank_04`、`rank_15`；1 仍错：`rank_13`），与数据集对齐 `6/18 → 8/18`，与第二阶段人工双盲共识对齐 `3/13 → 5/13`；
  - **融合**：仅 `1 / 18`（`rank_11`：`neutral → sadness`）主导类变化；平均熵 `0.7459 → 0.7518`、平均 Margin `0.2204 → 0.2209`、平均跨模态冲突 `0.4636 → 0.4584` 几乎未变；清晰门槛通过率仍为 `1 / 18`（Task 2 排除 16 条仍 `0 / 16`）；
  - **两种策略**：仅 `2 / 18` 发生策略变化（`rank_11` 仅 `EO` 动作变，`rank_14` 仅 `Ours` 从 `TENTATIVE` 升为 `CONFIRM`）；其余 `16 / 18` 两种策略完全未动。
- **仍存在的代表性问题**：
  1. `angry` 子集视觉仅 `1 / 8`，仍有 `4 / 8`（`rank_02, 08, 09, 12`）双盲一致 `anger` 被模型判成 `surprise / fear / sadness`；
  2. `task1_pilot`（两阶段 4/4 `neutral`）与 `rank_10`（两阶段 4/4 `surprise`）仍被高置信判成 `sadness (0.7955)` 与 `disgust (0.4205)`；
  3. 视觉权重过高（`~43%`）仍在 `task1_pilot` 上把融合主导拉停在 `sadness`；`rank_15` 音画一致后仍因 `H = 0.7537 ≥ 0.72` 无法走出 `CONFIRM`。

### 问题 3：基于这些结果，是否建议冻结当前感知基线并进入 Task 3？
**暂不建议直接冻结当前感知基线并启动 Task 3 小规模批量实验。**（保留本次 P0 代码修复作为干净前提，但在进入 Task 3 前应先处理以下具体阻塞）：

1. **阻塞 1 — 视觉模型对真实音画一致样本持续制造“伪跨模态冲突”**（证据：`rank_02, 08, 09, 10, task1_pilot` 共 5 条样本在音频与双盲人工静音视频上完全一致，却全部被 RGB 视觉模型错判拉高冲突至 `0.46–0.56`，并迫使 `Ours` 对其中 4 条输出 `CONFIRM / Question`、1 条输出 `TENTATIVE`）。若直接进入 Task 3，策略对比将严重被“视觉模型系统性伪冲突”主导，而非真实用户情感歧义。
2. **阻塞 2 — 16 条排除样本清晰率仍为 `0 / 16`，`Ours` 在全 18 条上 `15 / 18` 落入 `CONFIRM`**（证据：平均冲突 `0.4584`、平均熵 `0.7518`，单修 RGB 甚至让 `Ours` 的 `CONFIRM` 从 14 条增至 15 条），说明仅靠 P0 无法改善感知基线的可用区间。
3. **阻塞 3 — 视觉质量权重失衡直接拉偏融合主导**（证据：`task1_pilot` 在 RGB 修复后视觉权重仍高达 `0.4833`，继续压过音频+文本的 `neutral` 而使融合停在错误的 `sadness (0.4029)`，直接误导 `EmotionOnly` 并把 `Ours` 锁在 `CONFIRM`）。

---

## 7. 待决事项（留待本轮复核后立项）
- **P1-A（视觉质量权重校准）**：解耦 YuNet 人脸检测置信度与表情识别质量，避免静态视觉在融合中以 ~43% 权重系统性压制音频/文本；
- **P1-B（视觉表情模型替换 / 域校准 / 时序特征评估）**：针对中文对话 `anger → sadness/fear` 与静态 `neutral → sadness` 基线偏移评估替代视觉模型或校准方案；
- **Task 3 启动门禁**：待复核本 P0 报告并确定是否先推进 P1 后，再冻结感知基线进入 Task 3。
