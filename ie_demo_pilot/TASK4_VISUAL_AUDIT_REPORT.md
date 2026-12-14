# Task 4：视觉感知链路独立只读诊断报告（18 条真实样本）

## 1. 执行边界与核心结论

- **严格只读边界**：未修改任何生产代码（`affective/*`）、未修改融合权重、未修改策略阈值（`config/policy_thresholds.json`）、未替换 HSEmotion、未改动任何既有日志与原始视频。全部诊断由独立脚本 `ie_demo_pilot/diagnose_task2_visual.py` 完成（Commit SHA: `35e0c865d415bd728295e21f6322b6ff35c3e375`）。
- **样本范围（18 条）**：Task 2 被排除样本 Rank 1–16（16 条）+ Task 2 清晰对照 Rank 17（`G00007_02_11_002`）+ Task 1 真实对照（`G00001_02_01_002`）。
- **基线精确复现校验**：`bgr_tight` 条件与原始 `task2_screening_log.jsonl`（Rank 1–17）及 `emotiontalk_G00001_02_01_002_log.json`（Task 1）达到 **18/18 精确一致**（`baseline_reproduction_all_exact = true`，绝对误差 `≤ 2e-4`）。

### 五项核心实证结论（直白版）

1. **彻底排除“动态说话人切换 / YuNet 选错脸”假设**：18 条样本共 90 帧全部为单人固定机位竖屏视频（`1080×1920`），**90/90 帧全部稳定锁住同一说话人**。4 条样本中出现的 `num_faces_detected = 2`（Rank 1 F5、Rank 2 F1–F5、Rank 6 F2、Rank 15 F1/F3）经拼图核验均为吸音棉墙面或衣物图案的微小假阳性框（置信度 `0.60–0.77`），已被最大面积规则 **100% 过滤**。
2. **阶段 1（BGR → RGB）仅带来轻微局部改善，未能解决核心偏差**：
   - 虽然 `visual_detector.py:78-84` 确实存在漏做 `BGR → RGB` 转换的代码 BUG，但在锁定 YuNet 检测框、仅将裁出的人脸图转为 RGB 后，**90 帧中有 82 帧（91.1%）Top-1 类别完全未变**，仅 8 帧发生翻转。
   - 样本级与人工标签对齐数仅从 **`6/18` → `8/18`**（修复了 Rank 4 `angry`：`disgust → anger` 与 Rank 15 `neutral`：`sadness → neutral`）。
   - **8 条 `angry` 样本仍为 `1/8`（7/8 未判成 `anger`）**；16 条被排除样本中仍为 **`0/16` 通过清晰门槛**，音画一致率仅 `0/16 → 1/16`，平均跨模态冲突仅从 `0.4820` 微降至 `0.4750`（`-0.0070`），平均预测熵几乎不变（`0.7705 → 0.7722`）。
   - **关键意义**：`BGR → RGB` 是必须修的工程卫生 BUG，但**它不是 16/17 高不确定性与 `angry` 大面积偏成 `sadness/fear` 的主因**。
3. **阶段 2（RGB 下单独测 Padding：0% vs +15% vs +20%）明确否决外扩裁剪**：
   - 外扩裁剪引入背景吸音棉与头发噪点，**反而持续降低准确率**：全 18 条对齐数从 `8/18`（tight）→ `7/18`（+15%，丢掉 Rank 3 `happy → disgust`）→ `6/18`（+20%，再丢掉 Rank 4 `anger → disgust`）；`disgust` 误判从 `1` 条增至 `4` 条。
   - 清晰对照 Rank 17（`G00007_02_11_002`）在 `+20%` 时 `joy` 从 `0.72` 跌至 `0.64`，导致融合熵升至 `0.5444 ≥ 0.50` 而**跌破清晰门槛**。结论：YuNet 紧裁剪（`0%`）已覆盖眉眼口鼻，**不应加 Padding**。
4. **真正的主因指向“静帧 FER 模型域偏移 + 说话动态表情与整段标注粒度差异”**（待两名独立盲审员最终确认）：
   - 核验 18 张 5 帧拼图可见：中文对话中的“委屈/抱怨式生气”（Rank 1/9/12/13，内眉上扬皱眉 + 张嘴说话）被静帧 HSEmotion 高置信判成 `sadness/fear`；说话发圆唇音（Rank 2/16，张口瞪眼）被判成 `surprise`；Task 1（`G00001_02_01_002`）自然垂眼静态脸在 BGR/RGB 下均 5/5 帧判成 `sadness`（`0.82 → 0.80`），属典型静帧身份基线偏移。
5. **不确定性三项指标暴露结构性失真**：
   - **视觉权重过高**：视觉拿走全 18 条平均 **43.3%**（`37.0%–48.7%`）融合权重；但等权（`1/3`）反事实表明，`cross_modal_disagreement` 数学上**不依赖权重（变化 `0.0000`）**，而权重偏移直接把 Task 1 的融合主导从 `neutral (0.500)` 强拉成了 `sadness (0.415)` 并把 Margin 压扁到 `0.024`。
   - **`ensemble_variance` 实际为结构性死指标（恒为 `0.0`）**：`record_to_evidence` 从未向 `prediction_samples` 写入逐帧分布；实际按相同公式测算的 5 帧内方差在 Rank 6/7/8/10/14 达 `0.046–0.098`（单条内跨 3–4 种情绪跳变），当前系统完全不可见。
   - **`temporal_instability` 仅为跨轮次指标（单句离线恒为 `0.0`）**：单句评测传入 `previous_distribution=None`；而实际测算的 5 帧相邻帧总变差（TV）在 16 条排除样本上均值高达 **`0.302–0.316`**（Rank 6/8/14 达 `0.45–0.50`），远高于清晰对照 Rank 17（`0.112–0.162`）。

---

## 2. 阶段 1 与阶段 2 子集汇总对比（变量严格分离）

> **实验隔离设计**：YuNet 固定在原始 OpenCV BGR 帧上执行一次检测。阶段 1 在**完全相同的紧裁剪框（0% padding）**上仅比较 `bgr_tight` vs `rgb_tight`；阶段 2 仅在 **RGB** 上单独比较 `0%` vs `+15%` vs `+20%`。

| 样本子集 | 条件 | 视觉命中人工 | 融合命中人工 | 音画一致 | 通过清晰门槛 | 平均熵 | 平均 Margin | 平均冲突 | 视觉主导分布 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **全部 18 条** | `bgr_tight`（现行基线） | `6/18` | `9/18` | `1/18` | `1/18` | `0.7459` | `0.2204` | `0.4636` | `sad:8, joy:5, dis:2, sur:2, fea:1` |
| **全部 18 条** | **`rgb_tight`（仅修 RGB）** | **`8/18`** | **`10/18`** | **`2/18`** | **`1/18`** | `0.7517` | `0.2209` | `0.4584` | `sad:6, joy:5, fea:2, sur:2, ang:1, dis:1, neu:1` |
| **全部 18 条** | `rgb_pad15`（RGB +15%） | `7/18` | `10/18` | `3/18` | `1/18` | `0.7595` | `0.2370` | `0.4383` | `sad:6, joy:4, dis:3, sur:2, ang:1, fea:1, neu:1` |
| **全部 18 条** | `rgb_pad20`（RGB +20%） | `6/18` | `10/18` | `3/18` | `0/18` | `0.7696` | `0.2468` | `0.4327` | `sad:5, joy:4, dis:4, fea:2, sur:2, neu:1` |
| **Task 2 排除 16 条** | `bgr_tight` | `5/16` | `8/16` | `0/16` | `0/16` | `0.7705` | `0.2011` | `0.4820` | `sad:7, joy:4, dis:2, sur:2, fea:1` |
| **Task 2 排除 16 条** | **`rgb_tight`** | **`7/16`** | **`9/16`** | **`1/16`** | **`0/16`** | `0.7722` | `0.2088` | `0.4750` | `sad:5, joy:4, fea:2, sur:2, ang:1, dis:1, neu:1` |
| **Task 2 `angry`（8 条）** | `bgr_tight` → **`rgb_tight`** | `0/8` → **`1/8`** | `5/8` → `5/8` | `0/8` → `0/8` | `0/8` → `0/8` | `0.7713` → `0.7719` | `0.2184` → `0.2224` | `0.5267` → `0.5179` | RGB: `sad:4, fea:2, ang:1, sur:1` |
| **Task 2 `angry`（8 条）** | `rgb_pad15` → `rgb_pad20` | `1/8` → `0/8` | `5/8` → `5/8` | `0/8` → `0/8` | `0/8` → `0/8` | `0.7774` → `0.7825` | `0.2394` → `0.2511` | `0.4955` → `0.4883` | Pad20 丢失 Rank 4 `anger` |
| **Task 2 `happy`（5 条）** | `bgr_tight` → **`rgb_tight`** | `5/5` → `5/5` | `2/5` → `2/5` | `1/5` → `1/5` | `1/5` → `1/5` | `0.6863` → `0.7150` | `0.2870` → `0.2795` | `0.3617` → `0.3674` | 5/5 保持 `joy` |
| **Task 2 `neutral`（2 条）** | `bgr_tight` → **`rgb_tight`** | `0/2` → **`1/2`** | `1/2` → `1/2` | `0/2` → **`1/2`** | `0/2` → `0/2` | `0.7790` → `0.7713` | `0.2035` → `0.2268` | `0.4791` → `0.4584` | Rank 15 修复为 `neutral` |

---

## 3. 全部 18 条样本逐条诊断总表（人脸追踪 + 四组对照）

| 组别/序号 | Sample ID | 盲审号 | 人工标签 | 音频主导 | 检出人脸数 | 最小相邻 IoU | `bgr_tight` | `rgb_tight` | `rgb_pad15` | `rgb_pad20` | RGB 5 帧逐帧主导 |
| --- | --- | --- | --- | --- | :---: | ---: | --- | --- | --- | --- | --- |
| Rank 01 | `G00004_65_05_009` | `B03` | angry (5/5) | anger (1.00) | 1–2* | 0.8756 | sadness (0.78) | sadness (0.81) | sadness (0.74) | sadness (0.72) | `sad, sad, sad, sad, sad` |
| Rank 02 | `G00008_44_11_021` | `B12` | angry (5/5) | anger (0.95) | 2–2* | 0.6202 | surprise (0.34) | surprise (0.50) | surprise (0.36) | surprise (0.33) | `sur, sur, sur, dis, sur` |
| Rank 03 | `G00007_35_11_029` | `B02` | happy (5/5) | disgust (0.75) | 1–1 | 0.7963 | joy (0.46) | joy (0.34) | disgust (0.52) | disgust (0.51) | `dis, joy, sur, sur, dis` |
| Rank 04 | `G00003_19_13_027` | `B04` | angry (5/5) | neutral (1.00) | 1–1 | 0.8317 | disgust (0.27) | **anger (0.34)** | **anger (0.36)** | disgust (0.41) | `fea, ang, ang, dis, ang` |
| Rank 05 | `G00005_08_10_016` | `B16` | happy (5/5) | anger (0.42) | 1–1 | 0.7973 | joy (0.84) | joy (0.82) | joy (0.69) | joy (0.67) | `joy, joy, joy, joy, joy` |
| Rank 06 | `G00006_35_07_031` | `B18` | angry (5/5) | anger (0.96) | 1–2* | 0.4939 | sadness (0.34) | sadness (0.30) | disgust (0.26) | disgust (0.29) | `sad, dis, neu, dis, fea` |
| Rank 07 | `G00004_08_05_003` | `B11` | happy (5/5) | neutral (1.00) | 1–1 | 0.9007 | joy (0.67) | joy (0.64) | joy (0.70) | joy (0.63) | `joy, joy, dis, joy, joy` |
| Rank 08 | `G00009_45_14_024` | `B14` | angry (5/5) | anger (1.00) | 1–1 | 0.5777 | fear (0.35) | fear (0.31) | fear (0.34) | fear (0.35) | `sur, fea, sur, sad, fea` |
| Rank 09 | `G00009_50_14_017` | `B17` | angry (5/5) | anger (1.00) | 1–1 | 0.5701 | sadness (0.68) | sadness (0.64) | sadness (0.52) | sadness (0.50) | `sad, sad, sad, sad, sad` |
| Rank 10 | `G00006_26_07_027` | `B09` | surprised (5/5) | surprise (0.99) | 1–1 | 0.7231 | disgust (0.42) | disgust (0.42) | disgust (0.47) | disgust (0.48) | `dis, sur, dis, dis, fea` |
| Rank 11 | `G00005_46_06_004` | `B15` | sad (5/5) | neutral (0.57) | 1–1 | 0.9227 | sadness (0.61) | sadness (0.71) | sadness (0.45) | sadness (0.39) | `sad, sad, sad, sad, sad` |
| Rank 12 | `G00001_31_01_010` | `B07` | angry (5/5) | surprise (0.87) | 1–1 | 0.5377 | sadness (0.56) | sadness (0.50) | sadness (0.49) | sadness (0.42) | `sad, sad, sad, sad, fea` |
| Rank 13 | `G00008_55_07_015` | `B01` | angry (5/5) | surprise (1.00) | 1–1 | 0.7760 | sadness (0.54) | fear (0.47) | sadness (0.45) | fear (0.43) | `fea, fea, sad, sad, fea` |
| Rank 14 | `G00005_08_06_046` | `B06` | happy (5/5) | neutral (1.00) | 1–1 | 0.4175 | joy (0.56) | joy (0.49) | joy (0.54) | joy (0.48) | `joy, dis, joy, joy, sur` |
| Rank 15 | `G00007_38_14_029` | `B13` | neutral (5/5) | neutral (1.00) | 1–2* | 0.6608 | sadness (0.35) | **neutral (0.27)** | **neutral (0.29)** | **neutral (0.29)** | `sad, sad, neu, sur, sur` |
| Rank 16 | `G00009_19_12_024` | `B05` | neutral (5/5) | anger (1.00) | 1–1 | 0.7026 | surprise (0.60) | surprise (0.69) | surprise (0.62) | surprise (0.58) | `sur, sur, sur, sur, sur` |
| **Rank 17（清晰对照）** | `G00007_02_11_002` | `B08` | happy (5/5) | joy (1.00) | 1–1 | 0.4789 | **joy (0.84)** [PASS] | **joy (0.72)** [PASS] | **joy (0.71)** [PASS] | joy (0.64) [FAIL: 熵 0.544] | `joy, joy, joy, joy, joy` |
| **Task 1（首条对照）** | `G00001_02_01_002` | `B10` | neutral (3/5) | neutral (0.90) | 1–1 | 0.9309 | sadness (0.82) | sadness (0.80) | sadness (0.73) | sadness (0.63) | `sad, sad, sad, sad, sad` |

*\* 注：Rank 1/2/6/15 中检出的第 2 个框经拼图目检全部为背景吸音棉或衣物边缘的微小假阳性框，均未被选中。*

---

## 4. 不确定性专项审查（质量权重、`ensemble_variance`、`temporal_instability`）

### 4.1 视觉质量权重（质量尺度不统一的实际影响）
- **现行实际权重分布（18 条）**：
  - 视觉 `w_vis`：`0.370 – 0.487`（均值 **`0.433`**）—— 来源是 YuNet 检测框置信度（`0.910–0.950`），代表“是不是人脸”，不代表表情识别可靠性。
  - 音频 `w_aud`：`0.252 – 0.413`（均值 `0.326`）—— 来源是 `min(1.0, max(0.5, rms*10))`，代表音量大小而非声学清晰度。
  - 文本 `w_txt`：`0.205 – 0.281`（均值 `0.240`）—— 来源是固定 `0.50` / `0.55`。
- **等权反事实诊断（`1/3, 1/3, 1/3`，只读测算，未修改生产权重）**：
  - `cross_modal_disagreement`：**绝对差为 `0.000000`**（因 `affective/uncertainty.py:35-45` 的 `generalized_js_disagreement` 对各模态做无权重平均）。也就是说，**单纯调低视觉权重不会降低跨模态冲突指标**。
  - `predictive_entropy`：全 18 条均值几乎持平（BGR `0.7459 → 0.7486`，RGB `0.7517 → 0.7531`）。
  - `top_two_margin` 与融合主导类：**影响显著**。全 18 条平均 Margin 从 `0.2204 → 0.2585`（`+0.0381`）；在 **Task 1（`G00001_02_01_002`）** 上，现行视觉权重 `0.483` 硬把融合主导从音频+文本共同指向的 `neutral` 拉偏成 `sadness (0.415)` 且 Margin 压扁到 `0.024`，而等权下融合主导立刻回到 `neutral (0.500)`、Margin 升至 `0.202`（匹配人工 3/5 多数票）。

### 4.2 `ensemble_variance` 的实际含义与盲区
- **生产代码现实**：在 `affective/uncertainty.py:48-61` 中，`ensemble_variance()` 读取 `ModalityEvidence.prediction_samples`；但 `affective/perception/stream_coordinator.py:113-123`（`aggregate_visual_records`）把 5 帧合并后丢弃了逐帧分布，`affective/perception/adapter.py:143-150`（`record_to_evidence`）从未填充 `prediction_samples`，因此**全部 18 条真实样本的生产 `ensemble_variance` 均为 `0.0000`**。
- **按相同公式测算的 5 帧内诊断方差**：
  - 帧间一致的清晰样本（Rank 17 `5/5 joy`、Rank 11 `5/5 sad`、Task 1 `5/5 sad`）帧内方差仅 `0.003–0.013`；
  - 帧间剧烈跳变的说话样本（Rank 6 跨 4 类、Rank 8 跨 3 类、Rank 7/10/14 跨 2–3 类）帧内方差达 **`0.046–0.098`**（约为稳定样本的 5–10 倍）。即使如此，由于 7 类平均稀释，该公式数值上限仍远低于当前草稿阈值 `0.35`。

### 4.3 `temporal_instability` 的实际含义与盲区
- **生产代码现实**：`affective/uncertainty.py:77-81` 计算的是**相邻对话轮次之间**的融合分布总变差 `TV(prev_turn, curr_turn)`。在离线单句评测（`previous_distribution=None`）下，全部 18 条样本均为 **`0.0000`**——它**本就不是**单句内部表情抖动指标。
- **按相同 TV 公式测算的单句相邻帧抖动（`mean TV(f_i, f_{i+1})`）**：
  - 16 条被排除样本的相邻帧平均 TV 高达 **`0.3164`（BGR）/ `0.3023`（RGB）**，Rank 6（`0.499`）、Rank 14（`0.463`）、Rank 8（`0.447`）、Rank 10（`0.432`）每间隔 ~1 秒就有近一半概率质量发生翻转；而清晰对照 Rank 17 仅 `0.112`（BGR）/ `0.162`（RGB）。

---

## 5. 交付产物与人工盲审包说明

全部产物隔离在 `ie_demo_pilot/outputs/visual_audit/` 下，未污染既有 Task 1/2 文件：

| 产物路径 | 用途 | 核验状态 |
| --- | --- | --- |
| `ie_demo_pilot/diagnose_task2_visual.py` | 独立只读诊断脚本 | 已验证、无生产修改 |
| `ie_demo_pilot/outputs/visual_audit/task4_visual_per_frame_audit.jsonl` | 18 条逐帧完整检测框、IoU、4 组对照与不确定性审计日志 | 18/18 精确复现 |
| `ie_demo_pilot/outputs/visual_audit/task4_visual_audit_summary.json` | 子集统计与控制样本对比汇总 | 已生成 |
| `ie_demo_pilot/outputs/visual_audit/contact_sheets_annotated/` | 18 张工程标注版 5 帧拼图（绿主框、黄误检框、BGR vs RGB 逐帧预测） | 18/18 已生成 |
| `ie_demo_pilot/outputs/visual_audit/blind_review_kit/contact_sheets_blind/` | 18 张匿名盲审 5 帧拼图（`B01.jpg`–`B18.jpg`，无任何情绪/模型标签） | 18/18 已生成 |
| `ie_demo_pilot/outputs/visual_audit/blind_review_kit/muted_videos_blind/` | 18 条**零音轨静音原分辨率 MP4**（`B01.mp4`–`B18.mp4`，`avc1` H.264，共 `209.65 MB`） | 18/18 已验证无音轨 |
| `ie_demo_pilot/outputs/visual_audit/blind_review_kit/reviewer_1_blind_sheet.csv` & `reviewer_2_blind_sheet.csv` | 两名独立审核者空白记录表（明确允许 `无法判断`，分开记录静态 5 帧与静音视频判断） | 已生成（UTF-8-BOM） |
| `ie_demo_pilot/outputs/visual_audit/blind_review_kit/README_FOR_REVIEWERS.md` | 盲审操作指南 | 已生成 |
| `ie_demo_pilot/outputs/visual_audit/blind_id_key_DO_NOT_OPEN_BEFORE_REVIEW.json` | 盲审号 `B01–B18` 解密对照表（放在盲审包目录外，待两位审核者完成后拆封） | 已生成 |

---

## 6. 给下一阶段决策的客观建议

1. **不要误以为“修完 BGR→RGB 就万事大吉”**：本次控制实验已经给出了非常硬的反证——修 RGB 只是修掉了 1 个确定的工程 BUG（让对齐率从 `6/18 → 8/18`、消除了 `anger=0` 与 `neutral=0` 的零输出），但 **7/8 `angry` 依然未命中、平均冲突几乎没动（`0.482 → 0.475`）**。
2. **先完成两名独立审核者的视觉盲审，再决定是否换视觉模型或调整融合方式**：
   - 如果两名盲审员看静音视频/拼图后，对 Rank 1/2/6/8/9/12/13 也大量给出 `sadness` 或 `无法判断`，说明中文自然对话中单靠面部确实难以区分“委屈式生气”与“悲伤”——这其实是**真实跨模态歧义 + 整段标注与单模态视觉的粒度差异**，反而为“为什么需要多模态不确定性感知与确认/试探策略”提供了更扎实的实证依据。
   - 如果盲审员能清晰看出 Rank 1/6/8/9/12/13 脸上就是明显生气，而 RGB 下的 HSEmotion 仍全判成悲伤/恐惧，则坐实了**静帧西方域 HSEmotion 的系统性模型偏差**，下一步期刊实验就需要评估替换/微调视觉模型或引入校准后验，而非仅修 RGB。
3. **工程修缮优先级建议（待你批准后再新建修复版本，本轮未动）**：
   - **必修（低风险工程卫生）**：在 `visual_detector.py:_preprocess_face` 修复 `BGR → RGB` 转换并修正注释（不加 Padding，保持 `0%` 紧框），同时补齐单测并复核此前实时实验记录；
   - **重点审视（研究级设计）**：视觉 `signal_quality` 尺度校准（不能直接用 YuNet `0.93` 检出率压过音频 `0.50`）、以及是否把 5 帧帧内抖动/方差真正接入不确定性模块。
