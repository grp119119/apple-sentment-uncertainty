# Task 5：HSEmotion 与 MAE-DFER 53 条样本离线对比报告

> **任务定位与停点**：本轮属于正式 Task 3 之前的感知与决策联动离线验证。所有脚本、锁定样本清单、冻结配置快照、逐条 JSONL 结果和本报告均独立保存在 `ie_demo_pilot/task5_visual_model_comparison/` 下；生产代码（`affective/*`、`config/*`、`models/*`）与历史实验输出零改动。本轮停在提交对比结论供复核，暂不替换生产模型，也不启动 Task 3。

---

## 1. 实验锁定配置、校验值与有效分母

### 1.1 三组固定输入与控制条件

| 组别 | 视觉模型与权重 | 帧输入与人脸裁剪 | 预处理与聚合方式 | 漏检与失败规则 |
| --- | --- | --- | --- | --- |
| **A** | P0 修复后 HSEmotion（`enet_b0_8_best_afew.onnx`） | 现役均匀 **5 帧** + YuNet 紧框裁剪（`score>=0.6, nms=0.3`，最大人脸，`0%` 扩边） | `BGR→RGB` → `224×224` → ImageNet 归一化；逐帧推理 + `aggregate_visual_records` 置信加权平均 | 跳过漏检帧；0/5 检出则 `available=False` |
| **B** | P0 修复后 HSEmotion（`enet_b0_8_best_afew.onnx`） | 均匀 **16 帧** + **与 C 组完全相同的 16 帧索引与 YuNet 裁剪图** | 沿用 A 组逐帧推理与 `aggregate_visual_records` 分布聚合 | 跳过漏检帧；0/16 检出则 `available=False` |
| **C** | **MAE-DFER**（官方 DFEW Fold 1，`vit_base_dim512_no_depth_patch16_160`，depth=16，**MPS `fp32`**） | **与 B 组完全相同的 16 帧与 YuNet 裁剪图**（53/53 裁剪图字节 `SHA-256` 加密校验一致） | `BGR→RGB` → `160×160` 双线性 → `/255` → ImageNet 归一化 → `(1,3,16,160,160)`；单次时空前向 + 7 类 Softmax；`signal_quality` 与 B 组按相同公式聚合（53/53 精确一致） | 1–15 帧漏检按最近有效人脸帧补全并记录索引；0/16 检出或运行异常/非有限输出降级 `available=False` 并计入组有效分母 |

- **共享多模态与策略控制**：每条样本仅运行一次 `AudioEmotionDetector`（SenseVoiceSmall ASR + `emotion2vec_plus_base` + 中文文本规则情绪），A/B/C 三组共享完全相同的 `audio_rec`、`text_rec`、融合函数 `safe_fuse_records`、阈值文件 `config/policy_thresholds.json`（`0.3-pilot-draft`）与受控上下文（`locked_history_sha256 = 849efc86d8c45296...`）。每个视觉组内，`Ours` 与 `EmotionOnly` 接收同一份深拷贝融合快照（53×3 = 159 次配对全部通过 `ab_input_identical = true`、`input_mutated = false`）。
- **类别映射（源码核实，无暗箱）**：
  - HSEmotion 8 类 → Ekman 7 类：`HSEMOTION_8_MAP`（`Contempt` 归入 `disgust`）；
  - MAE-DFER 官方 7 类顺序：`0 Happy→joy`、`1 Sad→sadness`、`2 Neutral→neutral`、`3 Angry→anger`、`4 Surprise→surprise`、`5 Disgust→disgust`、`6 Fear→fear`。

### 1.2 冻结校验值、运行环境与有效分母

- **运行环境**：`macOS arm64`（Apple M5, 16 GB）、`Python 3.12.13`、`PyTorch 2.15.0`（`mps_available=True`）、`onnxruntime 1.24.4`、`OpenCV 4.13.0`、`git commit = 35e0c865d415bd728295e21f6322b6ff35c3e375`。
- **关键文件 SHA-256（开跑前锁定并校验通过）**：
  - 53 条样本清单 `task5_manifest_53.json`：`5209dad063ec02c8...`
  - YuNet 权重 `face_detection_yunet_2023mar.onnx`：`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
  - HSEmotion 权重 `enet_b0_8_best_afew.onnx`：`7aa2ea31c1311f4f8aa9d3fdb085d418dd4e7a48c4b9ed41df8c044f91d0213f`
  - MAE-DFER 权重 `dfew_fold1.pth`（`strict=True` 加载 519 张量，84.88M 参数）：`e68058c5d479db556bc7932a3f07b31e1858405ea3012ae048a7c93c2538a6dd`
  - 策略阈值 `config/policy_thresholds.json`：`82b197f9688f8c74fa834d1da39f59eaed8a9ab9ed81662c29c11f5b6954cfb2`
- **实际有效分母与完整性核验**：
  - **旧诊断集（18 条）**：Group A `18/18`、Group B `18/18`、Group C `18/18`、音频/文本 `18/18`；0 条模型错误、0 条人脸漏检（全部 5/5 与 16/16 满检出）。Group A 与 P0 RGB 基线 **18/18 完全一致**（最大概率差 `0.0`）。
  - **新分层样本（35 条）**：Group A `35/35`、Group B `35/35`、Group C `35/35`、音频/文本 `35/35`；0 条模型错误、0 条人脸漏检（全部 5/5 与 16/16 满检出，未触发漏检补帧）。
  - **管线回归测试**：新增 `test_task5_pipeline.py` `5/5` PASS；既有生产单测 `tests/` `73/73` PASS。

### 1.3 两套视觉模型的置信度与分布形态差异（先声明再看指标）

两套模型输出的视觉概率在置信含义和尖锐度上存在显著结构性差异：

| 批次 | 指标 | Group A (HSE 5f) | Group B (HSE 16f) | Group C (MAE-DFER 16f) |
| --- | --- | ---: | ---: | ---: |
| 旧诊断集 (`n=18`) | 视觉平均最大概率 (`mean_top1_prob`) | `0.5420` | `0.5340` | **`0.7277`** |
| 旧诊断集 (`n=18`) | 视觉平均 Top1-Top2 Margin | `0.3338` | `0.3206` | **`0.6135`** |
| 旧诊断集 (`n=18`) | 视觉平均归一化熵 (`visual_norm_entropy`) | `0.6336` | `0.6490` | **`0.4788`** |
| 新分层集 (`n=35`) | 视觉平均最大概率 (`mean_top1_prob`) | `0.4680` | `0.4702` | **`0.6410`** |
| 新分层集 (`n=35`) | 视觉平均归一化熵 (`visual_norm_entropy`) | `0.7134` | `0.7111` | **`0.5779`** |

- **关键含义**：HSEmotion 多帧加权平均后分布较平缓，容易拉高融合熵；MAE-DFER 是整段 16 帧单次分类 Softmax，分布明显更尖锐（`top1` 高出 `0.17–0.19`，熵低 `0.13–0.17`）。在融合权重不变时，MAE-DFER **判对时能大幅降低融合熵与冲突，但一旦高置信判错（尤其与音频同错时）也会把融合熵压低、推高 Brier 误差并压过谨慎门槛**。

---

## 2. 批次一：18 条旧诊断样本结果（回看已知问题）

### 2.1 汇总对照（分阶段严格报告，标注输入差异）

| 对照基准 | 组别 | 有效分母 | 视觉命中 R1 | 视觉命中 R2 | 视觉命中双人共识 | 视觉共识 Brier | 融合命中双人共识 | 视觉命中数据集 | 融合命中数据集 | 音画一致 | 清晰门槛通过 | Ours (`DIR/TEN/CON`) | 融合均值 `H / M / C` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **第一阶段：静态五帧（排除 `B13`）** | A (5f) | `17` | `8/17` | `8/17` | `7/12 (58.3%)` | `0.6266` | `5/12 (41.7%)` | — | — | — | — | — | — |
| **第一阶段：静态五帧（排除 `B13`）*** | B (16f) | `17` | `8/17` | `8/17` | `7/12 (58.3%)` | `0.6203` | `6/12 (50.0%)` | — | — | — | — | — | — |
| **第一阶段：静态五帧（排除 `B13`）*** | C (16f) | `17` | `7/17` | `6/17` | `6/12 (50.0%)` | `0.7756` | `8/12 (66.7%)` | — | — | — | — | — | — |
| **第二阶段：静音视频（主诊断，全 18）** | **A (5f)** | `18` | `6/18` | `6/18` | `5/13 (38.5%)` | `0.9126` | `8/13 (61.5%)` | `8/18` | `10/18` | `2/18` | `1/18` | `1 / 2 / 15` | `0.75 / 0.22 / 0.46` |
| **第二阶段：静音视频（主诊断，全 18）** | **B (16f)** | `18` | `6/18` | `6/18` | `5/13 (38.5%)` | `0.8758` | `8/13 (61.5%)` | `8/18` | `10/18` | `2/18` | `1/18` | `1 / 2 / 15` | `0.75 / 0.22 / 0.45` |
| **第二阶段：静音视频（主诊断，全 18）** | **C (16f)** | `18` | **`11/18`** | **`8/18`** | **`7/13 (53.8%)`** | **`0.5723`** | **`10/13 (76.9%)`** | **`12/18`** | **`13/18`** | **`9/18`** | **`5/18`** | **`5 / 5 / 8`** | **`0.60 / 0.40 / 0.32`** |

> **`*` 输入差异提示**：第一阶段人工盲审仅观察 5 张静态拼图，而 B/C 组输入为 16 帧（C 组建模时序变化）。因此第一阶段与 C 组并非同画面口径；第二阶段静音视频才是检验动态视觉能力的主诊断基准。`EmotionOnly` 在 A/B/C 三组中模式均为 `18/18 DIRECT`。

### 2.2 18 条旧诊断样本逐条结果总表

> 动作缩写：`Restate`=Restatement or Paraphrasing，`Suggest`=Providing Suggestions，`Affirm`=Affirmation and Reassurance，`Reflect`=Reflection of Feelings，`Q`=Question；`S1` 中 `B13` 标 `*` 为 R2 占位，已在 S1 统计排除。

| 样本 | 盲审 | 数据集 | 人工 S1 (5f) | 人工 S2 (视频) | 音频 / 文本 | A 视觉→融合 (`Ours` / `EO`) | B 视觉→融合 (`Ours`) | C 视觉→融合 (`Ours` / `EO`) | C 融合 `H/M/C` |
| --- | :---: | --- | --- | --- | --- | --- | --- | --- | :---: |
| `rank_01` | `B03` | `anger` | `sad, dis` | `ang, dis` | `ang / ang` | `sad(0.81)→ang` (`TENT/Restate` / `Restate`) | `sad(0.84)→ang` (`TENT`) | **`ang(0.80)→ang`** (`DIRECT/Restate` / `Restate`) | `0.37/0.75/0.12` |
| `rank_02` | `B12` | `anger` | `neu, dis` | `ang, ang` | `ang / neu` | `sur(0.50)→ang` (`CONF/Q` / `Restate`) | `sur(0.48)→ang` (`CONF`) | **`ang(0.65)→ang`** (`TENT/Restate` / `Restate`) | `0.59/0.39/0.31` |
| `rank_03` | `B02` | `joy` | `sur, cj` | `cj, joy` | `dis / neu` | `joy(0.34)→dis` (`CONF/Q` / `Suggest`) | `joy(0.33)→dis` (`CONF`) | `joy(0.87)→joy` (`CONF/Q` / `Affirm`) | `0.73/0.14/0.50` |
| `rank_04` | `B04` | `anger` | `ang, ang` | `ang, ang` | `neu / ang` | `ang(0.34)→neu` (`CONF/Q` / `Suggest`) | `ang(0.40)→neu` (`CONF`) | `ang(0.81)→ang` (`CONF/Q` / `Restate`) | `0.57/0.18/0.37` |
| `rank_05` | `B16` | `joy` | `joy, joy` | `joy, neu` | `ang / neu` | `joy(0.82)→joy` (`CONF/Q` / `Affirm`) | `joy(0.77)→joy` (`CONF`) | `joy(0.88)→joy` (`CONF/Q` / `Affirm`) | `0.81/0.27/0.46` |
| `rank_06` | `B18` | `anger` | `ang, ang` | `ang, dis` | `ang / ang` | `sad(0.30)→ang` (`CONF/Q` / `Restate`) | `sad(0.34)→ang` (`CONF`) | **`ang(0.84)→ang`** (`DIRECT/Restate` / `Restate`) | `0.38/0.75/0.10` |
| `rank_07` | `B11` | `joy` | `joy, joy` | `joy, joy` | `neu / neu` | `joy(0.64)→neu` (`CONF/Q` / `Suggest`) | `joy(0.64)→neu` (`CONF`) | `joy(0.86)→joy` (`CONF/Q` / `Affirm`) | `0.64/0.02/0.49` |
| `rank_08` | `B14` | `anger` | `dis, dis` | `ang, ang` | `ang / ang` | `fea(0.31)→ang` (`CONF/Q` / `Restate`) | `sad(0.33)→ang` (`CONF`) | **`ang(0.83)→ang`** (`DIRECT/Restate` / `Restate`) | `0.42/0.70/0.12` |
| `rank_09` | `B17` | `anger` | `sad, sad` | `ang, ang` | `ang / ang` | `sad(0.64)→ang` (`TENT/Restate` / `Restate`) | `sad(0.55)→ang` (`TENT`) | **`ang(0.82)→ang`** (`DIRECT/Restate` / `Restate`) | `0.37/0.77/0.13` |
| `rank_10` | `B09` | `surprise` | `sur, sur` | `sur, sur` | `sur / neu` | `dis(0.42)→sur` (`CONF/Q` / `Q`) | `dis(0.38)→sur` (`CONF`) | **`ang(0.81)→sur`** (`CONF/Q` / `Q`) | `0.71/0.11/0.67` |
| `rank_11` | `B15` | `sadness` | `neu, sad` | `sad, sad` | `neu / neu` | `sad(0.71)→sad` (`CONF/Q` / `Reflect`) | `sad(0.68)→neu` (`CONF`) | **`neu(0.55)→neu`** (`TENT/Suggest` / `Suggest`) | `0.69/0.39/0.19` |
| `rank_12` | `B07` | `anger` | `dis, ang` | `ang, ang` | `sur / neu` | `sad(0.50)→sur` (`CONF/Q` / `Q`) | `sad(0.55)→sur` (`CONF`) | `sad(0.38)→sur` (`CONF/Q` / `Q`) | `0.84/0.22/0.50` |
| `rank_13` | `B01` | `anger` | `sur, sur` | `ang, sur` | `sur / neu` | `fea(0.47)→sur` (`CONF/Q` / `Q`) | `fea(0.48)→sur` (`CONF`) | `ang(0.39)→sur` (`CONF/Q` / `Q`) | `0.78/0.27/0.52` |
| `rank_14` | `B06` | `joy` | `joy, joy` | `neu, neu` | `neu / neu` | `joy(0.49)→neu` (`CONF/Q` / `Suggest`) | `joy(0.46)→neu` (`CONF`) | **`ang(0.77)→neu`** (`CONF/Q` / `Suggest`) | `0.67/0.10/0.46` |
| `rank_15` | `B13` | `neutral` | `neu, neu*` | `neu, neu` | `neu / neu` | `neu(0.27)→neu` (`CONF/Q` / `Suggest`) | `neu(0.27)→neu` (`CONF`) | **`ang(0.50)→neu`** (`TENT/Suggest` / `Suggest`) | `0.66/0.29/0.27` |
| `rank_16` | `B05` | `neutral` | `sur, sur` | `dis, dis` | `ang / neu` | `sur(0.69)→ang` (`CONF/Q` / `Restate`) | `sur(0.63)→ang` (`CONF`) | **`ang(0.83)→ang`** (`TENT/Restate` / `Restate`) | `0.53/0.55/0.40` |
| `rank_17` | `B08` | `joy` | `joy, joy` | `joy, joy` | `joy / joy` | `joy(0.72)→joy` (`DIRECT/Affirm` / `Affirm`) | `joy(0.72)→joy` (`DIRECT`) | `joy(0.87)→joy` (`DIRECT/Affirm` / `Affirm`) | `0.40/0.73/0.13` |
| `task1_pilot` | `B10` | `neutral` | `neu, neu` | `neu, neu` | `neu / neu` | `sad(0.80)→sad` (`CONF/Q` / `Reflect`) | `sad(0.75)→neu` (`CONF`) | **`neu(0.62)→neu`** (`TENT/Suggest` / `Suggest`) | `0.60/0.61/0.11` |

### 2.3 重点诊断子集拆解

1. **优先检查子集 A — 两位评审看同样 5 帧已一致判断、但现役 A 组判错的 5 条**（`n=17` 干净 S1 口径）：
   - **`rank_06 (B18)`**（S1 双 `anger`，音频 `anger`）：A/B 均误判 `sadness`，**C 纠回 `anger (0.84)`**，`Ours` 从 `CONFIRM → DIRECT`（注：S2 两位评审为 `anger / disgust`）。
   - **`task1_pilot (B10)`**（S1/S2 均双 `neutral`，音频 `neutral`）：A/B 均高置信误判 `sadness (0.80 / 0.75)`，**C 纠回 `neutral (0.62)`**，融合彻底翻正为 `neutral (0.68)`，冲突 `0.462 → 0.108`，`Ours` 从 `CONFIRM → TENTATIVE`（因融合熵 `0.604 >= 0.50` 未到 `DIRECT`）。
   - **`rank_08 (B14)`**（S1 双 `disgust`，S2 双 `anger`，音频 `anger`）：A 判 `fear`、B 判 `sadness`（全错），**C 命中 S2 与音频一致的 `anger (0.83)`**，`Ours` 从 `CONFIRM → DIRECT`。
   - **`rank_10 (B09)`**（S1/S2 均双 `surprise`，音频 `surprise`）：A/B 误判 `disgust`，**C 依然判错且高置信判成 `anger (0.81)`**，冲突升至 `0.668`，仍锁 `CONFIRM`。
   - **`rank_13 (B01)`**（S1 双 `surprise`，S2 `anger/surprise`，数据集 `anger`）：A/B 误判 `fear`，C 判 `anger (0.39)`（命中数据集与 S2-R1，与音频 `surprise` 分歧），保持 `CONFIRM`。

2. **单独列出子集 B — 只看 5 帧容易误判/分歧、看完静音视频（S2）才达成共识的 7 条**：
   - **动态愤怒 3 条全部被 C 组攻克**：`rank_02 (B12)`（S1 `neu/dis` → S2 双 `anger`，A/B `surprise` → **C `anger`**）、`rank_08 (B14)`（S1 双 `disgust` → S2 双 `anger`，A `fear`/B `sadness` → **C `anger`**）、`rank_09 (B17)`（S1 双 `sadness` → S2 双 `anger`，A/B `sadness` → **C `anger`**）。
   - **其余 4 条未改善或退步**：`rank_12 (B07)`（S2 双 `anger`，A/B/C 均错成 `sadness`）；`rank_11 (B15)`（S2 双 `sadness`，A/B 判对 `sadness`，**C 退步为 `neutral`**）；`rank_14 (B06)`（S2 双 `neutral`，A/B 误判 `joy`，**C 错成高置信 `anger (0.77)`**）；`rank_16 (B05)`（S2 双 `disgust`，A/B 误判 `surprise`，**C 错成高置信 `anger (0.83)`**）。

---

## 3. 批次二：35 条分层新样本结果（外推泛化检验）

> **统计口径声明**：本批次 35 条样本在查看任何模型输出前已锁定清单（固定种子 `20260505`，与旧 18 条零重叠，覆盖 35 个独立对话场次、24 位说话人、单说话人最多 2 条；7 情绪各 5 条 = `5/5` 全票 3 条 + `3/5` 或 `4/5` 唯一多数票 2 条）。由于本批次仅有 EmotionTalk 整段多模态标注、尚无独立视觉人工盲审，**所有标签匹配指标严格表述为“与数据集整段标注的一致率”**，不视作纯视觉真值。

### 3.1 总体与分层汇总（与 EmotionTalk 数据集整段标注一致率）

| 子集 | 组别 | 有效分母 | 视觉与数据集一致率 | 视觉 Macro-F1 | 视觉 Brier | 融合与数据集一致率 | 融合 Brier | 音画一致 | 清晰门槛 | Ours (`DIR/TEN/CON`) | 融合均值 `H / M / C` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **全 35 条** | **A (HSE 5f)** | `35` | `9/35 (25.7%)` | `0.1657` | `0.8488` | `10/35 (28.6%)` | `0.7850` | `4/35` | `0/35` | `0 / 4 / 31` | `0.78 / 0.19 / 0.50` |
| **全 35 条** | **B (HSE 16f)** | `35` | `10/35 (28.6%)` | `0.1871` | `0.8364` | `10/35 (28.6%)` | `0.7824` | `5/35` | `0/35` | `0 / 5 / 30` | `0.78 / 0.19 / 0.50` |
| **全 35 条** | **C (MAE 16f)** | `35` | **`13/35 (37.1%)`** | **`0.2952`** | `0.9136` | **`13/35 (37.1%)`** | `0.8767` | **`17/35`** | **`3/35`** | `3 / 12 / 20` | `0.67 / 0.27 / 0.41` |
| **高一致 `5/5` (`n=21`)** | A | `21` | `6/21 (28.6%)` | `0.1846` | `0.8743` | `7/21 (33.3%)` | `0.7858` | `2/21` | `0/21` | `0 / 3 / 18` | `0.78 / 0.21 / 0.50` |
| **高一致 `5/5` (`n=21`)** | B | `21` | `6/21 (28.6%)` | `0.1945` | `0.8783` | `7/21 (33.3%)` | `0.7867` | `3/21` | `0/21` | `0 / 4 / 17` | `0.78 / 0.20 / 0.49` |
| **高一致 `5/5` (`n=21`)** | **C** | `21` | **`8/21 (38.1%)`** | **`0.2602`** | **`0.8389`** | **`10/21 (47.6%)`** | **`0.7793`** | **`11/21`** | **`2/21`** | `2 / 7 / 12` | `0.67 / 0.29 / 0.39` |
| **非全票 `3-4/5` (`n=14`)** | A | `14` | `3/14 (21.4%)` | `0.1405` | `0.8105` | `3/14 (21.4%)` | `0.7837` | `2/14` | `0/14` | `0 / 1 / 13` | `0.79 / 0.16 / 0.51` |
| **非全票 `3-4/5` (`n=14`)** | B | `14` | `4/14 (28.6%)` | `0.1762` | `0.7736` | `3/14 (21.4%)` | `0.7759` | `2/14` | `0/14` | `0 / 1 / 13` | `0.79 / 0.17 / 0.51` |
| **非全票 `3-4/5` (`n=14`)** | **C** | `14` | **`5/14 (35.7%)`** | **`0.3333`** | **`1.0256`** ⚠️ | `3/14 (21.4%)` | `1.0228` ⚠️ | `6/14` | `1/14` | `1 / 5 / 8` | `0.67 / 0.25 / 0.44` |
| *参考代理：`5/5` 且音频一致 (`n=7`)* | A / B | `7` | `0/7 (0.0%)` | `0.0000` | `1.10 / 1.11` | `6/7 (85.7%)` | `0.42 / 0.42` | `0/7` | `0/7` | `0 / 3 / 4` | `0.77 / 0.24 / 0.54` |
| *参考代理：`5/5` 且音频一致 (`n=7`)* | **C** | `7` | **`5/7 (71.4%)`** | **`0.6167`** | **`0.4306`** | **`7/7 (100%)`** | **`0.2132`** | **`5/7`** | `1/7` | `1 / 4 / 2` | `0.59 / 0.44 / 0.37` |

### 3.2 分情绪表现与类别偏置诊断（核心发现！）

| 数据集类别 (`n=5` 每类) | A 视觉命中 | B 视觉命中 | C 视觉命中 | A/B 融合命中 | C 融合命中 | C 组 `Ours` (`DIR/TEN/CON`) | 现象诊断 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| **`joy`** | `0/5` | `0/5` | **`5/5`** | `3/5` | **`4/5`** | `1 / 1 / 3` | **MAE-DFER 压倒性优势**（`new_01~05` 全中） |
| **`anger`** | `0/5` | `0/5` | **`4/5`** | `2/5` | `2/5` | `0 / 2 / 3` | **MAE-DFER 大幅改善**（`new_11,12,13,15`） |
| **`neutral`** | `0/5` | `0/5` | **`3/5`** | `1/5` | **`4/5`** | `0 / 1 / 4` | **MAE-DFER 明显改善**（`new_32,33,35`） |
| **`surprise`** | `2/5` | `2/5` | `1/5` | `2/5` | `2/5` | `0 / 4 / 1` | `new_22` 退步为 `anger`；C 组多转 `TENTATIVE` |
| **`sadness`** | `4/5` | `4/5` | **`0/5`** | `2/5` | `1/5` | `0 / 1 / 4` | **A/B 靠全局偏置命中；C 组 `4/5` 退步** |
| **`disgust`** | `3/5` | `4/5` | **`0/5`** | `0/5` | `0/5` | **`2 / 1 / 2`** ⚠️ | **C 组 `4/5` 判成高置信 `anger`，2 条误入 `DIRECT`** |
| **`fear`** | `0/5` | `0/5` | `0/5` | `0/5` | `0/5` | `0 / 2 / 3` | 三组全未命中（C 组多判 `anger`/`sadness`） |

**预测类别全局分布对比（35 条均衡新样本，理想各 5 条）**：
- **Group A (HSE 5f)**：`sadness: 15`, `disgust: 14`, `surprise: 4`, `neutral: 1`, `joy: 1`, `anger: 0`, `fear: 0`（**82.9% 坍缩到 `sadness + disgust`**）
- **Group B (HSE 16f)**：`sadness: 14`, `disgust: 13`, `surprise: 4`, `neutral: 2`, `anger: 1`, `joy: 1`, `fear: 0`（**77.1% 坍缩到 `sadness + disgust`**）
- **Group C (MAE-DFER 16f)**：`anger: 17`, `joy: 8`, `neutral: 5`, `sadness: 4`, `surprise: 1`, `disgust: 0`, `fear: 0`（**48.6% 过预测 `anger`，`disgust / fear` 为零预测**；旧 18 条上 `anger` 占比亦达 `11/18 = 61.1%`）

---

## 4. 三个核心问题的直接回答与逐例清单

### 问题 1：多给帧有没有帮助？（A → B）
**几乎没有帮助，无法解决现役静态模型的核心缺陷。**
- **旧诊断集（18 条）**：A → B 视觉改善 **0 条**、退步 **0 条**，仅 1 条换错（`rank_08`: `fear → sadness`，仍错）；融合层 2 条贴近 0.5 边界的微移翻转（`rank_11`: `sadness → neutral` 退步；`task1_pilot`: `sadness 0.4029 → neutral 0.3988` 勉强翻正但 Margin 仅 `0.0161`）；**`Ours` 策略 `0/18` 变化**。
- **新样本（35 条）**：
  - **改善（1 条）**：仅 `new_30_disgust_maj`（`surprise → disgust`）；
  - **退步（0 条）**；
  - **换错（4 条）**：`new_01_joy_5of5`（`disgust → neutral`）、`new_03_joy_5of5`（`sadness → disgust`）、`new_17_fear_5of5`（`disgust → anger`）、`new_20_fear_maj`（`disgust → surprise`）；
  - **策略变化（1 条）**：仅 `new_16_fear_5of5`（数据集 `fear`，音频 `sadness`）因视觉 `sadness` 由 `0.41 → 0.49` 从 `CONFIRM → TENTATIVE`（实为音画同错成 `sadness`）。

### 问题 2：同样看 16 帧，新方案有没有帮助？（B → C）
**在动态与高频交互情绪（`joy / anger / neutral`）上改善非常显著，但存在清晰的类别偏置与过度自信反例。**
- **新样本（35 条）总体 B → C**：视觉与数据集一致率从 `10/35 (28.6%)` 提至 **`13/35 (37.1%)`**（`+8.6 pp`），Macro-F1 从 `0.1871` 提至 **`0.2952`**（`+10.8 pp`），融合一致率从 `10/35` 提至 **`13/35`**；在 `5/5` 全票且音频一致的 7 条样本上视觉命中从 **`0/7 → 5/7`**。
- **新样本 B → C 逐例改善（12 条）**：
  - `joy` 5 条全部翻盘：`new_01_joy_5of5`（`neu→joy`）、`new_02_joy_5of5`（`dis→joy`）、`new_03_joy_5of5`（`dis→joy`）、`new_04_joy_maj`（`dis→joy`）、`new_05_joy_maj`（`neu→joy`）；
  - `anger` 4 条翻盘：`new_11_anger_5of5`、`new_12_anger_5of5`、`new_13_anger_5of5`、`new_15_anger_maj`（全部 `sad→ang`）；
  - `neutral` 3 条翻盘：`new_32_neutral_5of5`（`sad→neu`）、`new_33_neutral_5of5`（`dis→neu`）、`new_35_neutral_maj`（`dis→neu`）。
- **新样本 B → C 逐例退步 / 反例（9 条）**：
  - `sadness` 4 条退步：`new_06_sadness_5of5`（`sad→joy 0.32`）、`new_07_sadness_5of5`（`sad→neu 0.46`）、`new_08_sadness_5of5`（`sad→ang 0.61`）、`new_09_sadness_maj`（`sad→ang 0.56`）；
  - `disgust` 4 条全部退步为 `anger`：`new_27_disgust_5of5`（`dis→ang 0.81`）、`new_28_disgust_5of5`（`dis→ang 0.83`）、`new_29_disgust_maj`（`dis→ang 0.54`）、`new_30_disgust_maj`（`dis→ang 0.85`）；
  - `surprise` 1 条退步：`new_22_surprise_5of5`（`sur 0.71 → ang 0.78`）。
- **新样本 B → C 换错（8 条）**：`new_10`（`dis→joy`）、`new_19`（`sad→ang`）、`new_20`（`sur→ang`）、`new_21`（`dis→sad`）、`new_25`（`dis→ang`）、`new_26`（`sad→neu`）、`new_31`（`dis→ang`）、`new_34`（`sur→ang`）。其中 5 条落入 `anger`。

### 问题 3：看得更准以后，追问有没有合理变化？（感知 → 融合 → 策略联动审计）

1. **已知视觉误判引发的伪追问：4 / 5 消除（1 / 5 仍在）**
   - **已消除伪追问（4 条）**：
     - `rank_08 (B14, anger)`：`CONFIRM/Q → DIRECT/Restate`（冲突 `0.465 → 0.123`，熵 `0.849 → 0.423`）；
     - `rank_09 (B17, anger)`：`TENTATIVE → DIRECT/Restate`（冲突 `0.485 → 0.132`，熵 `0.686 → 0.373`）；
     - `rank_02 (B12, anger)`：`CONFIRM/Q → TENTATIVE/Restate`（冲突 `0.561 → 0.309`，不再强行追问）；
     - `task1_pilot (B10, neutral)`：`CONFIRM/Q → TENTATIVE/Suggest`（冲突 `0.462 → 0.108`，融合翻正为 `neutral 0.681`，不再强行追问）。
   - **仍在的伪追问（1 条）**：`rank_10 (B09, surprise)` 在 C 组误判成高置信 `anger (0.81)`，冲突从 `0.518 → 0.668`，继续锁在 `CONFIRM/Q`。
   - **暴露出的融合/阈值摩擦（三模态已一致仍被挡在 `DIRECT` 之外）**：`task1_pilot (B10)`（视/音/文全 `neutral`，冲突 `0.108`、Margin `0.606`）与 `new_11_anger_5of5`（视/音/文全 `anger`，冲突 `0.209`、Margin `0.531`）均因文本规则模型输出上限仅 `0.55–0.58`、尾部平摊拉高融合底噪熵至 `H = 0.604 / 0.602 >= 0.50 (moderate_entropy)`，仍被挡在 `TENTATIVE` 而非 `DIRECT`。

2. **有可信歧义证据的片段是否仍会触发确认？**
   - **旧诊断集 10 条含可信歧义证据样本**：
     - **6 条稳健保持 `CONFIRM/Q`**：`rank_03 (B02)`、`rank_04 (B04)`、`rank_05 (B16)`、`rank_07 (B11)`、`rank_12 (B07)`、`rank_13 (B01)`；
     - **2 条降为 `TENTATIVE`（因视觉错误与音频碰巧同向）**：`rank_11 (B15)`（S2 双 `sadness`、音频 `neutral`，C 视觉错成 `neutral` 致冲突降至 `0.185`）、`rank_16 (B05)`（S2 双 `disgust`、音频 `anger`，C 视觉误判 `anger 0.83` 与音频同向致熵降至 `0.533`）；
     - **2 条转为 `DIRECT/Restate`**：`rank_01 (B03)` 与 `rank_06 (B18)`（数据集均为 `5/5 anger`、音频/文本均为 `anger`，S2 人工为 `anger/disgust` 一票相邻负向分歧；`Restatement` 对高唤醒负向情绪属低风险动作，但存在轻微视觉分歧）。
   - **⚠️ 新样本 35 条暴露出 2 条“三端共错高置信放行 `DIRECT`”的高风险反例**：
     - **`new_27_disgust_5of5`**（`5/5 disgusted`，ASR：“*我尤其讨厌就是有一些人关系明明没有那么铁，但是我个人很讨厌很多的肢体接触*”）：音频 `anger (0.68)` + 文本 `anger (0.81)` + MAE-DFER 因 `disgust` 盲区高置信判成 `anger (0.81)` → 融合冲突骤降至 `0.081`、熵 `0.459`，`Ours` 由 `CONFIRM/Q` 直接放行为 **`DIRECT/Restatement`**！
     - **`new_30_disgust_maj`**（`3/5 disgusted, 1/5 angry, 1/5 neutral`，ASR：“*都已经那么干事的人了，而你来找我借钱，你怎么想的呢？*”）：音频 `anger (1.00)` + 文本 `anger (0.55)` + MAE-DFER 高置信判成 `anger (0.86)` → 冲突降至 `0.131`、熵 `0.380`，`Ours` 由 `CONFIRM/Q` 直接放行为 **`DIRECT/Restatement`**！
     - （另外，在 `new_19_fear_maj`、`new_20_fear_maj`、`new_22_surprise_5of5`、`new_25_surprise_maj` 上，也出现音频 `anger` + MAE-DFER 误判 `anger (0.78–0.85)` 共同把 `Ours` 从 `CONFIRM` 降为 `TENTATIVE` 的同类机制。）

3. **保留为“待人工复核”的新样本策略变化清单（15 条 B → C `Ours` 变化）**
   - 缺少独立视觉盲审证据的新 35 条策略变化不作自动好坏判定，全部登记为**待人工复核**：
     - `CONFIRM/TENTATIVE → DIRECT`（3 条）：`new_03_joy_5of5`（需复核视觉是否明确快乐，ASR 仅“电梯坏了”）、`new_27_disgust_5of5`、`new_30_disgust_maj`（后两条高度疑似 `disgust→anger` 共错放行）；
     - `CONFIRM → TENTATIVE`（10 条）：`new_02_joy_5of5`、`new_10_sadness_maj`、`new_12_anger_5of5`、`new_19_fear_maj`、`new_20_fear_maj`、`new_22_surprise_5of5`、`new_23_surprise_5of5`、`new_24_surprise_maj`、`new_25_surprise_maj`、`new_26_disgust_5of5`；
     - `TENTATIVE → CONFIRM`（2 条）：`new_16_fear_5of5`、`new_34_neutral_maj`。

---

## 5. 离线回放计时与资源开销（全 53 条）

> **口径声明**：以下为 Apple M5（16 GB）上的**离线 MP4 回放开销**，不包含摄像头采集/实时流控缓冲，**实时交互延迟需另行验证**。

| 组别 | 视频解码 P50 / P95 (ms) | YuNet 检测裁剪 P50 / P95 (ms) | 预处理 P50 / P95 (ms) | **纯模型前向 P50 / P95 (ms)** | **离线视觉合计 P50 / P95 (ms)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **A (HSE 5f, ONNX CPU)** | `140.69 / 338.72` | `87.64 / 110.19` | `1.90 / 2.75` | **`29.02 / 35.96`** | `263.97 / 480.57` |
| **B (HSE 16f, ONNX CPU)** | `140.69 / 338.72` | `278.93 / 304.75` | `5.67 / 6.57` | **`90.78 / 94.20`** | `518.68 / 717.39` |
| **C (MAE-DFER 16f, MPS `fp32`)** | `140.69 / 338.72` | `278.93 / 304.75` | `6.27 / 7.53` | **`75.82 / 94.57`** | `507.41 / 733.17` |

- 共享音频 + 文本检测（`SenseVoiceSmall + emotion2vec_plus_base`）：P50 `560.48 ms` / P95 `844.24 ms`。
- 53 条三组全流程总耗时 `76.44 s`；MPS 显存稳态 `323.79 MB`（驱动 `392.69 MB`），整进程峰值 RSS `5038 MB`（同时驻留 SenseVoice + emotion2vec + HSEmotion + MAE-DFER 全部四套模型）。

---

## 6. 交付产物完整路径与最终建议

### 6.1 独立目录全部产物路径

- **MAE-DFER 纯 PyTorch 推理适配**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/mae_dfer_inference.py`
- **样本锁定与配置快照脚本**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/build_task5_manifest.py`
- **53 条三组离线对比运行脚本**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/run_task5_comparison.py`
- **统计分析脚本**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/analyze_task5_results.py`
- **管线单元测试**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/test_task5_pipeline.py`
- **锁定 53 条样本清单**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_manifest_53.json`
- **冻结配置与校验值快照**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_frozen_config_snapshot.json`
- **运行元数据与校验记录**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_run_execution_metadata.json`
- **旧诊断集 18 条逐条结果（JSONL）**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_diagnostic_18_results.jsonl`
- **新分层样本 35 条逐条结果（JSONL）**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_new_35_results.jsonl`
- **全量汇总统计 JSON**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/outputs/task5_summary.json`
- **本对比报告**：`/Users/appleg/Library/CloudStorage/OneDrive-个人/Apple毕设研究生/ie_demo_pilot/task5_visual_model_comparison/TASK5_VISUAL_MODEL_COMPARISON_REPORT.md`

### 6.2 最终明确建议（三选一结论与依据案例）

**明确建议：暂不立即把当前未校准的 MAE-DFER 替换进生产，也不退回保留现役 HSEmotion；建议「确立向动态视觉模型切换的方向，但在替换前先排查概率校准、融合与追问触发规则，并对关键新样本补做轻量人工复核」。**

1. **为什么不建议保留现役 HSEmotion（A / B）**：
   - 在新 35 条均衡样本上，A/B 把 `77%–83%` 的视频判成 `sadness` 或 `disgust`，在 `joy / anger / neutral / fear` 合计仅命中 `0/20`；在 `5/5` 且音频一致的 7 条样本上视觉命中 **`0/7`**；扩到 16 帧几乎零增益（`Ours` 在旧 18 条上 `0/18` 变化）。继续留用无法摆脱系统性伪跨模态冲突。
2. **为什么不建议现在直接无条件替换为当前 MAE-DFER DFEW Fold 1（C）**：
   - **正向证据充分**：动态愤怒/开心/中性大幅改善（旧集 Stage 2 共识 `38.5% → 53.8%`、融合共识 `61.5% → 76.9%`，4/5 已知伪冲突样本 `rank_02/08/09/task1_pilot` 走出伪追问；新集 Macro-F1 `0.187 → 0.295`，`5/5` 音频一致子集 `0/7 → 5/7`；M5 MPS `fp32` 纯前向仅 `75.8 ms`）。
   - **但直接上线存在两类实证阻塞**：
     - **阻塞 A（模型校准与 `anger` 过偏置诱发共错放行）**：MAE-DFER 在新 35 条上 `48.6%` 预测 `anger`、`disgust/fear` 为 `0/35`、非全票子集 Brier 恶化（`0.774 → 1.026`），并在 **`new_27_disgust_5of5`、`new_30_disgust_maj`**（以及旧集 `rank_16`）上因高置信 `anger (0.81–0.86)` 与音频 `anger` 共错一致，直接压低冲突并把 `disgust` 样本放行为 `DIRECT`（或 `TENTATIVE`）；
     - **阻塞 B（融合底噪熵与 `moderate_entropy = 0.50` 阈值的结构性摩擦）**：即使换上 MAE-DFER 且三模态完全一致（如 **`task1_pilot (B10)`** 全 `neutral`、`H=0.604`；**`new_11_anger_5of5`** 全 `anger`、`H=0.602`），文本规则模型平坦尾部仍会把融合熵抬过 `0.50`，迫使 `Ours` 停留在 `TENTATIVE` 无法 `DIRECT`。
3. **建议的下一轮复核动作（供你与合作者拍板后执行）**：
   - 对新 35 条中 15 条发生 `Ours` 策略变化的样本（优先 `new_03 / 27 / 30` 及高置信 `anger` 样本）做轻量静音视频人工复核，确认真实视觉情绪；
   - 排查并校准三项耦合机制：① MAE-DFER 温度缩放 / `anger` 先验偏置（或同架构单折 FERV39k 权重对照）；② 文本平缓分布与融合熵计算方式；③ `moderate_entropy = 0.50` 与高置信共错防护规则。完成复核后再决定是否正式替换生产视觉模型并启动 Task 3。
